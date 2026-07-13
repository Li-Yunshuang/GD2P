"""The goal of this file to implement the diffusion process for grasp sampling.
Implementation based on: https://github.com/ermongroup/ddim/blob/main/runners/diffusion.py
"""

import os
import time
from typing import Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm, trange

import wandb
from gd2p.generative_model.config.diffusion_config import (
    DiffusionConfig,
)
from wandb.util import generate_id
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.training_utils import EMAModel
from diffusers.optimization import get_scheduler
from datetime import datetime
from gd2p.utils.allegro_grasp_config import AllegroGraspConfig

'''
def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (
            np.linspace(
                beta_start**0.5,
                beta_end**0.5,
                num_diffusion_timesteps,
                dtype=np.float64,
            )
            ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "cosine":
        s = 0.008  # Small offset to avoid extreme values
        t = np.linspace(0, num_diffusion_timesteps, num_diffusion_timesteps + 1) / num_diffusion_timesteps
        alphas_cumprod = np.cos((t + s) / (1 + s) * (np.pi / 2)) ** 2
        betas = np.clip(1 - (alphas_cumprod[1:] / alphas_cumprod[:-1]), beta_start, beta_end)
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas

class EMAHelper(object):
    def __init__(self, mu=0.999):
        self.mu = mu
        self.shadow = {}

    def register(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name].data = (
                    1.0 - self.mu
                ) * param.data + self.mu * self.shadow[name].data

    def ema(self, module):
        if isinstance(module, nn.DataParallel):
            module = module.module
        for name, param in module.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def ema_copy(self, module):
        if isinstance(module, nn.DataParallel):
            inner_module = module.module
            module_copy = type(inner_module)(inner_module.config).to(
                inner_module.config.device
            )
            module_copy.load_state_dict(inner_module.state_dict())
            module_copy = nn.DataParallel(module_copy)
        else:
            module_copy = type(module)(module.config).to(module.config.device)
            module_copy.load_state_dict(module.state_dict())
        # module_copy = copy.deepcopy(module)
        self.ema(module_copy)
        return module_copy

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state_dict):
        self.shadow = state_dict


def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1)
    return a


def generalized_steps(x, cond, seq, model, b, eta):
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        x0_preds = []
        xs = [x]
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(x.device)
            next_t = (torch.ones(n) * j).to(x.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, next_t.long())
            xt = xs[-1].to("cuda")
            et = model(g_t=xt, f_O=cond, t=t.float().view(-1, 1))
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            x0_preds.append(x0_t.to("cpu"))
            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1**2).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
            xs.append(xt_next.to("cpu"))

    return xs, x0_preds


def ddpm_steps(x, cond, seq, model, b):
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        xs = [x]
        x0_preds = []
        betas = b
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(x.device)
            next_t = (torch.ones(n) * j).to(x.device)
            at = compute_alpha(betas, t.long())
            atm1 = compute_alpha(betas, next_t.long())
            beta_t = 1 - at / atm1
            x = xs[-1].to("cuda")

            output = model(g_t=x, f_O=cond, t=t.float().view(-1, 1))
            e = output

            x0_from_e = (1.0 / at).sqrt() * x - (1.0 / at - 1).sqrt() * e
            x0_from_e = torch.clamp(x0_from_e, -1, 1)
            x0_preds.append(x0_from_e.to("cpu"))
            mean_eps = (
                (atm1.sqrt() * beta_t) * x0_from_e
                + ((1 - beta_t).sqrt() * (1 - atm1)) * x
            ) / (1.0 - at)

            mean = mean_eps
            noise = torch.randn_like(x)
            mask = 1 - (t == 0).float()
            mask = mask.view(-1, 1, 1, 1)
            logvar = beta_t.log()
            sample = mean + mask * torch.exp(0.5 * logvar) * noise
            xs.append(sample.to("cpu"))
    return xs, x0_preds


# class Diffusion(object):
#     def __init__(
#         self,
#         config: DiffusionConfig,
#         model: nn.Module,
#         device: Optional[torch.device] = None,
#         rank: int = 0,
#         load_multigpu_ckpt: bool = False,
#     ):
#         self.config = config
#         if device is None:
#             device = (
#                 torch.device("cuda")
#                 if torch.cuda.is_available()
#                 else torch.device("cpu")
#             )
#         self.device = device

#         self.model_var_type = config.model.var_type
#         betas = get_beta_schedule(
#             beta_schedule=config.schedule.beta_schedule,
#             beta_start=config.schedule.beta_start,
#             beta_end=config.schedule.beta_end,
#             num_diffusion_timesteps=config.schedule.num_diffusion_timesteps,
#         )
#         betas = self.betas = torch.from_numpy(betas).float().to(self.device)
#         self.num_timesteps = betas.shape[0]

#         alphas = 1.0 - betas
#         alphas_cumprod = alphas.cumprod(dim=0)
#         alphas_cumprod_prev = torch.cat(
#             [torch.ones(1, device=device), alphas_cumprod[:-1]], dim=0
#         )
#         posterior_variance = (
#             betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
#         )
#         if self.model_var_type == "fixedlarge":
#             self.logvar = betas.log()
#         elif self.model_var_type == "fixedsmall":
#             self.logvar = posterior_variance.clamp(min=1e-20).log()

#         model = model.to(self.device)
#         if config.multigpu and not load_multigpu_ckpt:
#             self.model = DDP(model, device_ids=[rank])
#         else:
#             self.model = model

#     def load_checkpoint(self, config: DiffusionConfig, filename: str) -> None:
#         # Use given filename
#         assert filename.endswith(".pth"), f"Invalid filename: {filename}"
#         checkpoint_path = config.training.output_dir / filename
#         assert checkpoint_path.exists(), f"Checkpoint not found: {checkpoint_path}"

#         states = torch.load(
#             checkpoint_path,
#             map_location=self.device,
#         )
#         model_state_dict = states[0]
#         self.model.load_state_dict(model_state_dict)

#     def load_latest_checkpoint(self, config: DiffusionConfig) -> None:
#         pth_filepaths = list(config.training.output_dir.glob("*.pth"))

#         if len(pth_filepaths) == 0:
#             raise FileNotFoundError(
#                 f"No checkpoints found in {config.training.output_dir}"
#             )

#         # Sort by created time
#         latest_pth_filepath = sorted(
#             pth_filepaths, key=lambda path: path.stat().st_ctime
#         )[-1]

#         self.load_checkpoint(config, latest_pth_filepath.name)

#     def sample(self, xT: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
#         self.model.eval()

#         with torch.no_grad():
#             x = self._sample(xT, cond, self.model, last=True)
#             assert isinstance(x, torch.Tensor), f"Expected torch.Tensor, got {type(x)}"
#             x = x.to(xT.device)
#             return x

#     def sample_and_return_all_steps(
#         self, xT: torch.Tensor, cond: torch.Tensor
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         self.model.eval()

#         with torch.no_grad():
#             output = self._sample(xT, cond, self.model, last=False)
#             assert isinstance(output, tuple), f"Expected tuple, got {type(output)}"

#             xs, x0_preds = output

#             # Keep on cpu because will be large
#             xs = torch.stack([x.cpu() for x in xs], dim=0)
#             x0_preds = torch.stack([x.cpu() for x in x0_preds], dim=0)
#             n_steps = xs.shape[0]
#             assert xs.shape == (
#                 n_steps,
#                 *xT.shape,
#             ), f"Expected shape {(n_steps, *xT.shape)}, got {xs.shape}"
#             assert x0_preds.shape == (
#                 n_steps - 1,
#                 *xT.shape,
#             ), f"Expected shape {(n_steps - 1, *xT.shape)}, got {x0_preds.shape}"

#             return xs, x0_preds

#     def _sample(
#         self,
#         x: torch.Tensor,
#         cond: torch.Tensor,
#         model: nn.Module,
#         last: bool = True,
#         sample_type: Literal["generalized", "ddpm_noisy"] = "generalized",
#         skip_type: Literal["uniform", "quad"] = "quad",
#         skip: int = 1,
#         timesteps: int = 1000,
#         eta: float = 0.0,
#     ) -> Union[torch.Tensor, tuple]:
#         if skip_type == "uniform":
#             skip = self.num_timesteps // timesteps
#             seq = range(0, self.num_timesteps, skip)
#         elif skip_type == "quad":
#             seq = np.linspace(0, np.sqrt(self.num_timesteps * 0.8), timesteps) ** 2
#             seq = [int(s) for s in list(seq)]
#         else:
#             raise NotImplementedError

#         if sample_type == "generalized":
#             xs, x0_preds = generalized_steps(x, cond, seq, model, self.betas, eta=eta)
#         elif sample_type == "ddpm_noisy":
#             xs, x0_preds = ddpm_steps(x, cond, seq, model, self.betas)
#         else:
#             raise NotImplementedError
#         if last:
#             return xs[-1]
#         return xs, x0_preds

'''

def get_optimizer(config: DiffusionConfig, parameters):
    if config.optim.optimizer == "Adam":
        return optim.Adam(
            params = parameters,
            lr=config.optim.lr,
            weight_decay=config.optim.weight_decay,
            # betas=(config.optim.beta1, 0.999),
            # amsgrad=config.optim.amsgrad,
            # eps=config.optim.eps,
        )
    elif config.optim.optimizer == "RMSProp":
        return optim.RMSprop(
            parameters, lr=config.optim.lr, weight_decay=config.optim.weight_decay
        )
    elif config.optim.optimizer == "SGD":
        return optim.SGD(parameters, lr=config.optim.lr, momentum=0.9)
    else:
        raise NotImplementedError(
            "Optimizer {} not understood.".format(config.optim.optimizer)
        )
    
def train(
    config: DiffusionConfig,
    train_dataset: data.Dataset,
    val_dataset: data.Dataset,
    model: nn.Module,
    rank: int = 0,
) -> None:
    num_gpus = torch.cuda.device_count()
    if config.multigpu:
        device = torch.device("cuda", rank)
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12355"
        dist.init_process_group("nccl", rank=rank, world_size=num_gpus)
    else:
        device = torch.device("cuda")

    config = config
    model.to(device)
    # Get current time in a formatted string
    current_time = datetime.now().strftime("%d_%H%M%S_")
    # wandb_id = "Continue_" + "20_present" + str(current_time) + str(config.model.name) + "_" + str(config.DDMPscheduler.beta_schedule) + "_lr_" + str(config.optim.lr) + "_bs_" + str(config.training.batch_size) 
    wandb_id = "Fraction_0_01" + str(current_time) + str(config.model.name) + "_" + str(config.DDMPscheduler.beta_schedule) + "_lr_" + str(config.optim.lr) + "_bs_" + str(config.training.batch_size) 
    if config.wandb.log and rank == 0:
        wandb.init(project=config.wandb.project, id=wandb_id, resume="allow")

    # datasets and dataloader
    if config.multigpu:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=num_gpus,
            rank=rank,
            shuffle=True,
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=num_gpus,
            rank=rank,
            shuffle=True,
        )
        train_shuffle = None
        val_shuffle = None
    else:
        train_sampler = None
        val_sampler = None
        train_shuffle = False
        val_shuffle = False

    train_loader = data.DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=train_shuffle,
        num_workers=config.data.num_workers,
        pin_memory=True,
        sampler=train_sampler,
        multiprocessing_context="fork",  # SUPER IMPORTANT THIS IS FORK AND NOT SPAWN FOR SPEED!
    )
    val_loader = data.DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=val_shuffle,
        num_workers=config.data.num_workers,
        pin_memory=True,
        sampler=val_sampler,
        multiprocessing_context="fork",  # SUPER IMPORTANT THIS IS FORK AND NOT SPAWN FOR SPEED!
    )

    # # making the model
    optimizer = get_optimizer(config, model.parameters())
    lr_scheduler = get_scheduler(
        name=config.lrscheduler.name,
        optimizer=optimizer,
        num_warmup_steps=config.lrscheduler.num_warmup_steps,
        num_training_steps=config.training.n_epochs
    )

    noise_scheduler = DDPMScheduler(
    num_train_timesteps=config.DDMPscheduler.num_diffusion_timesteps,
    # the choise of beta schedule has big impact on performance
    # we found squared cosine works the best
    beta_schedule=config.DDMPscheduler.beta_schedule,
    # clip output to [-1,1] to improve stability
    clip_sample=config.DDMPscheduler.clip_sample,
    # our network predicts noise (instead of denoised action)
    prediction_type=config.DDMPscheduler.prediction_type,
    )

    ema = EMAModel(
    parameters=model.parameters(),
    power=config.ema.power)

    # If a resume checkpoint is provided, load it to continue training
    if config.training.resume_ckpt_path is not None:
        state_dict = torch.load(
            config.training.resume_ckpt_path,
            map_location=device,
        )
        model.load_state_dict(state_dict[0])
        optimizer.load_state_dict(state_dict[1])

    start_epoch, training_step = 0, 0
    val_loss_list = []
    with trange(
        start_epoch,
        config.training.n_epochs,
        initial=start_epoch,
        total=config.training.n_epochs,
        desc="Epoch",
        leave=False,
        disable=(rank != 0),
    ) as pbar:
        for epoch in range(start_epoch, config.training.n_epochs):
            if config.multigpu:
                dist.barrier()
                train_sampler.set_epoch(epoch)

            pbar.update(1)
            pbar.set_description(f"Epoch {epoch + 1}/{config.training.n_epochs}")

            data_start = time.time()
            data_time = 0
            train_time = 0
            train_loss = 0

            # training loop
            model.train()
            for i, (grasps, bpss, _) in tqdm(
                enumerate(train_loader),
                desc="Iterations",
                total=len(train_loader),
                leave=False,
                disable=(rank != 0),
            ):
                data_time += time.time() - data_start
                train_start = time.time()

                grasps = grasps.unsqueeze(dim=1).to(device)
                nobs = bpss.unsqueeze(dim=1).to(device)
                B = grasps.shape[0]

                # observation as FiLM conditioning
                # (B, obs_horizon, obs_dim)
                obs_horizon = 1
                obs_cond = nobs[:,:obs_horizon,:]
                # (B, obs_horizon * obs_dim)
                obs_cond = obs_cond.flatten(start_dim=1)

                # sample noise to add to actions
                noise = torch.randn(grasps.shape, device=device)

                # sample a diffusion iteration for each data point
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (B,), device=device
                ).long()

                noisy_grasps = noise_scheduler.add_noise(
                grasps, noise, timesteps)
                # predict the noise residual
                noise_pred = model(
                noisy_grasps, timesteps, global_cond=obs_cond)

                # L2 loss
                loss = nn.functional.mse_loss(noise_pred, noise)
                # print(loss.item())
                # print("before updating train loss:", train_loss)
                train_loss += loss.clone().detach().item()
                # print("updating train loss:", train_loss)

                # optimize
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                # step lr scheduler every batch
                # this is different from standard pytorch behavior
                lr_scheduler.step()

                # update Exponential Moving Average of the model weights
                ema.step(model.parameters())  
            
                train_time += time.time() - train_start
                data_start = time.time()

            train_loss /= len(train_loader)
            training_step += 1
            
            # val step
            model.eval()
            with torch.no_grad():
                val_loss = 0
                for i, (grasps, bpss, _) in enumerate(val_loader):
                    B = grasps.shape[0]
                    grasps = grasps.unsqueeze(dim=1).to(device)
                    nobs = bpss.unsqueeze(dim=1).to(device)
                    # observation as FiLM conditioning
                    # (B, obs_horizon, obs_dim)
                    obs_horizon = 1
                    obs_cond = nobs[:,:obs_horizon,:]
                    # (B, obs_horizon * obs_dim)
                    obs_cond = obs_cond.flatten(start_dim=1)

                    # sample noise to add to actions
                    noise = torch.randn(grasps.shape, device=device)

                    # sample a diffusion iteration for each data point
                    timesteps = torch.randint(
                        0, noise_scheduler.config.num_train_timesteps,
                        (B,), device=device
                    ).long()

                    noisy_grasps = noise_scheduler.add_noise(
                    grasps, noise, timesteps)
                    # predict the noise residual
                    noise_pred = model(
                    noisy_grasps, timesteps, global_cond=obs_cond)

                    # L2 loss
                    _val_loss = nn.functional.mse_loss(noise_pred, noise)
                    val_loss += _val_loss.clone().detach().item()
                val_loss /= len(val_loader)
            val_loss_list.append(val_loss)
            # logging
            pbar.set_postfix(
                step=training_step,
                train_loss=train_loss,
                val_loss=val_loss,
                data_time=data_time,
                train_time=train_time,
            )
            if config.wandb.log and rank == 0:
                wandb.log({"train_loss": train_loss, "val_loss": val_loss})

            is_last_epoch = epoch == config.training.n_epochs - 1

            if (
                training_step % config.training.snapshot_freq == 0
                or training_step == 1
                or is_last_epoch
                or val_loss < min(val_loss_list)
            ) and rank == 0:
                print(f"Saving model at epoch {training_step}!")
                states = [
                    getattr(model, "module", model).state_dict(),
                    optimizer.state_dict(),
                    epoch,
                    training_step,
                ]
                # if runner.config.model.ema:
                #     states.append(ema_helper.state_dict())

                output_dir = config.training.output_dir
                output_dir.mkdir(parents=True, exist_ok=True)
                if is_last_epoch:
                    torch.save(states, output_dir / "ckpt_final.pth")
                else:
                    torch.save(states, output_dir / f"ckpt_{training_step}_{val_loss}.pth")
                if val_loss < min(val_loss_list):
                    print(f"Saving model with the minimum validation loss {val_loss} so far")
    
    if config.multigpu:
        dist.destroy_process_group()


def train_multigpu(
    rank: int,
    config: DiffusionConfig,
    train_dataset: data.Dataset,
    val_dataset: data.Dataset,
    model: nn.Module,
) -> None:
    train(
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        model=model,
        rank=rank,
    )

def test_visualize(config, test_dataset, model, rank=0, ckpt_path=None):
    num_gpus = torch.cuda.device_count()
    if config.multigpu:
        device = torch.device(f"cuda:{rank}")
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12355"
        dist.init_process_group("nccl", rank=rank, world_size=num_gpus)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Reduce batch size to save memory
    B = 10
    pred_horizon = 1
    action_dim = 25
    repeated_time = 10  # Reduce repeated runs

    dataloader = data.DataLoader(test_dataset, batch_size=B, shuffle=False)

    # Load model
    assert ckpt_path is not None, "Please provide ckpt_path to test_visualize"
    state_dict = torch.load(
        ckpt_path,
        map_location=device
    )
    ema_noise_pred_net = model.to(device)
    ema_noise_pred_net.load_state_dict(state_dict[0])
    ema_noise_pred_net.eval()  # Set to evaluation mode

    # Initialize scheduler
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=config.DDMPscheduler.num_diffusion_timesteps,
        beta_schedule=config.DDMPscheduler.beta_schedule,
        clip_sample=config.DDMPscheduler.clip_sample,
        prediction_type=config.DDMPscheduler.prediction_type,
    )

    test_object_code = set()

    for idx in range(len(test_dataset)):
        object_code = test_dataset.get_object_code(idx)
        object_scale = test_dataset.get_object_scale(idx)
        object_code_scale = f"{object_code}_{object_scale:.4f}".replace(".", "_")

        if object_code_scale not in test_object_code:
            all_pushing_tensors_list = []
            all_losses_list = []

            for _ in range(repeated_time):
                # **Use `with torch.no_grad()` to save memory**
                with torch.no_grad():
                    noisy_pushing = torch.randn((B, pred_horizon, action_dim), device=device)
                    naction = noisy_pushing.clone()

                    nobs = test_dataset[idx][1].unsqueeze(dim=0).unsqueeze(dim=0).to(device)
                    obs_cond = nobs[:, :1, :].flatten(start_dim=1).repeat(B, 1).to(device)

                    noise_scheduler.set_timesteps(config.DDMPscheduler.num_diffusion_timesteps)

                    for k in noise_scheduler.timesteps:
                        noise_pred = ema_noise_pred_net(naction, timestep=k, global_cond=obs_cond)
                        naction = noise_scheduler.step(noise_pred, timestep=k, sample=naction).prev_sample

                    pad_size = 40 - action_dim
                    pushing_tensor = torch.cat([naction.squeeze(dim=1), torch.zeros(B, pad_size, device=device)], dim=1)
                    all_pushing_tensors_list.append(pushing_tensor.cpu())  # Move to CPU immediately
                    all_losses_list.append(
                        torch.nn.functional.mse_loss(test_dataset[idx][0].to(device), naction).repeat(B).cpu()
                    )

            # Concatenate lists and move to CPU before stacking
            all_pushing_tensors_list = torch.cat(all_pushing_tensors_list, dim=0).cpu()
            all_losses_list = torch.cat(all_losses_list, dim=0).cpu()

            pushing_dicts = AllegroGraspConfig.from_grasp(all_pushing_tensors_list).as_dict()
            pushing_dicts['loss'] = all_losses_list.numpy()

            np.save(f"test/{object_code_scale}.npy", pushing_dicts, allow_pickle=True)

            test_object_code.add(object_code_scale)

            # **Explicitly clear memory**
            del all_pushing_tensors_list, all_losses_list, nobs, naction
            torch.cuda.empty_cache()

    return