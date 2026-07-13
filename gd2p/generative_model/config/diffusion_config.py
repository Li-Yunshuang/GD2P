import datetime
import pathlib
from dataclasses import dataclass, field
from typing import Optional

from gd2p import get_data_folder


@dataclass
class DataConfig:
    num_workers: int = 1
    n_pts: int = 4096  # Number of points in bps (from DexDiffuser)
    grasp_dim: int = (
        3 + 6 + 16 #+ 2 * 3
    )  # Grasp xyz + rot6d + joint angles + grasp directions

@dataclass
class ModelConfig:
    name = "ConditionalUnet1D"
    input_dim = 25
    global_cond_dim = 4096

@dataclass
class DDPMScheduler:
    beta_schedule: str = "squaredcos_cap_v2"
    clip_sample: bool = True
    num_diffusion_timesteps: int = 100
    prediction_type: str = "epsilon"

@dataclass
class TrainingConfig:
    batch_size: int = 16
    n_epochs: int = 20000
    print_freq: int = 10
    snapshot_freq: int = 25
    output_dir: pathlib.Path = get_data_folder() / (
        f"trained_models/sampler/{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    )
    pred_horizon: int = 1
    resume_ckpt_path: Optional[pathlib.Path] = None  # If set, resume training from this checkpoint


@dataclass
class OptimConfig:
    weight_decay: float = 1e-6
    optimizer: str = "Adam"
    lr: float =1e-4
    beta1: float = 0.9
    amsgrad: bool = False
    eps: float = 0.00000001
    grad_clip: float = 1.0

@dataclass
class lrScheduler:
    name: str = "cosine"
    num_warmup_steps: int = 500

class EMAModel:
    power: float = 0.75


@dataclass
class WandbConfig:
    log: bool = True
    project: str = "diffusion_sampler"


@dataclass
class DiffusionConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    # Training
    training: TrainingConfig = field(default_factory=TrainingConfig)
    DDMPscheduler: DDPMScheduler = field(default_factory=DDPMScheduler)
    # Optimizing
    optim: OptimConfig = field(default_factory=OptimConfig)
    lrscheduler: lrScheduler = field(default_factory=lrScheduler)
    ema: EMAModel = field(default_factory=EMAModel)
    # Logging
    wandb: WandbConfig = field(default_factory=WandbConfig)
    multigpu: bool = False
