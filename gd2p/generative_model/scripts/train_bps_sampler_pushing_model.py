import datetime
import pathlib
from dataclasses import dataclass, field

import torch
import torch.multiprocessing as mp
import tyro

from gd2p import get_data_folder
from gd2p.generative_model.config.diffusion_config import (
    DataConfig,
    DiffusionConfig,
    TrainingConfig,
    WandbConfig,
)
from gd2p.generative_model.models.Unet_diffusion import (
     ConditionalUnet1D
)
from gd2p.generative_model.utils.pushing_dataset import (
    PushingSampleDataset,
)
from gd2p.generative_model.utils.diffusion import (
    train,
    train_multigpu,
)
from torch.utils.data import Subset


@dataclass
class TrainBpsSamplerModelConfig:
    train_dataset_path: pathlib.Path = (
        get_data_folder() / "dataset/Full_dataset/bps_pushing_dataset/train_dataset.h5"
    )
    val_dataset_path: pathlib.Path = (
        get_data_folder() / "dataset/Full_dataset/bps_pushing_dataset/val_dataset.h5"
    )
    test_dataset_path: pathlib.Path = (
        get_data_folder() / "dataset/Full_dataset/bps_pushing_dataset/test_dataset.h5"
    )
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    train_data_fraction: float = 1.0  # Fraction of train set to use (<1.0 for quick debug runs)


def main() -> None:
    config = tyro.cli(
        tyro.conf.FlagConversionOff[TrainBpsSamplerModelConfig],
        default=TrainBpsSamplerModelConfig(
            diffusion=DiffusionConfig(
                data=DataConfig(
                    num_workers=4,
                ),
                training=TrainingConfig(
                    n_epochs=20000,
                    output_dir=(
                        get_data_folder()
                        / (
                            f"models/Full_dataset/bps_sampler_model/{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
                        )
                    ),
                ),
                multigpu=False,
                wandb=WandbConfig(
                    log=True,
                    project="bps_sampler_model",
                ),
            ),
        ),
    )

    train_dataset = PushingSampleDataset(
        input_hdf5_filepath=config.train_dataset_path,
    )
    if config.train_data_fraction < 1.0:
        import numpy as np

        num_samples = int(len(train_dataset) * config.train_data_fraction)
        subset_indices = np.random.choice(
            len(train_dataset), num_samples, replace=False
        )
        train_dataset = Subset(train_dataset, subset_indices)

    val_dataset = PushingSampleDataset(
        input_hdf5_filepath=config.val_dataset_path,
    )

    # model = BpsSamplerModel(
    #     n_pts=config.diffusion.data.n_pts,
    #     grasp_dim=config.diffusion.data.grasp_dim,
    # )
    model = ConditionalUnet1D(
        input_dim=config.diffusion.model.input_dim,
        global_cond_dim=config.diffusion.model.global_cond_dim,
    )

    if config.diffusion.multigpu:
        mp.spawn(
            train_multigpu,
            args=(
                config.diffusion,
                train_dataset,
                val_dataset,
                model,
            ),
            nprocs=torch.cuda.device_count(),
            join=True,
        )
    else:
        train(
            config=config.diffusion,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            model=model,
            rank=0,
        )


if __name__ == "__main__":
    main()
