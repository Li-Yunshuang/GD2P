import datetime
import pathlib
from dataclasses import dataclass, field
from typing import Optional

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
    test_visualize,
    train_multigpu,
)



@dataclass
class TrainBpsSamplerModelConfig:
    train_dataset_path: pathlib.Path = (
        get_data_folder() / "dataset/NEW/bps_pushing_dataset/train_dataset.h5"
    )
    val_dataset_path: pathlib.Path = (
        get_data_folder() / "dataset/NEW/bps_pushing_dataset/val_dataset.h5"
    )
    test_dataset_path: pathlib.Path = (
        get_data_folder() / "dataset/NEW/bps_pushing_dataset/test_dataset.h5"
    )
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    ckpt_path: Optional[pathlib.Path] = None  # Trained sampler checkpoint to evaluate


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
                            f"models/NEW/bps_sampler_model/{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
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

    test_dataset = PushingSampleDataset(
        input_hdf5_filepath=config.test_dataset_path,
    )

    model = ConditionalUnet1D(
        input_dim=config.diffusion.model.input_dim,
        global_cond_dim=config.diffusion.model.global_cond_dim,
    )

    if config.diffusion.multigpu:
        mp.spawn(
            train_multigpu,
            args=(
                config.diffusion,
                test_dataset,
                model,
            ),
            nprocs=torch.cuda.device_count(),
            join=True,
        )
    else:
        test_visualize(
            config=config.diffusion,
            test_dataset=test_dataset,
            model=model,
            rank=0,
            ckpt_path=config.ckpt_path,
        )


if __name__ == "__main__":
    main()
