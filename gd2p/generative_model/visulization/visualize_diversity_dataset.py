import datetime
import pathlib
from dataclasses import dataclass, field
from gd2p import get_data_folder

from gd2p.generative_model.utils.pushing_dataset import (
    PushingSampleDataset,
)
from gd2p.generative_model.config.diffusion_config import (
    DataConfig,
    DiffusionConfig,
    TrainingConfig,
    WandbConfig,
)
import tyro
import matplotlib.pyplot as plt
import seaborn as sns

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

    train_dataset = PushingSampleDataset(
        input_hdf5_filepath=config.train_dataset_path,
    )
    val_dataset = PushingSampleDataset(
        input_hdf5_filepath=config.val_dataset_path,
    )

    train_joint_angles = train_dataset.grasps[train_dataset.successful_grasp_idxs][:, 9:]
    num_joints = train_joint_angles.shape[1]


    # Joint limits for each joint (min, max)
    joint_limits = [[-0.47, 0.47], [-0.2, 1.6], [-0.17, 1.7], [-0.23, 1.6], 
                    [-0.47, 0.47], [-0.2, 1.6], [-0.17, 1.7], [-0.23, 1.6], 
                    [-0.47, 0.47], [-0.2, 1.6], [-0.17, 1.7], [-0.23, 1.6], 
                    [0.26, 1.4], [-0.1, 1.2], [-0.19, 1.6], [-0.16, 1.7]]

    # Set up the figure
    fig, axes = plt.subplots(4, 4, figsize=(12, 10))  # 4x4 grid for 16 joints
    axes = axes.flatten()

    # Plot distributions for each joint
    for i in range(num_joints):
        sns.histplot(train_joint_angles[:, i], kde=True, bins=30, ax=axes[i])
        axes[i].set_title(f'Joint {i+1}')
        axes[i].set_xlabel('Angle (radians)')
        axes[i].set_ylabel('Frequency')
        
        # Draw vertical dashed lines at joint limits
        lower_limit, upper_limit = joint_limits[i]
        axes[i].axvline(lower_limit, color='r', linestyle='--', linewidth=1.5, label='Joint Limit')
        axes[i].axvline(upper_limit, color='r', linestyle='--', linewidth=1.5)

    # Adjust layout
    plt.tight_layout()
    plt.show()




if __name__ == "__main__":
    main()