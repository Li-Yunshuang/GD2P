import pathlib
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import tyro

from gd2p import get_data_folder
from gd2p.dataset_generation.utils.hand_model import HandModelType
from gd2p.pushing_motion_planning.utils.push_motion_planner import (
    GraspMotionPlanner,
    GraspMotionPlannerConfig,
)
from gd2p.pushing_motion_planning.utils.trajopt import (
    DEFAULT_Q_ALGR,
    DEFAULT_Q_FR3,
)
from gd2p.utils.frames import GraspMotionPlanningFrames
from gd2p.utils.joint_limit_utils import (
    clamp_in_limits_np,
)
from gd2p.utils.sort_grasps import get_sorted_grasps_from_dict
from pathlib import Path

@dataclass
class GraspMotionPlanningArgs:
    object_name: str = "cocacola"
    urdf_folder: pathlib.Path = get_data_folder() / "meshdata"
    output_folder: pathlib.Path = get_data_folder() / "grasp_planning_outputs"
    overwrite: bool = False

    grasp_motion_planner: GraspMotionPlannerConfig = field(
        default_factory=GraspMotionPlannerConfig
    )
    skip_grasp_planning_config_dict: Optional[pathlib.Path] = (
        None  # If not None, skip grasp planning and use these grasps instead
    )
    object_mesh_path: Optional[pathlib.Path] = (
        None  # Object mesh (.obj) used for collision checking and visualization
    )
    num_grasps: int = 200  # Plan over the first N grasps in the config dict
    visualize_loop: bool = True

def run_pushing_planning(
    args: GraspMotionPlanningArgs, q_fr3_start: np.ndarray, q_algr_start: np.ndarray
) -> None:
    assert q_fr3_start.shape == (7,)
    assert q_algr_start.shape == (16,)

    print("@" * 80)
    print(
        f"Skipping grasp planning, reading from {args.skip_grasp_planning_config_dict} instead"
    )
    print("@" * 80 + "\n")

    assert (
        args.skip_grasp_planning_config_dict.exists()
    ), f"{args.skip_grasp_planning_config_dict} does not exist"

    # Load planned_grasp_config_dict
    planned_grasp_config_dict = np.load(
        args.skip_grasp_planning_config_dict, allow_pickle=True
    ).item()
    # Retain only the first num_grasps entries for each key
    planned_grasp_config_dict = {
        k: v[: args.num_grasps] for k, v in planned_grasp_config_dict.items()
    }


    assert (
        args.object_mesh_path is not None
    ), "Please provide --object_mesh_path (object mesh .obj for collision checking / visualization)"
    mesh_N_path = Path(args.object_mesh_path)
    assert mesh_N_path.exists(), f"{mesh_N_path} does not exist"

    # Sort grasps
    (
        X_Oy_Hs,
        _,
        q_algrs_postgrasp,
        q_algrs_pregrasp,
        sorted_losses,
        sorted_grasp_configs,
    ) = get_sorted_grasps_from_dict(
        planned_grasp_config_dict,
        dist_move_finger=0.06,  # Move in by 6cm
        dist_move_finger_backward=-0.03,  # Move back by 3cm
        check=False,
    )

    q_algrs_pregrasp = clamp_in_limits_np(
        q_algrs_pregrasp, hand_model_type=HandModelType.ALLEGRO
    )

    n_grasps = X_Oy_Hs.shape[0]
    assert X_Oy_Hs.shape == (n_grasps, 4, 4)
    assert q_algrs_postgrasp.shape == (n_grasps, 16)
    assert q_algrs_pregrasp.shape == (n_grasps, 16)
    assert sorted_losses.shape == (n_grasps,)
    
    # Later add more functionality to this function with the real world perception pipeline
    # Handle frames
    frames = GraspMotionPlanningFrames(
        nerf_is_z_up=True,
        object_centroid_N_x=0.0,
        object_centroid_N_y=0.0,
        object_centroid_N_z=0.0,
        nerf_frame_offset_W_x=0.4,
        nerf_frame_offset_W_y=0.0,
        nerf_frame_offset_W_z=0.15,
    )
    # O refers to the object frame z up
    X_W_Oy = frames.X_("W", "O")
    X_W_Hs = np.stack([X_W_Oy @ X_Oy_Hs[i] for i in range(n_grasps)], axis=0)

    # Initialize grasp motion planner
    grasp_motion_planner = GraspMotionPlanner(
        cfg=args.grasp_motion_planner,
        frames=frames,  # frames,
    )

    # Prepare curobo
    start_prepare_trajopt_batch = time.time()
    grasp_motion_planner.prepare(num_grasps=n_grasps, warmup=False)
    end_prepare_trajopt_batch = time.time()
    print("@" * 80)
    print(
        f"Time to prepare_trajopt_batch: {end_prepare_trajopt_batch - start_prepare_trajopt_batch:.2f}s"
    )
    print("@" * 80 + "\n")

    # Run curobo
    start_run_curobo = time.time()
    q_trajs, qd_trajs, T_trajs, final_success_idxs, DEBUG_TUPLE, log_dict = (
        grasp_motion_planner.plan(
            X_W_Hs=X_W_Hs,
            q_algrs_pregrasp=q_algrs_pregrasp,
            # q_algrs_postgrasp=q_algrs_postgrasp,
            # Consistent with data generation, both the pre and post grasp are the same
            q_algrs_postgrasp=q_algrs_pregrasp,
            q_fr3_start=q_fr3_start,
            q_algr_start=q_algr_start,
            object_mesh_N_path=mesh_N_path,
        )
    )
    # Save the trajectory
    np.save("q_trajs.npy", q_trajs)
    np.save("qd_trajs.npy", qd_trajs)
    np.save("T_trajs.npy", T_trajs)

    curobo_time = time.time()
    print("@" * 80)
    print(f"Time to run_curobo: {curobo_time - start_run_curobo:.2f}s")
    print("@" * 80 + "\n")

    print("@" * 80)
    print(f"sorted_losses = {sorted_losses}")
    print(
        f"sorted_losses of successful grasps: {[sorted_losses[i] for i in final_success_idxs]}"
    )
    print("@" * 80 + "\n")

    # Visualize
    if args.visualize_loop:
        grasp_motion_planner.visualize_loop(
            qs=q_trajs,
            T_trajs=T_trajs,
            success_idxs=final_success_idxs,
            sorted_losses=sorted_losses,
            DEBUG_TUPLE=DEBUG_TUPLE,
            object_mesh_N_path=mesh_N_path,
            sorted_grasp_configs=sorted_grasp_configs,
        )


def main() -> None:
    args = tyro.cli(tyro.conf.FlagConversionOff[GraspMotionPlanningArgs])

    print("=" * 80)
    print(f"args: {args}")
    print("=" * 80 + "\n")
    run_pushing_planning(
        args=args, q_fr3_start=DEFAULT_Q_FR3, q_algr_start=DEFAULT_Q_ALGR
    )


if __name__ == "__main__":
    main()
