# gymtorch must be imported before torch (thus isaac_validator should be first)
# isort: off
from gd2p.dataset_generation.utils.isaac_validator_sequence import (
    IsaacValidator,
    ValidationType,
)
import torch
# isort: on

import math
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import tyro
from tqdm import tqdm

from gd2p import get_data_folder
from gd2p.dataset_generation.utils.hand_model import HandModel, HandModelType
from gd2p.dataset_generation.utils.joint_angle_targets import (
    compute_init_joint_angles_given_grasp_orientations,
    compute_optimized_joint_angle_targets_given_grasp_orientations,
)
from gd2p.dataset_generation.utils.pose_conversion import (
    hand_config_np_to_pose,
)
from gd2p.dataset_generation.utils.torch_quat_utils import matrix_to_quat_wxyz
from gd2p.utils.parse_object_code_and_scale import (
    parse_object_code_and_scale,
)
from gd2p.utils.seed import set_seed
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

@dataclass
class SeqManipConfigDictArgs:
    meshdata_root_path: pathlib.Path = get_data_folder() / "meshdata"
    input_grasp_config_dicts_path: pathlib.Path = (
        get_data_folder() / "dataset/test/grasp_config_dicts"
    )
    output_point_cloud_path: Optional[pathlib.Path] = (
        get_data_folder() / "dataset/test/point_clouds"
    )
    object_code_and_scale_str: str = (
        "core-bottle-1ae823260851f7d9ea600d1a6d9f6e07_0_1000"
    )
    start_orientation: str = "0"
    start_index: int = 4
    end_orientation: str = "90"
    end_index: int = 1
    num_random_pose_noise_samples_per_grasp: Optional[int] = None
    
    validation_type: ValidationType = ValidationType.GRAVITY_AND_TABLE
    hand_model_type: HandModelType = HandModelType.ALLEGRO
    
    gpu: int = 0
    max_grasps_per_batch: int = 500  # Reasonable default, but some extreme objects require more GPU memory, so this can be lowered for those
    move_fingers_back_at_init: bool = False

    # if debug_index is received, then the debug mode is on
    debug_index: Optional[int] = 0  # None for no debug, else index of grasp to debug in GUI mode
    start_with_step_mode: bool = False  # with use_gui, starts sim paused in step mode, press S to step 1 sim step, press space to toggle pause
    use_gui: bool = True
    use_cpu: bool = False  # GPU is faster. NOTE: there can be discrepancies between using GPU vs CPU, likely different slightly physics
    save_to_file: bool = False
    record_indices: List[int] = field(default_factory=list)
    use_point_cloud: List[str] = field(default_factory=list)  # front, left, right, back

def output_action_sequence_path(args: SeqManipConfigDictArgs) -> torch.tensor:
    # Load data: input_grasp_config_dicts_path / f"{args.object_code_and_scale_str_orientation}.npy"
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    object_code, object_scale = parse_object_code_and_scale(
        args.object_code_and_scale_str
    )
    # Load the grasp config dict for start and end orientation
    start_grasp_config_dict_path = (
        args.input_grasp_config_dicts_path
        / f"{args.object_code_and_scale_str}_{args.start_orientation}.npy"
    )
    print(f"Loading start grasp config dicts from: {start_grasp_config_dict_path}")
    start_grasp_config_dict: Dict[str, Any] = np.load(
        start_grasp_config_dict_path, allow_pickle=True
    ).item()
    end_grasp_config_dict_path = (
        args.input_grasp_config_dicts_path
        / f"{args.object_code_and_scale_str}_{args.end_orientation}.npy"
    )
    print(f"Loading end grasp config dicts from: {end_grasp_config_dict_path}")
    end_grasp_config_dict: Dict[str, Any] = np.load(
        end_grasp_config_dict_path, allow_pickle=True
    ).item()

    # Extract the relevant grasps
    start_index = args.start_index
    end_index = args.end_index

    trans_start = start_grasp_config_dict['trans'][start_index]
    rot_start = start_grasp_config_dict['rot'][start_index]
    joint_angles_start = start_grasp_config_dict['joint_angles'][start_index]

    trans_end = end_grasp_config_dict['trans'][end_index]
    rot_end = end_grasp_config_dict['rot'][end_index]
    joint_angles_end = end_grasp_config_dict['joint_angles'][end_index]

    N_timesteps = 200
    action_seq = {}
    static = False
    action_seq['trans_action_sequence'] = linear_interpolation(trans_start, trans_end, num_steps=N_timesteps, static = static)
    action_seq['rot_action_sequence'] = interpolate_rotations(rot_start, rot_end, num_steps=N_timesteps, static= static)
    action_seq['joint_angles_action_sequence'] = linear_interpolation(joint_angles_start, joint_angles_end, num_steps=N_timesteps, static = static)
    # action_seq['joint_angles_action_sequence'] = np.tile(joint_angles_start[None, ...], (N_timesteps, 1)) # Keep static for now
    # Assume the same grasp orientations for start and end
    N_candidates = start_grasp_config_dict['trans'].shape[0]
    arr = start_grasp_config_dict['grasp_orientations'][start_index]  # Assume same for start and end
    action_seq['grasp_orientations'] = np.tile(arr[None, ...], (N_candidates, 1, 1, 1)) 
    action_seq['unified_trans'] = np.tile(trans_start[None, ...], (N_candidates, 1))  # N,3 
    action_seq['unified_rot'] = np.tile(rot_start[None, ...], (N_candidates, 1, 1))   # N,3,3
    action_seq['unified_joint_angles'] = np.tile(joint_angles_start[None, ...], (N_candidates, 1)) # N,16
    # Need delta control
    return action_seq


def linear_interpolation(start: np.ndarray, end: np.ndarray, num_steps: int, static: bool) -> np.ndarray:
    if not static:
        # Linear interpolation between start and end
        return np.linspace(start, end, num_steps)
    else: 
        # End pose equals current pose rotate around x axis for 90 degrees
        import trimesh as tm
        R = tm.transformations.rotation_matrix(np.radians(90), [1, 0, 0])
        T = tm.transformations.translation_matrix([0.0, 0.0, 0.0]) 
        M = T @ R
        # Apply the transformation to the start pose to get the end pose
        end = (M @ np.hstack((start, 1.0)))[:3]
        return np.linspace(start, end, num_steps)



def interpolate_rotations(R_start: np.ndarray, R_end: np.ndarray, num_steps: int = 10, static: bool = True) -> np.ndarray:
    """
    Interpolate between two 3x3 rotation matrices using spherical linear interpolation (SLERP).

    Args:
        R_start (np.ndarray): 3x3 start rotation matrix.
        R_end (np.ndarray): 3x3 end rotation matrix.
        num_steps (int): Number of interpolation steps (including start and end).

    Returns:
        np.ndarray: Array of shape (num_steps, 3, 3) containing interpolated rotation matrices.
    """
    if not static:
        # Ensure input shapes
        assert R_start.shape == (3, 3) and R_end.shape == (3, 3), "Input must be 3x3 rotation matrices"

        # Convert matrices to quaternions
        q_start = R.from_matrix(R_start).as_quat()
        q_end = R.from_matrix(R_end).as_quat()

        # Build SLERP interpolator
        key_times = [0, 1]
        key_rots = R.from_quat([q_start, q_end])
        slerp = Slerp(key_times, key_rots)

        # Interpolation steps between 0 and 1
        t_values = np.linspace(0, 1, num_steps)
        interp_rots = slerp(t_values)
        # Stay as quaternions
        return interp_rots.as_quat()  # shape (num_steps, 4)
    else:
        # End rotation equals current rotation rotate around x axis for 90 degrees
        R_x_90 = R.from_euler('x', 90, degrees=True).as_matrix()
        R_end = R_x_90 @ R_start
        # SLERP between start and end
        key_times = [0, 1]
        key_rots = R.from_matrix([R_start, R_end])
        slerp = Slerp(key_times, key_rots)
        t_values = np.linspace(0, 1, num_steps)
        interp_rots = slerp(t_values)
        return interp_rots.as_quat()  # shape (num_steps, 3, 3)


def compute_joint_angle_targets(
    hand_pose: torch.Tensor,
    grasp_orientations: torch.Tensor,
    hand_model_type: HandModelType,
) -> np.ndarray:
    grasp_orientations = grasp_orientations.to(hand_pose.device)

    # hand model
    hand_model = HandModel(hand_model_type=hand_model_type, device=hand_pose.device)
    hand_model.set_parameters(hand_pose)
    assert hand_model.hand_pose is not None

    # Optimization
    (
        optimized_joint_angle_targets,
        _,
    ) = compute_optimized_joint_angle_targets_given_grasp_orientations(
        joint_angles_start=hand_model.hand_pose[:, 9:],
        hand_model=hand_model,
        grasp_orientations=grasp_orientations,
    )

    num_joints = hand_model.num_joints
    assert optimized_joint_angle_targets.shape == (hand_model.batch_size, num_joints)

    return optimized_joint_angle_targets.detach().cpu().numpy()


def compute_init_joint_angles(
    hand_pose: torch.Tensor,
    grasp_orientations: torch.Tensor,
    hand_model_type: HandModelType,
) -> np.ndarray:
    grasp_orientations = grasp_orientations.to(hand_pose.device)

    # hand model
    hand_model = HandModel(hand_model_type=hand_model_type, device=hand_pose.device)
    hand_model.set_parameters(hand_pose)
    assert hand_model.hand_pose is not None

    # Optimization
    (
        init_joint_angles,
        _,
    ) = compute_init_joint_angles_given_grasp_orientations(
        joint_angles_start=hand_model.hand_pose[:, 9:],
        hand_model=hand_model,
        grasp_orientations=grasp_orientations,
    )

    num_joints = hand_model.num_joints
    assert init_joint_angles.shape == (hand_model.batch_size, num_joints)

    return init_joint_angles.detach().cpu().numpy()


def eval_grasp_config_dict(args: SeqManipConfigDictArgs) -> dict:
    if args.save_to_file:
        assert (
            args.output_evaled_grasp_config_dicts_path is not None
        ), "output_evaled_grasp_config_dicts_path must be set if save_to_file is True"
    if len(args.use_point_cloud) != 0: 
        args.output_point_cloud_path.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    N_NOISY = args.num_random_pose_noise_samples_per_grasp  # alias
    add_random_pose_noise = N_NOISY is not None

    object_code, object_scale = parse_object_code_and_scale(
        args.object_code_and_scale_str
    )
    set_seed(42)  # Want this fixed so deterministic computation
    action_seq_dict = output_action_sequence_path(args)
    ################################################################################
    # # Read in data
    # grasp_config_dict_path = (
    #     args.input_grasp_config_dicts_path / f"{args.object_code_and_scale_str}.npy"
    # )
    # print(f"Loading grasp config dicts from: {grasp_config_dict_path}")
    # grasp_config_dict: Dict[str, Any] = np.load(
    #     grasp_config_dict_path, allow_pickle=True
    # ).item()

    # trans: np.ndarray = action_seq_dict["trans_action_sequence"]
    # rot: np.ndarray = action_seq_dict["rot_action_sequence"]
    # joint_angles: np.ndarray = action_seq_dict["joint_angles_action_sequence"]
    trans: np.ndarray = action_seq_dict['unified_trans']
    rot: np.ndarray = action_seq_dict['unified_rot']
    joint_angles: np.ndarray = action_seq_dict['unified_joint_angles']
    grasp_orientations: np.ndarray = action_seq_dict["grasp_orientations"]

    # Compute hand pose
    quat_wxyz = matrix_to_quat_wxyz(torch.from_numpy(rot)).numpy()
    hand_pose = hand_config_np_to_pose(
        trans=trans, rot=rot, joint_angles=joint_angles
    ).to(device)

    # Compute joint angle targets
    joint_angle_targets_array = compute_joint_angle_targets(
        hand_pose=hand_pose,
        grasp_orientations=torch.from_numpy(grasp_orientations).float().to(device),
        hand_model_type=args.hand_model_type,
    )
    init_joint_angles = (
        compute_init_joint_angles(
            hand_pose=hand_pose,
            grasp_orientations=torch.from_numpy(grasp_orientations).float().to(device),
            hand_model_type=args.hand_model_type,
        )
        if args.move_fingers_back_at_init
        else joint_angles
    )
    # Debug with single grasp
    if args.debug_index is not None:
        sim = IsaacValidator(
            gpu=args.gpu,
            validation_type=args.validation_type,
            hand_model_type=args.hand_model_type,
            mode="gui" if args.use_gui else "headless",
            start_with_step_mode=args.start_with_step_mode,
            use_cpu=args.use_cpu,
            use_point_cloud=args.use_point_cloud,
            save_point_cloud_id=args.output_point_cloud_path / args.object_code_and_scale_str,
        )
        sim.set_obj_asset(
            obj_root=str(args.meshdata_root_path / object_code / "coacd"),
            obj_file="coacd.urdf",
        )
        index = args.debug_index
        # In GUI mode
        # inital joint angles: weak contact
        # target joint angles: force contact
        sim.add_env(
            hand_quaternion_wxyz=quat_wxyz[index],
            hand_translation=trans[index],
            hand_qpos=init_joint_angles[index],
            obj_scale=object_scale,
            target_qpos=joint_angle_targets_array[index],
            # add_random_pose_noise=add_random_pose_noise,
            record=index in args.record_indices,
        )
        if len(args.use_point_cloud) != 0:
            sim._setup_point_cloud_camera()
        (
            y_pick,
            y_coll_object,
            y_coll_table,
            object_states_before_grasp,
        ) = sim.run_sim(action_seq=action_seq_dict)
        sim.reset_simulator()
        print(f"y_pick = {y_pick} ({np.mean(y_pick) * 100:.2f}%)")
        print(f"y_coll_object = {y_coll_object} ({np.mean(y_coll_object) * 100:.2f}%)")
        print(f"y_coll_table = {y_coll_table} ({np.mean(y_coll_table) * 100:.2f}%)")
        print(f"object_states_before_grasp = {object_states_before_grasp}")
        print("Ending...")
        
        return
    sim = IsaacValidator(
        gpu=args.gpu,
        validation_type=args.validation_type,
        hand_model_type=args.hand_model_type,
        mode="gui" if args.use_gui else "headless",
        start_with_step_mode=args.start_with_step_mode,
        use_cpu=args.use_cpu,
        use_point_cloud=args.use_point_cloud,
        save_point_cloud_id= args.output_point_cloud_path / args.object_code_and_scale_str,
    )
    # Run validation on all grasps
    batch_size = trans.shape[0]
    hand_model = HandModel(hand_model_type=args.hand_model_type, device=device)

    # Some final shape checking.
    assert quat_wxyz.shape == (batch_size, 4)
    assert joint_angles.shape == (batch_size, 16)
    assert hand_pose.shape == (batch_size, 3 + 6 + 16)
    assert grasp_orientations.shape == (batch_size, hand_model.num_fingers, 3, 3)
    assert joint_angle_targets_array.shape == (batch_size, 16)
    assert init_joint_angles.shape == (batch_size, 16)

    # Run for loop over minibatches of grasps.
    y_pick_array = []
    y_coll_object_array = []
    y_coll_table_array = []
    object_states_before_grasp_array = []
    max_grasps_per_batch = (
        args.max_grasps_per_batch
        if N_NOISY is None
        else args.max_grasps_per_batch // (N_NOISY + 1)
    )
    pbar = tqdm(
        range(math.ceil(batch_size / max_grasps_per_batch)),
        desc="evaling batches of grasps",
    )
    for i in pbar:
        start_index = i * max_grasps_per_batch
        end_index = min((i + 1) * max_grasps_per_batch, batch_size)
        sim.set_obj_asset(
            obj_root=str(args.meshdata_root_path / object_code / "coacd"),
            obj_file="coacd.urdf",
        )
        for index in range(start_index, end_index):
            sim.add_env(
                hand_quaternion_wxyz=quat_wxyz[index],
                hand_translation=trans[index],
                hand_qpos=init_joint_angles[index],
                obj_scale=object_scale,
                target_qpos=init_joint_angles[index], #joint_angle_targets_array[index],
                add_random_pose_noise=add_random_pose_noise,
                record=index in args.record_indices,
            )

            if N_NOISY is not None:
                for _ in range(N_NOISY):
                    sim.add_env(
                        hand_quaternion_wxyz=quat_wxyz[index],
                        hand_translation=trans[index],
                        hand_qpos=init_joint_angles[index],
                        obj_scale=object_scale,
                        target_qpos=joint_angle_targets_array[index],
                        add_random_pose_noise=add_random_pose_noise,
                        record=index in args.record_indices,
                    )
        if len(args.use_point_cloud) != 0:
            sim._setup_point_cloud_camera()
        (
            y_pick,
            y_coll_object,
            y_coll_table,
            object_states_before_grasp,
        ) = sim.run_sim(action_seq=action_seq_dict)
        y_pick_array.extend(y_pick)
        y_coll_object_array.extend(y_coll_object)
        y_coll_table_array.extend(y_coll_table)
        object_states_before_grasp_array.append(
            object_states_before_grasp.reshape(-1, 13)
        )
        sim.reset_simulator()
        pbar.set_description(
            f"evaling batches of grasps: mean_success = {np.mean(y_pick_array)}"
        )

        hand_model.set_parameters(hand_pose[start_index:end_index])

    # Aggregate results
    y_pick_array = np.array(y_pick_array)
    y_coll_object_array = np.array(y_coll_object_array)
    y_coll_table_array = np.array(y_coll_table_array)
    object_states_before_grasp_array = np.concatenate(
        object_states_before_grasp_array, axis=0
    )

    if N_NOISY is not None:
        y_pick_array = y_pick_array.reshape(batch_size, N_NOISY + 1)
        _y_pick_without_noise = y_pick_array[:, 0]
        y_pick_with_noise = y_pick_array[:, 1:]
        # Use mean of all noise samples
        mean_y_pick_with_noise = y_pick_with_noise.mean(axis=1)
        y_pick_array = mean_y_pick_with_noise

        y_coll_object_array = y_coll_object_array.reshape(batch_size, N_NOISY + 1)
        _y_coll_object_without_noise = y_coll_object_array[:, 0]
        y_coll_object_with_noise = y_coll_object_array[:, 1:]
        # Use mean of all noise samples
        mean_y_coll_object_with_noise = y_coll_object_with_noise.mean(axis=1)
        y_coll_object_array = mean_y_coll_object_with_noise

        y_coll_table_array = y_coll_table_array.reshape(batch_size, N_NOISY + 1)
        _y_coll_table_without_noise = y_coll_table_array[:, 0]
        y_coll_table_with_noise = y_coll_table_array[:, 1:]
        # Use mean of all noise samples
        mean_y_coll_table_with_noise = y_coll_table_with_noise.mean(axis=1)
        y_coll_table_array = mean_y_coll_table_with_noise

    assert y_pick_array.shape == (batch_size,)
    assert y_coll_object_array.shape == (batch_size,)
    assert y_coll_table_array.shape == (batch_size,)

    object_states_before_grasp_array = object_states_before_grasp_array.reshape(
        batch_size,
        (N_NOISY + 1 if N_NOISY is not None else 1),
        13,
    )

    y_coll_array = y_coll_object_array * y_coll_table_array

    y_PGS = y_pick_array * y_coll_array

    DEBUG = True
    if DEBUG:
        print(f"y_pick_array = {y_pick_array} ({y_pick_array.mean() * 100:.2f}%)")
        print(f"y_pick_array_idxs = {np.where(y_pick_array > 0.5)[0]}")
        print(
            f"y_coll_object_array = {y_coll_object_array} ({y_coll_object_array.mean() * 100:.2f}%)"
        )
        print(f"y_coll_object_array_idxs = {np.where(y_coll_object_array > 0.5)[0]}")
        print(
            f"y_coll_table_array = {y_coll_table_array} ({y_coll_table_array.mean() * 100:.2f}%)"
        )
        print(f"y_coll_table_array_idxs = {np.where(y_coll_table_array > 0.5)[0]}")
        print(f"y_coll_array = {y_coll_array} ({y_coll_array.mean() * 100:.2f}%)")
        print(f"y_coll_array_idxs = {np.where(y_coll_array > 0.5)[0]}")
        print(f"y_PGS = {y_PGS}")
        print(f"y_PGS_idxs = {np.where(y_PGS > 0.5)[0]}")

    sim_frac = np.mean(y_pick_array)
    new_pen_frac = np.mean(y_coll_array)
    eval_frac = np.mean(y_PGS)
    print("=" * 80)
    print(
        f"y_pick: {y_pick_array.sum().item()}/{batch_size} ({100 * sim_frac:.2f}%), "
        f"y_coll: {y_coll_array.sum().item()}/{batch_size} ({100 * new_pen_frac:.2f}%), "
        f"y_PGS = y_pick*y_coll: {y_PGS.sum().item()}/{batch_size} ({100 * eval_frac:.2f}%)"
    )
    print("=" * 80)

    evaled_grasp_config_dict = {
        **grasp_config_dict,
        "y_coll": y_coll_array,
        "y_pick": y_pick_array,
        "y_PGS": y_PGS,
        "object_states_before_grasp": object_states_before_grasp_array,
    }

    if args.save_to_file:
        assert args.output_evaled_grasp_config_dicts_path is not None
        print(
            f"Saving evaled grasp config dicts to: {args.output_evaled_grasp_config_dicts_path}"
        )
        args.output_evaled_grasp_config_dicts_path.mkdir(parents=True, exist_ok=True)
        np.save(
            file=(
                args.output_evaled_grasp_config_dicts_path
                / f"{args.object_code_and_scale_str}.npy"
            ),
            arr=evaled_grasp_config_dict,
            allow_pickle=True,
        )
        print(f"Done saving to: {args.output_evaled_grasp_config_dicts_path}")

    print("Attempting to destroy sim...")
    sim.destroy()
    print("Destroyed sim!")
    return evaled_grasp_config_dict

    # NOTE: Tried making this run in a loop over all objects, but had issues with simulator GPU memory leaks
    #       Instead, this script should be run for each object


def main() -> None:
    args = tyro.cli(tyro.conf.FlagConversionOff[SeqManipConfigDictArgs])
    print("=" * 80)
    print(f"args = {args}")
    print("=" * 80 + "\n")

    eval_grasp_config_dict(args)


if __name__ == "__main__":
    main()
