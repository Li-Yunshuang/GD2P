"""Headless PyBullet visualization of a planned pushing rollout.

Given the ``q_trajs.npy`` saved by ``run_pushing_motion_planning.py`` and the object
mesh, this renders one trajectory to a GIF (no GUI needed), placing the object with
the same frames the planner used (see ``gd2p/utils/frames.py``), so the object stands
upright on the table and the hand-object relative pose matches the dataset grasp.

Two modes:
  * ``--dynamic_object True`` (default): the object is a dynamic rigid body and the arm
    is driven with position control, so contacts are respected and you see the *real*
    push (the object slides/tips when the hand contacts it).
  * ``--dynamic_object False``: the object is pinned in place (useful to inspect only
    the arm+hand motion).

The object mesh should be the raw scaled mesh in the object (Oy, y-up) frame -- e.g.
``trimesh.load(meshdata/<code>/coacd/decomposed.obj).apply_scale(object_scale)`` -- the
frame correction in ``GraspMotionPlanningFrames`` rotates it upright.

Example:
    python gd2p/pushing_motion_planning/utils/render_rollout.py \\
        --q_trajs_path q_trajs.npy \\
        --object_mesh_path object_scaled.obj \\
        --traj_idx 0 --output_gif rollout.gif
"""

import pathlib
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import transforms3d
import tyro

import pybullet as pb

from gd2p.pushing_motion_planning.utils.visualizer import (
    create_urdf,
    set_robot_state,
    start_visualizer,
)
from gd2p.utils.frames import GraspMotionPlanningFrames


@dataclass
class RenderRolloutArgs:
    q_trajs_path: pathlib.Path  # q_trajs.npy saved by run_pushing_motion_planning.py
    object_mesh_path: pathlib.Path  # raw scaled object mesh in the Oy (y-up) frame
    traj_idx: int = 0
    output_gif: pathlib.Path = pathlib.Path("rollout.gif")

    dynamic_object: bool = True  # True: real push (dynamic obj + position control)

    # Object placement in the world (must match the planner's frames)
    nerf_frame_offset_W: Tuple[float, float, float] = (0.4, 0.0, 0.15)
    object_centroid_N: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # Dynamics (only used when dynamic_object=True)
    object_mass: float = 0.08
    object_friction: float = 0.5

    # Rendering
    n_capture_frames: int = 90
    camera_yaw: float = 55.0
    camera_pitch: float = -22.0
    camera_distance: float = 0.95
    fps: int = 15
    width: int = 600
    height: int = 450


def _object_pose_in_world(args: RenderRolloutArgs) -> Tuple[Tuple, Tuple]:
    frames = GraspMotionPlanningFrames(
        nerf_is_z_up=True,
        object_centroid_N_x=args.object_centroid_N[0],
        object_centroid_N_y=args.object_centroid_N[1],
        object_centroid_N_z=args.object_centroid_N[2],
        nerf_frame_offset_W_x=args.nerf_frame_offset_W[0],
        nerf_frame_offset_W_y=args.nerf_frame_offset_W[1],
        nerf_frame_offset_W_z=args.nerf_frame_offset_W[2],
    )
    X_W_N = frames.X_("W", "N")
    obj_xyz = (X_W_N[0, 3], X_W_N[1, 3], X_W_N[2, 3])
    qw = transforms3d.quaternions.mat2quat(X_W_N[:3, :3])
    obj_quat_wxyz = (qw[0], qw[1], qw[2], qw[3])
    return obj_xyz, obj_quat_wxyz


def render_rollout(args: RenderRolloutArgs) -> None:
    obj_xyz, obj_quat_wxyz = _object_pose_in_world(args)
    obj_urdf = create_urdf(obj_path=args.object_mesh_path)
    robot = start_visualizer(
        object_urdf_path=obj_urdf,
        obj_xyz=obj_xyz,
        obj_quat_wxyz=obj_quat_wxyz,
        gui=False,
    )
    obj_body = pb.getNumBodies() - 1
    pb.changeVisualShape(obj_body, -1, rgbaColor=[0.85, 0.1, 0.1, 1.0])
    obj_quat_xyzw = tuple(obj_quat_wxyz[1:]) + (obj_quat_wxyz[0],)

    q = np.asarray(np.load(args.q_trajs_path, allow_pickle=True)[args.traj_idx])
    assert q.ndim == 2 and q.shape[1] == 23, f"expected (T, 23), got {q.shape}"
    T = q.shape[0]

    actuatable = [
        i
        for i in range(pb.getNumJoints(robot))
        if pb.getJointInfo(robot, i)[2] != pb.JOINT_FIXED
    ]

    if args.dynamic_object:
        pb.changeDynamics(
            obj_body, -1, mass=args.object_mass, lateralFriction=args.object_friction,
            rollingFriction=5e-4, spinningFriction=5e-4,
        )
        # A static table exactly under the object base so it rests where the hand expects it.
        base_z = pb.getAABB(obj_body, -1)[0][2]
        col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[0.6, 0.6, 0.02])
        vis = pb.createVisualShape(
            pb.GEOM_BOX, halfExtents=[0.6, 0.6, 0.02], rgbaColor=[0.92, 0.92, 0.92, 1]
        )
        pb.createMultiBody(0, col, vis, basePosition=[obj_xyz[0] + 0.3, obj_xyz[1], base_z - 0.02])
        for j in range(pb.getNumJoints(robot)):
            pb.changeDynamics(robot, j, lateralFriction=1.0)
        set_robot_state(robot, q[0])
        for _ in range(80):
            pb.stepSimulation()
    else:
        # Pin the object static (the collision-off approach would otherwise shove it).
        pb.changeDynamics(obj_body, -1, mass=0)

    view = pb.computeViewMatrixFromYawPitchRoll(
        list(obj_xyz), distance=args.camera_distance,
        yaw=args.camera_yaw, pitch=args.camera_pitch, roll=0, upAxisIndex=2,
    )
    proj = pb.computeProjectionMatrixFOV(52, args.width / args.height, 0.05, 4.0)

    n_waypoints = 700 if args.dynamic_object else T
    step = max(1, T // n_waypoints)
    cap_every = max(1, (T // step) // args.n_capture_frames)
    imgs: List[np.ndarray] = []
    c = 0
    for i in range(0, T, step):
        if args.dynamic_object:
            pb.setJointMotorControlArray(
                robot, actuatable, pb.POSITION_CONTROL,
                targetPositions=list(q[i]), forces=[80.0] * 7 + [8.0] * 16,
            )
            for _ in range(6):
                pb.stepSimulation()
        else:
            set_robot_state(robot, q[i])
            pb.resetBasePositionAndOrientation(obj_body, list(obj_xyz), obj_quat_xyzw)
        if c % cap_every == 0:
            _, _, rgb, _, _ = pb.getCameraImage(
                args.width, args.height, view, proj, renderer=pb.ER_TINY_RENDERER
            )
            imgs.append(
                np.reshape(np.array(rgb, dtype=np.uint8), (args.height, args.width, 4))[:, :, :3]
            )
        c += 1

    import imageio

    args.output_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(args.output_gif), imgs, fps=args.fps, loop=0)
    print(f"Saved {len(imgs)}-frame rollout GIF to {args.output_gif}")


def main() -> None:
    render_rollout(tyro.cli(RenderRolloutArgs))


if __name__ == "__main__":
    main()
