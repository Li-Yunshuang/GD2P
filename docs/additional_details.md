# Additional Details

## Frames and Conventions

### Isaac Gym World Y-up Frame (Wy Frame)

Isaac Gym is set up so that the Y-axis is up and gravity points along -Y. We place the table such that the table surface is at y=0. An object with 0 translation and 0 rotation rests on the table in this frame.

### World / Planning Y-up Frame (Ny Frame)

The `N` frame is the world frame in which the object is placed for evaluation and planning; it coincides with the Isaac Gym world Y-up frame. The motion-planning code (`gd2p/utils/frames.py`, `GraspMotionPlanningFrames`) exposes a `nerf_is_z_up` flag and uses the `N` naming for historical reasons (it is inherited from the Get-a-Grip codebase); no NeRF is used in GD2P.

### Object Y-up Frame (Oy Frame)

The Object Y-up frame is centered at the object bounding box's center with Y-up. All config dicts store the hand pose `T_OH` and finger directions `d_i` in the Oy frame.

## Robot

### Allegro Hand

Although our framework is agnostic to the specific hand hardware, this codebase primarily supports the Allegro hand, which has four fingers.

Allegro wrist pose frame:

- The Allegro Hand's origin is roughly at the base of its middle finger, with the Y-axis along the direction from middle finger to index finger and the Z-axis along the direction from middle finger base to tip.

Allegro urdf links:

- link 0 - 3 is fore finger (link 3 tip is fore fingertip)
- link 4 - 7 is middle finger (link 7 tip is middle fingertip)
- link 8 - 11 is ring finger (link 11 tip is ring fingertip)
- link 12 - 15 is thumb (link 15 tip is thumbtip)

Allegro urdf details:

- The urdf comes from [simlabrobotics/allegro_hand_ros_v4](https://github.com/simlabrobotics/allegro_hand_ros_v4/blob/master/src/allegro_hand_description/allegro_hand_description_right.urdf)
- We modify the urdf to have 6 "virtual joints" (one each for translation xyz and rotation RPY), which allows us to move the hand in 6 DOF (used to move the hand during evaluation)
- We use the abbreviation "algr" for the Allegro hand in our codebase

### LEAP Hand

We also integrate the LEAP hand (16-DOF, four fingers). See `assets/leap_hand_simplified`, `gd2p/dataset_generation/utils/leap_hand_info.py`, and [custom_hand.md](custom_hand.md). Pass `--hand_model_type LEAP` to the dataset-generation scripts.

### Franka Research 3

Although our framework is agnostic to the specific arm hardware, this codebase currently supports the Franka Research 3 arm.

- We use the abbreviation "fr3" for the Franka Research 3 arm in our codebase
- Our full hardware setup includes a Franka Research 3 arm, an Allegro hand, a wrist-mounted Zed 2i camera, and a table. These are all modeled in `fr3_algr_zed2i.urdf` (in our custom fork of `curobo`)
- `curobo` requires the robot to be modeled as a set of collision spheres, which is done manually
- `curobo` is typically visualized using Isaac Sim, but we had issues using it, so we use pybullet for visualization

## DexGraspNet

Many components of the dataset generation code originated from [DexGraspNet](https://github.com/PKU-EPIC/DexGraspNet). For additional information about mesh processing, other hand models, and more, please refer to their repository.

We don't use DexGraspNet's [TorchSDF](https://github.com/wrc042/TorchSDF/tree/main) because of build issues on newer torch and cuda versions. Instead, we integrate its source code into [kaolin](https://github.com/NVIDIAGameWorks/kaolin), which is able to build it properly.

## tyro

This codebase makes extensive use of [tyro](https://brentyi.github.io/tyro/), which generates command-line interfaces (CLIs) and configuration objects for Python functions. This results in:

- Easy-to-use CLIs for running experiments — add `--help` to any command to get a helpful message.
- Nicely type-annotated Python code that is easy to read for both humans and machines (IDEs, linters, etc.)
- `dataclass` objects used as configs or args to all scripts.
- Every script has an equivalent function that can be called from Python with the same arguments passed through a `dataclass` object.

Note: more complex scripts may have `Union` arguments that make the `--help` message more involved; pass the subcommand first (e.g. `python script.py subcommand --help`) to see its options.
