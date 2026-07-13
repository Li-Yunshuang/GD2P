# Download

Download the object meshes (`meshdata`) and the evaluated pushing/pulling hand-pose datasets (Allegro and LEAP) from:
[**Google Drive**](https://drive.google.com/drive/folders/1c0y4Uhz9P-O8kP2tcMqsLbPsF8Gx1p4Z?usp=sharing)

> **Note:** The full dataset is large, so components can be downloaded selectively. The sections below describe the components and their on-disk formats. The format reference at the bottom does not depend on hosting and is useful for working with the data right away.

## Components

The release will provide the following, hosted externally (the full dataset is large, so components can be downloaded selectively):

- **`meshdata`** — the object meshes (needed for all dataset generation and motion planning).
- **`final_evaled_grasp_config_dicts`** — evaluated pre-contact hand poses with success labels (Allegro and LEAP).
- **`point_clouds`** — object point clouds captured from the Isaac Gym cameras (used to compute BPS features).
- **`bps_pushing_dataset`** — the BPS-conditioned `.h5` datasets (`train`/`val`/`test`) consumed directly by the diffusion training script.
- **`bps_sampler_model`** — a pre-trained diffusion sampler checkpoint for generating pushing/pulling hand poses.

A small test subset (`test_meshdata`, a handful of objects) is included for quickly trying the pipeline end-to-end.

## Dataset Details

### final_evaled_grasp_config_dicts

Directory structure:

```
final_evaled_grasp_config_dicts
├── <object_code_and_scale_str>.npy
├── <object_code_and_scale_str>.npy
└── ...
```

Our definition of hand poses (precision grasps) from the paper:

```
We parameterize precision grasps as `G = (T_OH, theta, d_1, ..., d_n_f)`:
- `T_OH`: The hand pose relative to the object, belongs to the space SE(3).
- `theta`: The pre-grasp joint configuration, belongs to the space R^n_j.
- `d_i`: The direction in which the ith fingertip moves during the grasp, belongs to the space S^2.

The data are stored as tuples `{(G^k, y^k_coll, y^k_pick, y^k_PGS)}`, where each `y^k` is a binary (0/1) label generated in Isaac Gym:
- `y_coll`: 1 if the hand pose passes the collision/penetration check (no unwanted penetration with the object or table); `y_coll = y_coll_object AND y_coll_table`.
- `y_pick`: 1 if the simulated pushing/pulling motion successfully moved the object.
- `y_PGS`: the overall success label, `y_PGS = y_pick AND y_coll`.
```

Each stored `.npy` is named `<object_code_and_scale_str>.npy` (e.g. `core-mug-5c48d471200d2bf16e8a121e6886e18d_0_0622.npy` for `object_code=core-mug-5c48d471200d2bf16e8a121e6886e18d`, `object_scale=0.0622` => `<object_code>_<object_scale_4_decimals>.npy`), which stores a config dict: a `dict` whose values are numpy arrays of shape `(B, ...)` for a batch of `B` poses.

`T_OH` and `d_i` are stored in the Oy frame.

Read a file like so:

```
config_dict = np.load('core-mug-5c48d471200d2bf16e8a121e6886e18d_0_0622.npy', allow_pickle=True).item()
config_dict.keys()
```

#### Hand Config Dict

Pregrasp wrist pose and joint angles:

```
hand_config_dict['trans'].shape == (batch_size, 3)
hand_config_dict['rot'].shape == (batch_size, 3, 3)
hand_config_dict['joint_angles'].shape == (batch_size, 16)
```

It may also have `_start`-suffixed keys (the values at the start of optimization), purely for debugging.

#### Grasp Config Dict

Same as the hand config dict, plus:

```
grasp_config_dict['grasp_orientations'].shape == (batch_size, n_fingers, 3, 3)
```

`grasp_orientations` are rotation matrices specifying the direction/orientation each finger moves, with the z-dim along the approach direction and the y-dim along the finger-to-fingertip direction (made perpendicular to z). The directions `d_i` are `grasp_config_dict['grasp_orientations'][:, i, :, 0]`. The full rotation matrix is stored to avoid recomputing forward kinematics.

#### Evaled Grasp Config Dict

Same as the grasp config dict, plus the simulation labels:

```
evaled_grasp_config_dict['y_PGS'].shape == (batch_size,)
evaled_grasp_config_dict['y_pick'].shape == (batch_size,)
evaled_grasp_config_dict['y_coll'].shape == (batch_size,)
```

#### Hand Poses in Neural Networks

When used as input to / output from the diffusion model, a hand pose is represented as a compact vector `(xyz, rot6d, theta, d_1, ..., d_n_f)`.

- `xyz`: wrist position in Oy frame.
- `rot6d`: wrist rotation in Oy frame (first two columns of the rotation matrix).
- `theta`: pre-grasp joint configuration.
- `d_i`: per-finger motion direction in Oy frame (on S^2).

We use "config" / "config dict" for the dict representation above, and "grasp" for the compact vector representation.

### meshdata

Directory structure:

```
meshdata
├── <object_code>
│   └── coacd
│       ├── coacd_convex_piece_0.obj
│       ├── ...
│       ├── coacd.urdf
│       ├── decomposed.obj
│       └── model.config
└── ...
```

`coacd.urdf` is used for simulation (made up of the `coacd_convex_piece_X.obj` meshes). `decomposed.obj` is a single mesh used for hand-pose generation and collision checking / visualization.

Objects are:

- Scaled such that the largest bounding-box extent is 2 meters (very large, so we use small object scales).
- Centered at the center of the object bounding box.

### point_clouds

Object point clouds captured from cameras inside the Isaac Gym simulation (saved as `.npy`). They are encoded into BPS features by `gd2p/generative_model/scripts/create_pushing_dataset.py`, which writes the `bps_pushing_dataset` `.h5` files.

### bps_pushing_dataset

The BPS-conditioned datasets consumed by `train_bps_sampler_pushing_model.py`:

```
bps_pushing_dataset
├── train_dataset.h5
├── val_dataset.h5
└── test_dataset.h5
```

Each `.h5` stores the compact hand-pose vectors (`/grasps`), the per-object BPS features (`/bpss`), the basis points, the simulation labels (`/y_PGS`, `/y_pick`, `/y_coll`), and object metadata.

## Model Details

### bps_sampler_model

The pre-trained diffusion sampler checkpoint:

```
bps_sampler_model
└── <datetime>
    └── <filename>.pth
```
