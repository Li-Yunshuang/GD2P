# Dataset Generation

Follow these instructions if you want to generate the dataset yourself, instead of using the provided dataset (see [download](download.md)). To do this, you will still need the meshdata at `data/meshdata`. For these next steps, we will be creating a dataset in `data/dataset/NEW`.

GD2P generates a dataset of pre-contact dexterous hand poses for nonprehensile pushing/pulling. Unlike Get-a-Grip, the pipeline does **not** use NeRFs: object point clouds are captured directly from cameras inside the Isaac Gym simulation during evaluation, and these point clouds are encoded into Basis Point Set (BPS) features that condition the diffusion model.

First run the following (change as needed):
```
export DATASET_NAME=NEW
export MESHDATA_ROOT_PATH=data/meshdata
```

## 0. Contact Candidates (Optional)

We provide the contact candidates we used at `assets/allegro_hand_description/contact_points_precision_whole_hand.json`, emphasizing a distribution across the whole hand to facilitate pushing and pulling. To regenerate them:

```
python gd2p/dataset_generation/scripts/generate_allegro_contact_points_precision_push.py
```

You can inspect the contact candidates with:

```
python gd2p/visualization/scripts/visualize_hand_model.py
```

## 1. Object Selection

Select objects and scales to generate data for:

```
python gd2p/dataset_generation/scripts/generate_object_code_and_scales_txt.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--output_object_code_and_scales_txt_path data/dataset/${DATASET_NAME}/object_code_and_scales.txt \
--min_object_scale 0.05 \
--max_object_scale 0.1 \
--num_scales_per_object 3
```

To generate for fewer objects while testing, set `--max_num_object_codes`:

```
python gd2p/dataset_generation/scripts/generate_object_code_and_scales_txt.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--output_object_code_and_scales_txt_path data/dataset/${DATASET_NAME}/object_code_and_scales.txt \
--min_object_scale 0.05 \
--max_object_scale 0.1 \
--num_scales_per_object 3 \
--max_num_object_codes 20
```

## 2. Hand Pose Generation

Generate pre-contact hand poses for each object and scale:

```
python gd2p/dataset_generation/scripts/generate_hand_config_dicts.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_object_code_and_scales_txt_path data/dataset/${DATASET_NAME}/object_code_and_scales.txt \
--output_hand_config_dicts_path data/dataset/${DATASET_NAME}/hand_config_dicts
```

Generate the per-finger motion directions for each hand pose:

```
python gd2p/dataset_generation/scripts/generate_grasp_config_dicts.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_hand_config_dicts_path data/dataset/${DATASET_NAME}/hand_config_dicts \
--output_grasp_config_dicts_path data/dataset/${DATASET_NAME}/grasp_config_dicts
```

## 3. Simulation Evaluation + Point Cloud Capture

Evaluate the hand poses in Isaac Gym and capture object point clouds from simulated cameras (`--use_point_cloud` selects which camera views to use: `front`, `left`, `right`, `back`). The point clouds are saved to `--output_point_cloud_path` and later encoded into BPS features.

```
python gd2p/dataset_generation/scripts/eval_all_grasp_config_dicts.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_grasp_config_dicts_path data/dataset/${DATASET_NAME}/grasp_config_dicts \
--output_evaled_grasp_config_dicts_path data/dataset/${DATASET_NAME}/evaled_grasp_config_dicts \
--output_point_cloud_path data/dataset/${DATASET_NAME}/point_clouds \
--use_point_cloud front left right back \
--num_random_pose_noise_samples_per_grasp 5
```

To evaluate / debug a single object in the GUI, use `eval_grasp_config_dict.py` directly (see [visualization](visualization.md)).

## 4. (Optional) Augmentation and Merge

Augment the evaluated dataset with random noise and re-evaluate, then merge with the originals:

```
python gd2p/dataset_generation/scripts/augment_grasp_config_dicts.py \
--input_evaled_grasp_config_dicts_path data/dataset/${DATASET_NAME}/evaled_grasp_config_dicts \
--output_augmented_grasp_config_dicts_path data/dataset/${DATASET_NAME}/augmented_grasp_config_dicts

python gd2p/dataset_generation/scripts/eval_all_grasp_config_dicts.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_grasp_config_dicts_path data/dataset/${DATASET_NAME}/augmented_grasp_config_dicts \
--output_evaled_grasp_config_dicts_path data/dataset/${DATASET_NAME}/evaled_augmented_grasp_config_dicts \
--num_random_pose_noise_samples_per_grasp 5

python gd2p/dataset_generation/scripts/merge_evaled_grasp_config_dicts.py \
--input_evaled_grasp_config_dicts_paths data/dataset/${DATASET_NAME}/evaled_grasp_config_dicts data/dataset/${DATASET_NAME}/evaled_augmented_grasp_config_dicts \
--output_evaled_grasp_config_dicts_path data/dataset/${DATASET_NAME}/final_evaled_grasp_config_dicts
```

If you skip augmentation, you can use `evaled_grasp_config_dicts` directly as your `final_evaled_grasp_config_dicts`.

## 5. Build the BPS Training Dataset

Split objects into train/val/test and encode the point clouds + evaluated hand poses into BPS-conditioned `.h5` datasets. These are the files consumed by the diffusion training script.

```
# Split into train/val/test by object
python gd2p/generative_model/scripts/create_train_val_test_split.py \
--input_evaled_grasp_config_dicts_path data/dataset/${DATASET_NAME}/final_evaled_grasp_config_dicts

# Encode point clouds + hand poses into BPS .h5 datasets
python gd2p/generative_model/scripts/create_pushing_dataset.py
```

The resulting `data/dataset/${DATASET_NAME}/bps_pushing_dataset/{train,val,test}_dataset.h5` files are used by `train_bps_sampler_pushing_model.py` (see the [README](../README.md#model-training)).

## Useful Information

To track progress during a large run (point it at the folder you care about, e.g. `hand_config_dicts`, and give the total number of objects and an update interval in seconds):

```
python gd2p/dataset_generation/scripts/visualize_progress_bar.py \
--path data/dataset/${DATASET_NAME}/hand_config_dicts \
--total 17000 \
--time_interval_sec 5
```

## LEAP Hand

We primarily use the Allegro Hand, but our framework is hand-agnostic and we have integrated the LEAP hand into the dataset generation code. See `assets/leap_hand_simplified` and `gd2p/dataset_generation/utils/leap_hand_info.py` for details, and [custom_hand.md](custom_hand.md) for integrating your own hand.

Using the same objects as above, generate the LEAP dataset by passing `--hand_model_type LEAP`:

```
python gd2p/dataset_generation/scripts/generate_hand_config_dicts.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_object_code_and_scales_txt_path data/dataset/${DATASET_NAME}/object_code_and_scales.txt \
--output_hand_config_dicts_path data/dataset/${DATASET_NAME}/leap_hand_config_dicts \
--hand_model_type LEAP

python gd2p/dataset_generation/scripts/generate_grasp_config_dicts.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_hand_config_dicts_path data/dataset/${DATASET_NAME}/leap_hand_config_dicts \
--output_grasp_config_dicts_path data/dataset/${DATASET_NAME}/leap_grasp_config_dicts \
--hand_model_type LEAP

python gd2p/dataset_generation/scripts/eval_all_grasp_config_dicts.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_grasp_config_dicts_path data/dataset/${DATASET_NAME}/leap_grasp_config_dicts \
--output_evaled_grasp_config_dicts_path data/dataset/${DATASET_NAME}/leap_evaled_grasp_config_dicts \
--output_point_cloud_path data/dataset/${DATASET_NAME}/point_clouds \
--use_point_cloud front left right back \
--num_random_pose_noise_samples_per_grasp 5 \
--hand_model_type LEAP
```
