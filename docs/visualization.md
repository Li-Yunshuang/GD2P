# Visualization Tools

## Debugging Eval Grasp Config Dicts (Isaac Validator)

The following assumes you have `data/meshdata` and a dataset with `grasp_config_dicts` (e.g. generated as in [dataset_generation.md](dataset_generation.md)).

```
export MESHDATA_ROOT_PATH=data/meshdata
export DATASET_NAME=test
export OBJECT_CODE_AND_SCALE_STR=core-mug-5c48d471200d2bf16e8a121e6886e18d_0_0622
```

### Debug Prints

Change the `DEBUG` flag in `eval_grasp_config_dict.py` and/or `isaac_validator.py` to get more detailed debug info.

### Sim Visualization with GUI

You can visualize all hand-pose simulations in a GUI like so:

```
python gd2p/dataset_generation/scripts/eval_grasp_config_dict.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_grasp_config_dicts_path data/dataset/${DATASET_NAME}/grasp_config_dicts \
--output_evaled_grasp_config_dicts_path None \
--object_code_and_scale_str ${OBJECT_CODE_AND_SCALE_STR} \
--max_grasps_per_batch 5000 \
--save_to_file False \
--use_gui True
```

You can visualize a specific simulation in a GUI like so:

```
python gd2p/dataset_generation/scripts/eval_grasp_config_dict.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_grasp_config_dicts_path data/dataset/${DATASET_NAME}/grasp_config_dicts \
--output_evaled_grasp_config_dicts_path None \
--object_code_and_scale_str ${OBJECT_CODE_AND_SCALE_STR} \
--max_grasps_per_batch 5000 \
--save_to_file False \
--use_gui True \
--debug_index 0
```

You can visualize a specific simulation in a GUI with step mode like so:

```
python gd2p/dataset_generation/scripts/eval_grasp_config_dict.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_grasp_config_dicts_path data/dataset/${DATASET_NAME}/grasp_config_dicts \
--output_evaled_grasp_config_dicts_path None \
--object_code_and_scale_str ${OBJECT_CODE_AND_SCALE_STR} \
--max_grasps_per_batch 5000 \
--save_to_file False \
--use_gui True \
--debug_index 0 \
--start_with_step_mode True
```

When the GUI is in normal mode, press `<space>` to pause/start.

When the GUI is in step mode, the simulation is paused. Press `<space>` to take one sim step forward before pausing again. This is useful for detailed debugging and analysis.

Press `s` to switch between normal mode and step mode.

You can also move the fingers back extra far at pregrasp (a different strategy):

```
python gd2p/dataset_generation/scripts/eval_grasp_config_dict.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_grasp_config_dicts_path data/dataset/${DATASET_NAME}/grasp_config_dicts \
--output_evaled_grasp_config_dicts_path None \
--object_code_and_scale_str ${OBJECT_CODE_AND_SCALE_STR} \
--max_grasps_per_batch 5000 \
--save_to_file False \
--use_gui True \
--debug_index 0 \
--start_with_step_mode True \
--move_fingers_back_at_init True
```

### Sim Visualization with Output Video Files

You can record specific simulations to video files like so:

```
python gd2p/dataset_generation/scripts/eval_grasp_config_dict.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_grasp_config_dicts_path data/dataset/${DATASET_NAME}/grasp_config_dicts \
--output_evaled_grasp_config_dicts_path None \
--object_code_and_scale_str ${OBJECT_CODE_AND_SCALE_STR} \
--max_grasps_per_batch 5000 \
--save_to_file False \
--record_indices 0 1 2 3 4 5 6 7 8 9
```

## Visualize Hand Poses with Plotly

Visualize one hand pose on one object:

```
python gd2p/visualization/scripts/visualize_config_dict.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_config_dicts_path data/dataset/${DATASET_NAME}/grasp_config_dicts \
--object_code_and_scale_str ${OBJECT_CODE_AND_SCALE_STR} \
--idx_to_visualize 0
```

Visualize all hand poses on one object:

```
python gd2p/visualization/scripts/visualize_config_dict.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH} \
--input_config_dicts_path data/dataset/${DATASET_NAME}/grasp_config_dicts \
--object_code_and_scale_str ${OBJECT_CODE_AND_SCALE_STR} \
--visualize_all True
```

## Visualize the Hand Model

Inspect the hand model and its contact candidates:

```
python gd2p/visualization/scripts/visualize_hand_model.py
```

## Visualize the Object Model

Inspect an object model (sampled surface points, mesh):

```
python gd2p/visualization/scripts/visualize_object_model.py \
--object_code ${OBJECT_CODE_AND_SCALE_STR}
```

## Visualize Meshes with Plotly

Visualize multiple mesh files:

```
python gd2p/visualization/scripts/visualize_objs.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH}
```

## Visualize Meshes with Isaac Gym

Visualize the meshes in Isaac Gym:

```
python gd2p/visualization/scripts/visualize_objs_in_isaacgym.py \
--meshdata_root_path ${MESHDATA_ROOT_PATH}
```
