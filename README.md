<h1 align="center">SoftSkill</h1>

<p align="center">
  <strong>Unlocking reliable dexterous manipulation from real-world online learning through a soft hand</strong>
</p>

<p align="center">
  <a href="https://opendrivelab.com/SoftSkill">🌐 Website</a> |
  <a href="https://arxiv.org/pdf/2612.47051">📄 Paper</a> |
  <a href="#-experiments">🎬 Experiments</a> |
  <a href="#-method">🧩 Method</a> |
  <a href="https://huggingface.co/datasets/OpenDriveLab-org/SoftSkill_dataset">🤗 Dataset</a> |
  <a href="#-getting-started">🚀 Getting started</a>
</p>

## 🦾 Highlights

- **New manipulation paradigm** inspired by human dexterity that harnesses imitation-guided real-world reinforcement learning to control an artificial muscle–actuated soft hand through a small set of motion primitives, enabling dexterous manipulation across diverse objects.
- **The soft hand's mechanical intelligence simplifies multifinger control** by offloading continuous contact adjustments from the learned policy to its compliant structure. Enabled by this compliance, discrete motion primitives transform continuous, high-dimensional manipulation into independently optimized contact stages, circumventing the exploration and sparse-reward bottlenecks that typically render long-horizon real-world reinforcement learning intractable.
- **This paradigm opens new avenues for reliable, data-efficient manipulation across diverse real-world tasks.** It adapts rapidly to new environments and recovers from human-induced perturbations. Its capabilities extend to long-horizon tasks involving fine manipulation and dynamic interactions with water, generalizing to unseen objects without additional training.

<a name="experiments"></a>

## 🎬 Experiments

The paper compares fine-tuned π0.5 (SFT) with SoftSkill after online adaptation over **30 trials per policy per task**.

| Task | Adaptive grasping | Page turning | Ingredient rinsing |
| :--- | :---: | :---: | :---: |
| Video | <video src="https://github.com/user-attachments/assets/e8f26462-8b79-4c34-9df9-4ce03b247179" width="260" controls muted loop playsinline preload="metadata" aria-label="Adaptive grasping"></video> | <video src="https://github.com/user-attachments/assets/4b8f8ce9-66af-4fb9-9a63-e4effea35ba7" width="260" controls muted loop playsinline preload="metadata" aria-label="Page turning"></video> | <video src="https://github.com/user-attachments/assets/1debb3cd-2acf-4226-923f-7a6f28c6c8c2" width="260" controls muted loop playsinline preload="metadata" aria-label="Ingredient rinsing"></video> |
| π0.5 (SFT) | 25/30 (83.3%) | 24/30 (80.0%) | 16/30 (53.3%) |
| **SoftSkill** | **30/30 (100%)** | **30/30 (100%)** | **28/30 (93.3%)** |

In six additional environments, SoftSkill completed **180/180** grasping trials after online adaptation.

<a name="method"></a>

## 🧩 Method

[![Overview of SoftSkill. Handheld demonstration collection and reusable hand motions lead to stage-specific online learning and tests on new objects and environments.](docs/media/overview.png)](docs/media/overview.png)

<a name="dataset"></a>

## 📊 Dataset

[🤗 SoftSkill Dataset](https://huggingface.co/datasets/OpenDriveLab-org/SoftSkill_dataset)

<a name="getting-started"></a>

## 🚀 Getting started

| Workflow | What you need |
| --- | --- |
| [🎮 Collect and process](#-install-the-collection-environment) | Ubuntu 22.04, ROS 2 Humble, Conda, VR headset, wrist camera and RealSense |
| [🧠 Fine-tune π0.5](#-train-a-π05-policy) | Linux, CUDA 12-compatible NVIDIA GPU, Git and uv |
| [🤖 Run π0.5 on Piper](#-π05-inference-on-the-robot) | Trained policy, Piper, soft hand and both cameras |
| [🎯 Train and deploy RL](#-stage-specific-reinforcement-learning) | Fine-tuned policy, matching dataset, stage labels and robot for online learning |

### Define your task

Replace `my_task` with a task ID from the table below or create your own. Set the same ID in each terminal.

```bash
export TASK_NAME=my_task
```

<details>
<summary>Create a task or select an existing hand profile</summary>

| Task ID | Prompts | Hand profile |
| --- | --- | --- |
| `adaptive_grasping` | [Task](configs/tasks/adaptive_grasping.json) | [Gestures](configs/gestures/adaptive_grasping.json) |
| `page_turning` | [Task](configs/tasks/page_turning.json) | [Gestures](configs/gestures/page_turning.json) |
| `ingredient_rinsing` | [Task](configs/tasks/ingredient_rinsing.json) | [Gestures](configs/gestures/ingredient_rinsing.json) |

Some gesture parameters differ from those reported in the paper because we recalibrated them after replacing the soft hand.

For a new task, copy the [template](configs/task.example.json) and edit the prompts in stage order.

```bash
cp -n configs/task.example.json "configs/tasks/${TASK_NAME:?Set TASK_NAME first}.json"
```

```json
{
  "name": "Sort blocks",
  "gesture_profile": "my_task.json",
  "stages": [
    {"prompt": "Pick up the block.", "observed_gestures": [0, 1]},
    {"prompt": "Place the block in the tray.", "observed_gestures": [1, 0]}
  ]
}
```

For VR hand control or robot execution, create `configs/gestures/my_task.json`. Set `task` to the task ID and describe the hardware in `source`. In `sequences`, define reset (`0`) and at least one active gesture. Each step sends `message` and waits `seconds`. Verify commands for your hand. `observed_gestures` only labels stages.

</details>

VR hand control and robot execution require a gesture profile. Keep task and gesture files identical across hosts.

<a name="install-the-collection-environment"></a>

## 🔧 Install the collection environment

On the recording or robot host, use Ubuntu 22.04 x86-64 with Conda and the [ROS 2 Humble apt repository](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html). The installer sets up ROS Base, Python 3.10 and the `softskill` environment.

```bash
bash data_collection/scripts/install.sh
```

<details>
<summary>First installation and device permissions</summary>

- Install [Miniforge](https://github.com/conda-forge/miniforge#install) if needed, initialize Conda for Bash and reopen the terminal.
- Complete **Set locale** and **Setup Sources** in the ROS guide. Run the installer as a normal user in a shell without other ROS workspaces.
- For camera or serial permission errors, run `sudo usermod -aG video,dialout "$USER"` and sign out and back in.
- Install `librealsense2-udev-rules` using the [RealSense Linux guide](https://github.com/realsenseai/librealsense/blob/master/doc/distribution_linux.md) and reconnect the camera.
- After moving the workspace or editing ROS packages, run `bash data_collection/scripts/build_ros.sh`.

</details>

<a name="record-a-demonstration"></a>

## 🎮 Record a demonstration

Start with Step 1, choose Step 2 or 3, then finish with Step 4.

**For π0.5 training, use VR with both cameras.** Manus finger angles need a separate mapping to gesture IDs.

### Step 1. Start the VR service

Connect the headset by USB, enable USB debugging and approve the host. Install **SoftSkill VR** once. Keep the service running in terminal 1.

```bash
adb -d install hardware/vr/SoftSkill-VR.arm64-v8a.apk
bash data_collection/scripts/launch_vr.sh
```

When `Server is listening` appears, open **SoftSkill VR**, enter `127.0.0.1` and port `8018`, then select **Login**.

| Left controller | Action in both modes |
| --- | --- |
| X | Start recording, or keep a completed episode and start the next |
| Y | Discard a completed episode and record it again |
| LT | Advance the instruction, or end the episode on the last instruction |
| LG | Smooth poses, solve offline IK and smooth joint angles for the completed episode |

### Step 2. Collect with VR

**Terminal 2** — On the right controller, RT, RG and A select gestures 1, 2 and 3. Press the active button again to reset. LT changes only the prompt.

```bash
python3 data_collection/collect_vr.py --task "$TASK_NAME"
```

### Step 3. Collect with Manus

**Terminal 2 · Manus Bridge** — Install the matching Linux SDK. Enter the folder containing `libManusSDK.so` when prompted or set `MANUS_SDK_LIB_DIR`. Keep the Bridge running.

```bash
bash data_collection/scripts/launch_manus.sh
```

**Terminal 3 · Manus recorder**

```bash
python3 data_collection/collect_manus.py --task "$TASK_NAME"
```

### Step 4. Post-process recordings

Recordings go to `records/<task-id>/` by default. Press **LG** after an episode or process the folder later.

```bash
python3 data_collection/process.py --dataset-dir "records/${TASK_NAME:?Set TASK_NAME first}"
```

Both modes run IK only after recording. Check `ik_failures` before training. Failed frames reuse the last solution or zero until the first success.

<details>
<summary>Recording files</summary>

New episodes continue from the highest index.

| File for episode 001 | Contents |
| --- | --- |
| `recording_001_control.json` | Prompts, hand commands, serial settings and alignment |
| `recording_001.csv` | Time, prompt, raw controller pose, mapped pose (m, degrees), hand commands and optional arm feedback |
| `recording_001.mp4` | Wrist RGB video |
| `recording_001_video_timestamps.csv` | Frame times for synchronization |
| `recording_001_realsense_rgb.mp4` | Front RealSense RGB video |
| `recording_001_realsense_depth_z16/` | 16-bit PNG depth frames when enabled |
| `recording_001_joint.csv` | Six smoothed joint angles in radians plus time, prompt, gripper and hand fields |

VR records `gesture`. Manus records `manus_0` through `manus_19`. `vr_held` and `manus_held` identify reused samples.

Use `--segment 1` for a single episode. Existing joint CSVs are skipped unless you pass `--overwrite`.

</details>

<a name="train-a-π05-policy"></a>

## 🧠 Train a π0.5 policy

**GPU host** · Use processed VR recordings or set `--data-dir` to a downloaded [dataset](https://huggingface.co/datasets/OpenDriveLab-org/SoftSkill_dataset) folder.

```bash
bash training/install.sh
```

```bash
WANDB_MODE=offline bash training/train.sh \
  --data-dir "records/${TASK_NAME:?Set TASK_NAME first}" \
  --repo-id "softskill/${TASK_NAME}" \
  --num-train-steps 30000 --save-interval 5000 \
  --batch-size 16 --action-horizon 32
```

Use a new `--repo-id` for changed data.

<details>
<summary>Training examples</summary>

**Download and train on published demonstrations**

```bash
uvx --from huggingface_hub hf download OpenDriveLab-org/SoftSkill_dataset \
  --repo-type dataset --include "Bookmark-aware page turning/*" \
  --local-dir "$HOME/datasets/SoftSkill"
```

```bash
WANDB_MODE=offline bash training/train.sh \
  --data-dir "$HOME/datasets/SoftSkill/Bookmark-aware page turning" \
  --repo-id softskill/page_turning_93 \
  --gesture-action-mode gesture_continuous \
  --num-train-steps 30000 --save-interval 5000 \
  --batch-size 16 --action-horizon 32
```

**Collect your own data after [starting VR](#step-1-start-the-vr-service)**

```bash
python3 data_collection/collect_vr.py --task ingredient_rinsing
python3 data_collection/process.py --dataset-dir records/ingredient_rinsing
```

**Train on the GPU host**

```bash
WANDB_MODE=offline bash training/train.sh \
  --data-dir records/ingredient_rinsing \
  --repo-id dexhand/wash_the_rice_rgb_100_ck64 \
  --gesture-action-mode gesture_continuous \
  --num-train-steps 300000 \
  --save-interval 10000 \
  --batch-size 16 \
  --action-horizon 64
```

</details>

<details>
<summary>Training options and output paths</summary>

| Option | Use |
| --- | --- |
| `--prepare-only` | Convert data and compute statistics |
| `--exp-name NAME` | Start a separate run |
| `--resume` | Continue the latest checkpoint |
| `--overwrite` | **Delete this run’s checkpoints and restart** |

- Data — `lerobot/<repo-id>__gesture_continuous/`
- Checkpoints — `checkpoints/pi05_dexhand_gesture_dualcam_lora/<exp-name>/<step>/`

</details>

<a name="π05-inference-on-the-robot"></a>

## 🤖 π0.5 inference on the robot

### Start the policy server

**GPU host** · Select a checkpoint containing `params/` and `assets/`.

```bash
bash inference/install_server.sh
read -er -p "Trained π0.5 checkpoint directory > " CHECKPOINT_DIR &&
inference/.venv/bin/python inference/server.py --checkpoint-dir "$CHECKPOINT_DIR"
```

### Start the cameras and Piper

**Robot host** · Install the [collection environment](#-install-the-collection-environment) first.

```bash
bash inference/install_client.sh
v4l2-ctl --list-devices
```

Use your wrist and RealSense color device IDs. Run each service in a separate terminal.

```bash
bash inference/launch_camera.sh wrist /dev/video8
```

```bash
bash inference/launch_camera.sh front /dev/video6
```

<details>
<summary>Preview camera feeds</summary>

If needed, install the viewer with `sudo apt-get install ros-humble-rqt-image-view`.

```bash
source /opt/ros/humble/setup.bash
PATH="/usr/bin:$PATH" ros2 run rqt_image_view rqt_image_view
```

Select `/wrist_camera/image_raw` or `/front_camera/image_raw`.

</details>

**Starting Piper enables the arm.** Verify the CAN adapter, clear the workspace and keep the emergency stop within reach.

```bash
bash data_collection/scripts/launch_piper.sh
```

With multiple adapters, specify the arm’s USB address, e.g. `bash data_collection/scripts/launch_piper.sh 1-6:1.0`.

### Run the robot client

**`--execute` resets the hand and homes the arm immediately.** Check the hand profile, port and path to zero.

```bash
python3 inference/client.py --task "$TASK_NAME" --execute --hand-port /dev/ttyUSB0 --baudrate 115200
```

At `Arm at zero`, press **Enter**. For multi-stage tasks, send the stage number from another terminal.

```bash
source data_collection/scripts/activate.sh
ros2 topic pub --once /instruction std_msgs/msg/String "{data: '2'}"
```

<a name="stage-specific-reinforcement-learning"></a>

## 🎯 Stage-specific reinforcement learning

### Train the RL token

**GPU host** · Use a π0.5 checkpoint (horizon ≥ 16) and its LeRobot dataset.

```bash
read -er -p "Fine-tuned π0.5 checkpoint directory > " SFT_DIR &&
bash rl/train_rl_token.sh --checkpoint-dir "$SFT_DIR" \
  --optimizer adamw --num-train-steps 5000 --save-interval 1000 --batch-size 8
```

### Prepare stage annotations

Save one non-overlapping contact interval per stage in prompt order to `rl/annotations/<task-id>.json`.

<details>
<summary>Annotation format and examples</summary>

Episode and frame indices start at zero. Both endpoints are inclusive.

```json
{
  "tags": ["pick", "place"],
  "clips": {"0": [
    {"tag": "pick", "begin_id": 12, "end_id": 40},
    {"tag": "place", "begin_id": 65, "end_id": 90}
  ]}
}
```

The labels for [grasping](rl/annotations/adaptive_grasping.json), [page turning](rl/annotations/page_turning.json) and [rinsing](rl/annotations/ingredient_rinsing.json) require the original episode order. Rinsing labels cover the first 100 of 150 episodes.

</details>

### Train the stage predictor

Use `checkpoints/rl_token/<experiment>/<step>/`.

```bash
read -er -p "RL-token checkpoint directory > " TOKEN_DIR &&
bash rl/train_stage_predictor.sh --task "$TASK_NAME" \
  --checkpoint-dir "$TOKEN_DIR" \
  --num-train-steps 5000 --save-interval 1000 --batch-size 128
```

### Learn on the robot

After warmup, each stage’s actor refines π0.5 arm motions during contact.

**GPU host** · Reuse `TOKEN_DIR`. Check [action limits](rl/tasks.py) before launch. Add `--resume` to continue.

```bash
bash rl/serve.sh --task "$TASK_NAME" --token-dir "${TOKEN_DIR:?Set TOKEN_DIR to the trained RL-token step}" \
  --stage-dir "checkpoints/stage_predictor/${TASK_NAME}" \
  --run-dir "checkpoints/rl/${TASK_NAME}" --online
```

**Robot host** · [Start the cameras and Piper](#start-the-cameras-and-piper). **The hand resets and the arm homes immediately.**

```bash
python3 rl/client.py --task "$TASK_NAME" --online --execute
```

| Control | Action |
| --- | --- |
| Enter | Start after homing. Press again to stop arm commands. |
| `i` / `k` | Move forward / backward during contact |
| `j` / `l` | Move left / right during contact |
| `u` / `o` | Move up / down during contact |
| `s` / `d` / `x`, then Enter | Mark success / failure / discard for each stage |

Tap or hold a direction key without pressing Enter. Prompts advance automatically. Wait for `Saved stage` and restart the client for each trial. Ctrl+C discards unsent labels.

<details>
<summary>Optional offline pretraining</summary>

Use a previous run with labeled interactions, `run.json` and `buffer/`.

```bash
bash rl/pretrain.sh --task "$TASK_NAME" --buffer-dir "checkpoints/rl/${TASK_NAME}" \
  --run-dir "checkpoints/rl/${TASK_NAME}_pretrained" --num-train-steps 20000 --batch-size 512
```

```bash
bash rl/serve.sh --online --task "$TASK_NAME" --token-dir "${TOKEN_DIR:?Set TOKEN_DIR first}" \
  --stage-dir "checkpoints/stage_predictor/${TASK_NAME}" \
  --pretrained-dir "checkpoints/rl/${TASK_NAME}_pretrained" \
  --run-dir "checkpoints/rl/${TASK_NAME}_after_pretraining"
```

</details>

### Deploy the learned policy

**GPU host** · Stop the client, then press Ctrl+C on the online server to save. `RL disabled` means π0.5 controls all stages.

```bash
bash rl/serve.sh --task "$TASK_NAME" --token-dir "${TOKEN_DIR:?Set TOKEN_DIR to the trained RL-token step}" \
  --stage-dir "checkpoints/stage_predictor/${TASK_NAME}" \
  --run-dir "checkpoints/rl/${TASK_NAME}"
```

**Robot host** · Clear the path before launch. **The arm homes immediately.** Press Enter to start or stop.

```bash
python3 rl/client.py --task "$TASK_NAME" --execute
```

## 📚 Citation

```bibtex
@misc{wu2026unlockingreliabledexterousmanipulation,
  title={Unlocking reliable dexterous manipulation from real-world online learning through a soft hand},
  author={Longyan Wu and Jieji Ren and Jun Jiang and Chenghang Jiang and Xinyu Yang and Junxi Zhou and Ziye Wang and Bangjun Wang and Ran Huang and Ningbin Zhang and Zhenjie Yang and Hongyang Li and Guoying Gu},
  year={2026},
  eprint={2612.47051},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.47051},
}
```

## 📄 License

SoftSkill's original code is licensed under the [Apache License 2.0](LICENSE). Third-party components retain their own terms. See [Third-party notices](THIRD_PARTY.md).

The [bundled demonstration](examples/page_turning/recording_001.csv) is adapted from the [SoftSkill Dataset](https://huggingface.co/datasets/OpenDriveLab-org/SoftSkill_dataset) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The experiment videos come from the [SoftSkill project website](https://opendrivelab.com/SoftSkill#policy-rollouts).
