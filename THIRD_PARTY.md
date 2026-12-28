# Component provenance

The [Apache License 2.0](LICENSE) applies to SoftSkill's original code. Third-party components retain their own terms. Permission to redistribute a bundled binary does not by itself grant a license to its source code.

This tree extracts the recording workflow from the SoftSkill experiment workspace. The baseline is `soft_hand_with_piper` revision `f1ded45`. The grasping and rinsing sequences originate from revisions `798d065` and `070b663` respectively. Page turning uses the lab's openbook configuration with the reset command from the [SoftSkill Dataset](https://huggingface.co/datasets/OpenDriveLab-org/SoftSkill_dataset).

| Component | Source and status |
| --- | --- |
| [OpenPI and OpenPI client](third_party/openpi/) | JAX training and inference subset extracted from the SoftSkill `softdexumi_pi` fork at `a01b84bd8c829e11118847124966f36c6f86fdac`. See the [Apache 2.0 license](third_party/openpi/LICENSE) and [Gemma terms](third_party/openpi/LICENSE_GEMMA.txt). |
| [SoftSkill VR](hardware/vr/) | The SoftSkill team confirmed permission to redistribute this specific Android build (`com.TAMEn.tAmeR`, `arm64-v8a`) as a binary. It sends controller poses and button events in VR and Manus modes. Its SHA-256 digest is `f99495aab0b26fa537e8a9c1ee83e150b93288d923802a9e9b744c672ceb2f1e`. |
| [VR data relay](hardware/ros/vr_data_pub/) | Extracted ROS 2 receiver and distributor. The original [Apache 2.0 license](hardware/ros/vr_data_pub/LICENSE) is retained. |
| [Piper ROS control](hardware/ros/piper_ros_control/) | Adapted launch, feedback, driver and IK sources. The [package manifest](hardware/ros/piper_ros_control/package.xml) declares Apache 2.0. |
| [Piper ROS dependencies](third_party/piper_ros/) | Includes the CAN script, messages, robot description and meshes. The [RViz2 configuration](third_party/piper_ros/piper_description/rviz/piper_ctrl.rviz) adapts the Piper control view for live joint feedback. The [upstream MIT license](third_party/piper_ros/LICENSE) credits RosenYin. The message package declares Apache 2.0. See the model provenance below. |
| [ManusBridge](hardware/manus/) | Existing Linux executable, included with the project owner's redistribution confirmation. The separately supplied Manus SDK is excluded. |

The [inference workflow](inference/) adapts the dual-camera gesture policy configuration and temporal smoothing client from the fork's `examples/softhand`. The bundled inference subset omits the PyTorch model backend. It reads a local tokenizer, restricts numeric array decoding, limits WebSocket payloads and keeps traceback details on the server.

The [converter](dataset/convert.py) and [trainer](training/) adapt the same fork’s `train_dexhand_gesture_dualcam.bash`, dual-camera conversion, statistics, configuration and `scripts/train.py` workflow. They share the JAX policy with inference. The training environment installs Hugging Face LeRobot at revision `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5` and uses PyTorch for data loading.

The [RL annotation converter](rl/prepare_stages.py) adapts `phase_targets_stages` in `src/openpi/models/rlt_handover.py` from the SoftSkill `zyopenpi_rlt` fork at `16cd7869e029fa7c8c8e28c9d372a743dd9075b1` under [Apache 2.0](third_party/openpi/LICENSE). The project-provided [stage annotations](rl/annotations/) preserve the original `annotations_washrice_multistage.json` and `annotations_openbook_3phase_visual1124.json` under their public task names.

The [RL-token model](rl/models/rl_token.py) and [training entry point](rl/train_rl_token.py) adapt the same Apache 2.0 fork’s soft-hand configuration, RL-token reconstruction objective and optimizer presets. The bundled Gemma module supports continuous feature inputs without allocating a vocabulary embedding for the RL encoder or decoder.

The [stage predictor](rl/models/stage_predictor.py), [causal windows](rl/stage_data.py) and [training loop](rl/stage_training.py) adapt the same Apache 2.0 fork’s `rlt_handover.py`, `data_loader_handover.py` and `train_rlt_handover.py`. Feature extraction follows the instruction recorded at each frame.

The [stage policies](rl/models/actor_critic.py), [replay](rl/replay.py), [learner](rl/learner.py), [session](rl/session.py) and [robot controller](rl/robot.py) adapt that fork’s RLT actor-critic, online policy, replay buffer, learner and soft-hand client. [Joint motion limits](rl/joint_motion.py) come from its `rlt_joint_motion.py`. The RL-token model and bundled Gemma normalization support the per-action time conditioning used by `rlt_rtc.py`. The bundled [NNX actor and critics](third_party/openpi/openpi/models/rlt_actor_critic.py), [replay buffer](third_party/openpi/openpi/training/replay_buffer_rlt.py) and contact helpers come from the same fork. The [training code](third_party/openpi/openpi/training/) extracts the original RLT update, optimizer schedule and offline data loader. The online learner uses local imports, per-stage warmup for partial pretraining, error propagation and local checkpoint management. It retains the original Orbax parameter and train-state layout. SoftSkill adds task selection, run metadata and automatic prompt progression.

## Piper robot model

The ten bundled STL meshes match [AgileX Piper ROS at commit 017ffef](https://github.com/agilexrobotics/piper_ros/tree/017ffefa64511bc6325bd77ddc4e16065c152051/src/piper_description/meshes) byte for byte. The URDF differs only in whitespace. SoftSkill makes the Gazebo plugin optional in the Xacro file so that the physical arm can run without the simulator.

The [upstream repository](https://github.com/agilexrobotics/piper_ros/blob/017ffefa64511bc6325bd77ddc4e16065c152051/LICENSE) provides an MIT license. The [model package manifest](https://github.com/agilexrobotics/piper_ros/blob/017ffefa64511bc6325bd77ddc4e16065c152051/src/piper_description/package.xml) leaves its license field unspecified. The upstream copyright and permission notice are preserved in [third_party/piper_ros/LICENSE](third_party/piper_ros/LICENSE).
