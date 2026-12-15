# AdaTempo training pipelines

Convert demonstrations with AdaTempo, then train a policy on the accelerated data. No task name or task registration is required. The command group selects the data format and training backend:

| Command group | Input | Policy |
| --- | --- | --- |
| `real-world` | Real robot episodes | ACT |
| `simulation` | ALOHA simulation episodes | ACT |
| `robomimic` | Robomimic image demonstrations (e.g., Can, Lift, Square) | Diffusion Policy |

Use the commands below with your own compatible data and any finite bounds satisfying `1 <= cmin <= cmax`. No paper dataset fingerprint is required. For the fixed benchmark workflow (including ACT and DP simulation rollouts and SOD), see [Paper-protocol reproduction](REPRODUCE.md).

The merged distribution includes compatible ACT backends and ALOHA simulation assets. The external Diffusion Policy environment, demonstrations and weights are not bundled. Baseline training, DemoSpeedup, and physical robot deployment are out of scope. This local review package is not a verified release of the paper checkpoints or results; see [provenance and redistribution checks](PROVENANCE.md).

## Setup

From the repository root, install the data conversion dependencies with Python 3.10 or later:

```bash
python -m pip install -r requirements-core.txt
```

For ACT training, install matching PyTorch and torchvision builds and the ACT dependencies listed in [dependencies/act.txt](dependencies/act.txt), in a separate compatible environment. The bundled defaults are `real/act` and `sim`. Use `--act-root`, `ADATEMPO_REAL_ACT_ROOT` or `ADATEMPO_SIM_ACT_ROOT` to override them. An external checkout must provide the same training interfaces; a generic ACT checkout may not match.

## Real-world example: Picking Cube

**Step 1: Generate accelerated training data.**

```bash
python -m adatempo real-world generate \
  --source /path/to/picking_episodes --output runs/picking \
  --cmin 1.90 --cmax 3.80
```

**Step 2: Train ACT on the generated run.**

```bash
python -m adatempo real-world train --run runs/picking
```

The source directory must contain consecutively numbered `episode_*.hdf5` files starting at 0, with at least two episodes. Generation uses `/observations/qpos` with shape `(T, 14)`. Training also needs synchronized camera, joint, and action fields compatible with the ACT backend. Use `--episodes N` to select the first N episodes; otherwise all episodes are used.

Generation writes `labels/` and `run.json`. Training reads the original HDF5 files together with the generated labels, resampling frames and joint targets on demand without duplicating the camera data. If the source dataset has moved, pass its new location with `--source` to the training command.

## ALOHA simulation example: Transfer Cube

**Step 1: Generate accelerated training data.**

```bash
python -m adatempo simulation generate \
  --source /path/to/sim_transfer_episodes --output runs/transfer \
  --cmin 1.85 --cmax 3.80
```

**Step 2: Train ACT on the generated run.**

```bash
python -m adatempo simulation train --run runs/transfer
```

The source episodes must contain `action`, `observations/qpos`, `observations/qvel`, and `observations/images/top`. Generation writes resampled HDF5 episodes under `dataset/`. Training finds them automatically through `run.json`.

## Robomimic simulation: Diffusion Policy

**Step 1: Generate accelerated training data.** Use the same command for Can, Lift, and Square, changing only the source, output, and acceleration bounds as needed.

```bash
python -m adatempo robomimic generate \
  --source /path/to/can/image_abs.hdf5 --output runs/can \
  --cmin 3.40 --cmax 6.50
```

The input is a single Robomimic HDF5 with at least two consecutively numbered `data/demo_*` groups. Each demo needs `actions`, `states`, `rewards`, `dones`, `obs`, and `next_obs`. The image DP configuration uses 84×84 RGB `agentview_image` and `robot0_eye_in_hand_image`, plus `robot0_eef_pos`, `robot0_eef_quat` (xyzw), and `robot0_gripper_qpos` in `obs`. Actions must be 7-D absolute Cartesian targets (position, axis-angle rotation, gripper). If the file has no `actions_abs` field, pass `--confirm-absolute-actions` only after verifying that `actions` is already absolute. The command does not convert delta actions. Outputs are `dataset.hdf5`, `labels/`, `manifest.json`, and `run.json`; the source is unchanged.

The default interpolates commanded absolute actions. For the historical reached-pose supervision, add `--reached-pose-labels` and supply the data's calibrated `--base-pos X Y Z`, `--base-quat-wxyz W X Y Z`, and `--eef-to-controller-rotvec RX RY RZ`. Do not reuse a calibration from a different robot or data collection. For the archived Can setup, the additional flags were:

```text
--reached-pose-labels --base-pos -0.5 -0.1 0.912 --base-quat-wxyz 1 0 0 0 --eef-to-controller-rotvec -0.15475754 -0.08371098 1.48884248
```

**One-time DP setup.** Use a Linux CUDA environment compatible with the [pinned Diffusion Policy checkout](https://github.com/real-stanford/diffusion_policy/tree/548a52bbb105518058e27bf34dcf90bf6f73681a) and its `conda_environment.yaml`. In a separate, clean checkout at that commit, apply the included historical workspace patch to enable offline training without starting simulator workers. If your compatible workspace already supports `DP_DISABLE_ENV_RUNNER`, skip the patch.

```bash
# Run these commands from the AdaTempo code repository root.
export DIFFUSION_POLICY_ROOT=/path/to/diffusion_policy
git -C "$DIFFUSION_POLICY_ROOT" apply --check "$PWD/third_party/diffusion_policy_offline_workspace.patch"
git -C "$DIFFUSION_POLICY_ROOT" apply "$PWD/third_party/diffusion_policy_offline_workspace.patch"
```

**Step 2: Start image-based DP training from scratch.**

```bash
python -m adatempo robomimic train --run runs/can --seed 0
```

Use `--dp-root` to override `DIFFUSION_POLICY_ROOT`, `--device cuda:0` to select a GPU, and `--output` for a separate directory per seed. The default batch size is 64. By default, the launcher targets 121,301 optimizer updates and rounds up to whole epochs based on the actual dataset loader. Override with `--target-updates` or specify `--epochs` instead. Training writes its launch configuration and budget under `runs/can/dp/`, and writes `checkpoints/final_budget.ckpt` at completion. The dataset loader may also write a replay cache beside `dataset.hdf5`. Source masks are preserved in the generated HDF5; the historical DP loader instead makes its own seeded validation split.

The DP launcher uses the historical image U-Net recipe. It does not run simulator rollouts during training. The DP generator retains its historical hard-min lookahead and slew settings in both consensus modes; `paper` refers to the consensus/MAD formula, not every detail of the paper's DP pipeline.

## Options and verification

- To switch tasks, change the source, output, and acceleration bounds in the first command. Point the second command to the same output directory. No code changes are needed.
- `--cmin` and `--cmax` are required and must satisfy `1 <= cmin <= cmax`. See the [paper parameter reference](configs/paper_tasks.json) for example bounds. These examples do not establish the exact settings of any historical training run.
- ACT checkpoints are written to `act/` inside the run directory by default. Use `--epochs`, `--chunk-size`, `--batch-size`, and `--seed` to configure ACT training. Neither command overwrites a nonempty output directory.
- Add `--dry-run` to the training command to check paths and print the command without launching training.
- Run `python -m unittest discover -s tests -v` to check all three backends and consensus modes with synthetic HDF5 inputs. If Hydra is installed, the suite also tests the DP training handoff with a stand-in workspace. These tests do not run GPU training or reproduce the paper results.

## Choose an algorithm protocol

- `--protocol compatible` (default for `python -m adatempo`) preserves the prior boundary handling, alignment and speed schedule of GitHub commit `1fecfe6`. Existing runs and CLI options still work.
- `--protocol paper` is optional even with custom data and bounds. It uses the paper's phase alignment, boundary clamp, soft-min schedule and DP interpolation convention. It is independent of `--consensus-mode`. It does not set task calibration or imply that the output reproduces the published numbers.
- The separate `reproduce.py` launcher pins both `--protocol paper` and `--consensus-mode paper`, selects the task's published bounds and applies the available dataset, train and evaluation checks.

## Compare paper and legacy consensus

All three generators default to `--consensus-mode paper`: at each aligned phase bin, compute the median across demonstrations and measure the median absolute deviation (MAD) from that same median, as in Eq. (5). There is no extra smoothing of the median across bins in this mode. `--consensus-mode legacy` preserves the previous behavior: smooth the median across bins before using it as the consensus and as the center for the deviation calculation. Both modes retain the existing preprocessing and downstream speed controls.

For an A/B comparison, use the same source and speed bounds and generate into two separate directories. For example:

```bash
python -m adatempo simulation generate --source /path/to/episodes --output runs/paper --cmin 1.9 --cmax 3.8 --protocol paper --consensus-mode paper
python -m adatempo simulation generate --source /path/to/episodes --output runs/legacy --cmin 1.9 --cmax 3.8 --protocol paper --consensus-mode legacy
```

For real robot or Robomimic data, use `real-world` or `robomimic` with the corresponding source format. The chosen mode is recorded in `run.json` and in the backend manifest. To train the two runs, pass each directory separately to the corresponding `train --run` command with the same training settings. For DP, use the same `--target-updates` rather than the same number of epochs if the retimed datasets yield different numbers of training windows.
