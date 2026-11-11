# AdaTempo + ACT

Convert demonstrations with AdaTempo, then train an Action Chunking Transformer (ACT) on the accelerated data. No task name or task registration is required. Use `real-world` for robot demonstrations and `simulation` for ALOHA simulation episodes. The two modes use different data formats and ACT training interfaces.

This repository does not include baseline experiments, DemoSpeedup, Diffusion Policy, or robot deployment.

## Setup

From the repository root, install the data conversion dependencies with Python 3.10 or later:

```bash
python -m pip install -r requirements-core.txt
```

For training, activate a compatible ACT/PyTorch environment and set the path for the mode you want to use:

```bash
# Real-world ACT: contains train_server.py and its policy and utils modules.
export ADATEMPO_REAL_ACT_ROOT=/path/to/real_act

# ALOHA simulation ACT: contains constants.py and act/imitate_episodes.py.
export ADATEMPO_SIM_ACT_ROOT=/path/to/aloha_act
```

Alternatively, pass `--act-root /path/to/checkout` to the training command. The ACT backends are not bundled. A real-world checkout must expose the training interfaces used by the adapter, including `discover_and_validate` and `make_loaders`. The simulation checkout must expose a `main` function that accepts a training arguments dictionary. A generic ACT checkout may not provide these interfaces.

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

## Options and verification

- To switch tasks, change the source, output, and acceleration bounds in the first command. Point the second command to the same output directory. No code changes are needed.
- `--cmin` and `--cmax` are required and must satisfy `1 <= cmin <= cmax`. See the [paper parameter reference](configs/paper_tasks.json) for example bounds. These examples do not establish the exact settings of any historical training run.
- Checkpoints are written to `act/` inside the run directory by default. Use `--epochs`, `--chunk-size`, `--batch-size`, and `--seed` to configure training. Neither command overwrites a nonempty output directory.
- Add `--dry-run` to the training command to check paths and print the command without launching training.
- Run `python -m unittest discover -s tests -v` to check both backends, consensus modes, and the training handoff with synthetic HDF5 inputs. These tests do not run GPU training or reproduce the paper results.

## Compare paper and legacy consensus

Both generators default to `--consensus-mode paper`: at each aligned phase bin, compute the median across demonstrations and measure the median absolute deviation (MAD) from that same median, as in Eq. (5). There is no extra smoothing of the median across bins in this mode. `--consensus-mode legacy` preserves the previous behavior: smooth the median across bins before using it as the consensus and as the center for the deviation calculation. Both modes retain the existing preprocessing and downstream speed controls.

For an A/B comparison, use the same source and speed bounds and generate into two separate directories. For example:

```bash
python -m adatempo simulation generate --source /path/to/episodes --output runs/paper --cmin 1.9 --cmax 3.8 --consensus-mode paper
python -m adatempo simulation generate --source /path/to/episodes --output runs/legacy --cmin 1.9 --cmax 3.8 --consensus-mode legacy
```

Use `real-world` in place of `simulation` for robot demonstrations. The chosen mode is recorded in `run.json` and in the backend manifest. To train the two runs, pass each directory separately to the corresponding `train --run` command with the same training settings.
