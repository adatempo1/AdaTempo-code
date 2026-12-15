# AdaTempo — paper-protocol reproduction

**Not a verified release of the Table II/III runs.** This is the strict benchmark workflow in the merged package. For custom datasets, use the [general CLI](README.md). [Paper, Sections III–IV and Tables I–III](https://arxiv.org/html/2610.02706). Read [PROVENANCE.md](PROVENANCE.md) before interpreting or distributing results. No data, trained weights, real robot drivers or baseline training are bundled.

## Quick start

Run from this folder on Linux, with a fresh output directory on a large disk and one visible CUDA GPU. Never point the output at your demonstrations. Use trusted inputs only: model checkpoints, pickle files and Hydra configurations can execute code. The simulation controls are **not** robot settings.

For ACT, use Python 3.9, matching PyTorch 2.7.1 and torchvision 0.22.1 CUDA 11.8 builds, then:

```bash
python -m pip install -r dependencies/act.txt
python -B -m unittest discover
python -B -m unittest discover -s tests
```

The tests only need NumPy, SciPy and h5py. ACT uses ImageNet ResNet-18 weights; pre-cache them if offline. Provide EGL for ALOHA. If the system temporary volume is full, set TMPDIR to a writable directory with free space before invoking Python. Keep each paper run at its original absolute path (manifests and Hydra paths are absolute). The paper-only dataset receipts include hashes; ALOHA and real source hashes record the files supplied to generation, not a match to unpublished experiment fingerprints.

### Simulation ACT — Transfer Cube example

```bash
python reproduce.py generate --source /data/sim_transfer_cube_human --output runs/transfer --cmin 1.85 --cmax 3.80
python reproduce.py train --run runs/transfer
python reproduce.py evaluate --run runs/transfer
python score.py sim runs/transfer
```

Both ALOHA tasks require exactly 50 raw files named episode_0.hdf5 through episode_49.hdf5. Each has action, observations/qpos, observations/qvel (T × 14) and observations/images/top (T × H × W × 3, RGB uint8). Provide the correct task directory; the bound pair selects the profile, it cannot identify arbitrary input contents. Valid frames only for normalization. The generated data contain current observations and next-time action targets. Use a separate directory per task.

### Real-world ACT — Picking Cube example

```bash
python reproduce.py generate --source /data/pick --output runs/pick --cmin 1.9 --cmax 3.8
python reproduce.py train --run runs/pick
python score.py real picking_cube /data/pick_trials.csv
```

Same ACT episode numbering starting at zero. Supply action, observations/qpos (T × 14), optional valid_length, and raw RGB arrays observations/images/{cam_high,cam_left_wrist,cam_right_wrist}. Use the actual recorded demonstration count (approximately 50; Conveyor Fast: 60). All six tasks share the same real-world backend. The generator stores compact NPZ sidecars in labels/, not duplicate RGB videos. Do not move or edit original episodes after generation. The trainer interpolates follower joints at current/next virtual time and reads the nearest current RGB frame. It imports the included real/act/train_server.py, not the ALOHA simulator's ACT.

No autonomous hardware execution. Collect 30 independent trials on the original calibrated platform, approximately 15 Hz. Copy trials.csv, fill success (0/1), first commanded motion timestamp and first task success timestamp in seconds on the same clock. Leave first_success_s blank on failure. Scores are counts out of 30 and mean elapsed seconds on successes only. Do not substitute a video length.

### robomimic image DP — separate environment

Start with the matching upstream Linux Diffusion Policy environment (Python 3.9). Compare installed versions with dependencies/dp-constraints.txt; it is a partial version record, not a lockfile. Use a **fresh** dependency checkout. The commands below patch that checkout only. Use a fresh DP checkout (do not stack the generic offline patch and the evaluation patch). Set ROBOSUITE_ROOT to the legacy robosuite 1.2 compatibility tree (archive identifier 277ab958, containing robosuite/), not a current robosuite install. OSMesa and compatible MuJoCo dependencies are required.

```bash
git clone https://github.com/real-stanford/diffusion_policy.git ../dp-paper
export DIFFUSION_POLICY_ROOT="$(cd ../dp-paper && pwd)"
git -C "$DIFFUSION_POLICY_ROOT" checkout --detach 548a52bbb105518058e27bf34dcf90bf6f73681a
git -C "$DIFFUSION_POLICY_ROOT" apply --check "$PWD/dependencies/dp.patch"
git -C "$DIFFUSION_POLICY_ROOT" apply "$PWD/dependencies/dp.patch"
export ROBOSUITE_ROOT=/data/robosuite_277ab958_complete
python reproduce.py generate --source /data/source_square_absolute.hdf5 --output runs/square --cmin 1.6 --cmax 2.4
python reproduce.py train --run runs/square
python reproduce.py evaluate --run runs/square --runtime /data/square_official_test1.000.ckpt
python score.py sim runs/square
```

Use exactly the archived absolute-action file for each task (200 demos; SHA-256 list in profiles.py). The image schema includes agentview_image and robot0_eye_in_hand_image, EEF position, xyzw quaternion, gripper joint positions, states, rewards, dones and next_obs. The source hash check intentionally rejects other files, including equivalent repacks, to avoid silently treating deltas as absolute targets. DP generation also prepares the dataset, cache, validation and training plan, so use the full DP environment. The official checkpoint provides **only** the matching environment runner at evaluation. Never use the trained candidate as the runtime reference. For Lift use lift_official_test1.000.ckpt, for Can can_official_epoch0350_score1.000.ckpt. Exact hashes of those external runtime checkpoints are not confirmed.

### Profiles and verification

All generation commands accept a Table I bound pair, without --task. For the shared Lift/Can pair the environment name in data.attrs["env_args"] disambiguates; alternatively pass --preset can or --preset lift instead of bounds. Use --dry-run to preview commands. Train and evaluate read run.json, with simulation seeds 0, 1, 2 sequentially by default, and real-world seed 0 by default. Pass --seed 0 (or 1, 2) to train/evaluate one seed. A partial simulation run cannot be scored as a full experiment. Existing outputs are not overwritten or auto-resumed.

| Profile | Bounds | Published reference only (SR / SOD or successes / seconds) |
|---|---|---|
| transfer_cube | 1.85–3.80 | 83.67% / 2.77 |
| insertion | 1.90–4.00 | 25.00% / 2.65 |
| lift | 3.40–6.50 | 100.00% / 3.28 |
| can | 3.40–6.50 | 82.67% / 3.57 |
| square | 1.60–2.40 | 86.33% / 1.90 |
| picking_cube | 1.90–3.80 | 28/30 / 6.1 |
| sorting | 1.80–4.20 | 14/30 / 18.2 |
| pouring | 1.60–3.80 | 26/30 / 18.3 |
| folding | 2.20–3.90 | 23/30 / 14.2 |
| stacking_cups | 2.40–4.80 | 20/30 / 7.8 |
| conveyor_fast | 2.00–4.00 | 29/30 / 3.2 |

The score command prints measured values, reference values and numerical_match. Exit 2 means the comparison did not match at table precision; invalid inputs fail separately. A numerical match is not proof of original checkpoint provenance. Run `python score.py archive` without ML dependencies to reproduce the documented historical Square mismatch.
