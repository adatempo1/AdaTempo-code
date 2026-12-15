"""AdaTempo data generation and ACT or Diffusion Policy training."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE.parent / "configs" / "paper_tasks.json").read_text())
SCRIPTS = {
    "real-world": ("real_world/generate.py", "real_world/train.py"),
    "simulation": ("simulation/aloha_generate.py", "simulation/aloha_train.py"),
    "robomimic": ("robomimic/generate.py", "robomimic/train.py"),
}


def launch(script, args):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(HERE.parent), env.get("PYTHONPATH"))))
    return subprocess.call([sys.executable, str(HERE / "backends" / script), *map(str, args)], env=env)


def empty_directory(path, parser, flag):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        parser.error(f"{flag} must be a new or empty directory: {path}")


def generate(args, parser):
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    empty_directory(output, parser, "--output")
    if source == output or source in output.parents:
        parser.error("--output must be outside the source dataset")
    if not (math.isfinite(args.cmin) and math.isfinite(args.cmax) and 1 <= args.cmin <= args.cmax):
        parser.error("require finite bounds with 1 <= cmin <= cmax")
    if args.group == "robomimic":
        return generate_robomimic(args, parser, source, output)
    if not source.is_dir():
        parser.error(f"--source must be an episode directory: {source}")
    count = args.episodes
    if count is None:
        count = len(list(source.glob("episode_*.hdf5")))
    if count < 2:
        parser.error("at least two demonstrations are required")
    for i in range(count):
        if not (source / f"episode_{i}.hdf5").is_file():
            parser.error(f"missing episode_{i}.hdf5 in {source}")
    flags = [
        "--source-dir", source, "--labels-dir", output / "labels", "--episodes", count,
        "--c-base", args.cmin, "--c-free", args.cmax,
        "--consensus-mode", args.consensus_mode, "--protocol", args.protocol,
        "--phase-bins", CONFIG["phase_bins"], "--reference-points", CONFIG["reference_points"],
    ]
    if args.group == "real-world":
        flags += ["--active-arm", args.active_arm]
        if args.normalize_global_gate:
            flags += ["--normalize-global-gate"]
    else:
        flags += ["--output-dir", output / "dataset"]
    result = launch(SCRIPTS[args.group][0], flags)
    if result:
        return result
    metadata = {
        "format": 1, "method": "AdaTempo", "group": args.group,
        "source": str(source), "episodes": count, "cmin": args.cmin, "cmax": args.cmax,
        "consensus_mode": args.consensus_mode, "protocol": args.protocol,
        "labels": "labels", "accelerated_hdf5": "dataset" if args.group == "simulation" else None,
    }
    write_run(output, metadata)
    print(f"Ready for ACT training: {output / 'run.json'}", flush=True)
    return 0


def write_run(output, metadata):
    pending = output / "run.json.pending"
    pending.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    pending.replace(output / "run.json")


def generate_robomimic(args, parser, source, output):
    if not source.is_file():
        parser.error(f"--source must be a Robomimic HDF5 file: {source}")
    flags = [
        "--source", source, "--output", output / "dataset.hdf5",
        "--labels-dir", output / "labels", "--manifest", output / "manifest.json",
        "--c-base", args.cmin, "--c-free", args.cmax, "--consensus-mode", args.consensus_mode, "--protocol", args.protocol,
    ]
    calibration = {
        "--base-pos": args.base_pos, "--base-quat-wxyz": args.base_quat_wxyz,
        "--eef-to-controller-rotvec": args.eef_to_controller_rotvec,
    }
    if args.confirm_absolute_actions:
        flags += ["--confirm-absolute-actions"]
    if args.reached_pose_labels:
        flags += ["--reached-pose-labels"]
        for option, values in calibration.items():
            if values is None or not all(map(math.isfinite, values)):
                parser.error(f"--reached-pose-labels requires finite calibration via {option}")
            flags += [option, *values]
        if not math.isclose(math.hypot(*args.base_quat_wxyz), 1, abs_tol=1e-5):
            parser.error("--base-quat-wxyz must be a unit quaternion")
    elif any(value is not None for value in calibration.values()):
        parser.error("calibration flags require --reached-pose-labels")
    result = launch(SCRIPTS["robomimic"][0], flags)
    if result:
        return result
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    write_run(output, {
        "format": 1, "method": "AdaTempo", "group": args.group,
        "source": str(source), "episodes": manifest["num_episodes"],
        "cmin": args.cmin, "cmax": args.cmax, "consensus_mode": args.consensus_mode, "protocol": args.protocol,
        "action_label_schema": manifest["action_label_schema"],
        "labels": "labels", "accelerated_hdf5": "dataset.hdf5",
    })
    print(f"Ready for Diffusion Policy training: {output / 'run.json'}", flush=True)
    return 0


def train(args, parser):
    run = args.run.expanduser().resolve()
    try:
        meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        parser.error(f"no completed AdaTempo generation found in {run}; run generate first")
    if (not isinstance(meta, dict) or meta.get("format") != 1 or meta.get("method") != "AdaTempo"
            or meta.get("group") != args.group
            or type(meta.get("episodes")) is not int or meta["episodes"] < 2):
        parser.error(f"{run}/run.json does not describe a compatible AdaTempo run")
    if args.group == "robomimic":
        return train_robomimic(args, parser, run)
    real = args.group == "real-world"
    root_env = "ADATEMPO_REAL_ACT_ROOT" if real else "ADATEMPO_SIM_ACT_ROOT"
    bundled = HERE.parent / ("real/act" if real else "sim")
    root_setting = args.act_root or os.environ.get(root_env) or bundled
    root = Path(root_setting).expanduser().resolve()
    required = ("train_server.py",) if real else ("constants.py", "act/imitate_episodes.py")
    if any(not (root / name).is_file() for name in required):
        parser.error(f"{root_env} / --act-root must point to a compatible ACT checkout with {', '.join(required)}")
    output = args.output.expanduser().resolve() if args.output else run / "act"
    empty_directory(output, parser, "--output")
    epochs = args.epochs if args.epochs is not None else (3000 if real else 16000)
    chunk = args.chunk_size if args.chunk_size is not None else (24 if real else 25)
    batch = args.batch_size if args.batch_size is not None else (4 if real else 8)
    if min(epochs, chunk, batch) < 1:
        parser.error("epochs, chunk size and batch size must be positive")
    if real:
        source = Path(args.source or meta["source"]).expanduser().resolve()
        if source in (run, output) or source in output.parents:
            parser.error("training output must be outside the source dataset")
        if not (run / "labels" / "LABELS_DONE").is_file():
            parser.error("missing completed labels; run generate again")
        if any(not (source / f"episode_{i}.hdf5").is_file() for i in range(meta["episodes"])):
            parser.error(f"source episodes missing in {source}; use --source if relocated")
        flags = [
            "--labels-dir", run / "labels", "--act-code-dir", root,
            "--dataset_dir", source, "--ckpt_dir", output,
            "--num_episodes", meta["episodes"], "--num_epochs", epochs,
            "--chunk_size", chunk, "--batch_size", batch, "--seed", args.seed,
        ]
    else:
        dataset = run / "dataset"
        if not (dataset / "manifest.json").is_file():
            parser.error("missing accelerated HDF5 dataset; run generate again")
        flags = [
            "--source-root", root, "--dataset-dir", dataset, "--ckpt-dir", output,
            "--num-episodes", meta["episodes"], "--epochs", epochs, "--chunk-size", chunk,
            "--batch-size", batch, "--seed", args.seed,
        ]
    if args.dry_run:
        print(shlex.join([sys.executable, str(HERE / "backends" / SCRIPTS[args.group][1]), *map(str, flags)]))
        return 0
    return launch(SCRIPTS[args.group][1], flags)


def train_robomimic(args, parser, run):
    dataset = run / "dataset.hdf5"
    if not dataset.is_file() or not (run / "manifest.json").is_file():
        parser.error(f"missing generated Robomimic dataset or manifest in {run}")
    root_setting = args.dp_root or os.environ.get("DIFFUSION_POLICY_ROOT")
    if not root_setting:
        parser.error("set DIFFUSION_POLICY_ROOT once, or pass --dp-root")
    root = Path(root_setting).expanduser().resolve()
    workspace = root / "diffusion_policy/workspace/train_diffusion_unet_hybrid_workspace.py"
    if not (root / "train.py").is_file() or not workspace.is_file():
        parser.error("--dp-root must point to a compatible Diffusion Policy checkout")
    if "DP_DISABLE_ENV_RUNNER" not in workspace.read_text(encoding="utf-8"):
        parser.error("DP workspace lacks offline training support; see the Robomimic setup in README.md")
    output = args.output.expanduser().resolve() if args.output else run / "dp"
    empty_directory(output, parser, "--output")
    budget = args.epochs if args.epochs is not None else args.target_updates
    if min(budget, args.batch_size) < 1:
        parser.error("training budget and batch size must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in the range [0, 2**32)")
    flags = ["--dataset", dataset, "--dp-root", root, "--output", output,
             "--seed", args.seed, "--device", args.device, "--batch-size", args.batch_size,
             "--epochs" if args.epochs is not None else "--target-updates", budget]
    script = SCRIPTS[args.group][1]
    if args.dry_run:
        print(shlex.join([sys.executable, str(HERE / "backends" / script), *map(str, flags)]))
        return 0
    return launch(script, flags)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m adatempo")
    groups = parser.add_subparsers(dest="group", required=True)
    for group in SCRIPTS:
        stages = groups.add_parser(group).add_subparsers(dest="stage", required=True)
        gen = stages.add_parser("generate", help="Generate AdaTempo training data")
        gen.add_argument("--source", type=Path, required=True)
        gen.add_argument("--output", type=Path, required=True)
        gen.add_argument("--cmin", "--c-min", type=float, required=True)
        gen.add_argument("--cmax", "--c-max", type=float, required=True)
        gen.add_argument("--protocol", choices=("compatible", "paper"), default="compatible",
                         help="Preserve prior retiming by default, or use the paper's schedule")
        gen.add_argument("--consensus-mode", choices=("paper", "legacy"), default="paper",
                         help="Use the paper's per-phase median (default) or the legacy smoothed median")
        if group == "robomimic":
            gen.add_argument("--confirm-absolute-actions", action="store_true")
            gen.add_argument("--reached-pose-labels", action="store_true")
            gen.add_argument("--base-pos", type=float, nargs=3)
            gen.add_argument("--base-quat-wxyz", type=float, nargs=4)
            gen.add_argument("--eef-to-controller-rotvec", type=float, nargs=3)
        else:
            gen.add_argument("--episodes", type=int)
        if group == "real-world":
            gen.add_argument("--active-arm", choices=("both", "left", "right"), default="both")
            gen.add_argument("--normalize-global-gate", action="store_true")
        tr = stages.add_parser("train", help="Train on the generated AdaTempo run")
        tr.add_argument("--run", type=Path, required=True)
        tr.add_argument("--output", type=Path)
        if group == "robomimic":
            tr.add_argument("--dp-root", type=Path)
            tr.add_argument("--device", default="cuda:0")
            budget = tr.add_mutually_exclusive_group()
            budget.add_argument("--epochs", type=int)
            budget.add_argument("--target-updates", type=int, default=121301)
            tr.add_argument("--batch-size", type=int, default=64)
        else:
            tr.add_argument("--act-root", type=Path)
            tr.add_argument("--epochs", type=int)
            tr.add_argument("--chunk-size", type=int)
            tr.add_argument("--batch-size", type=int)
        tr.add_argument("--seed", type=int, default=0)
        tr.add_argument("--dry-run", action="store_true", help="Check paths and print the training command")
        if group == "real-world":
            tr.add_argument("--source", type=Path, help="Use this path if the original dataset was moved")
    args = parser.parse_args(argv)
    return (generate if args.stage == "generate" else train)(args, parser)


if __name__ == "__main__":
    sys.exit(main())
