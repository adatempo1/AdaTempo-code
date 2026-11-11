"""Two commands for AdaTempo data generation and ACT training."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE.parent / "configs" / "paper_tasks.json").read_text())
SCRIPTS = {
    "real-world": ("real_world/generate.py", "real_world/train.py"),
    "simulation": ("simulation/aloha_generate.py", "simulation/aloha_train.py"),
}


def launch(script, args):
    return subprocess.call([sys.executable, str(HERE / "backends" / script), *map(str, args)])


def empty_directory(path, parser, flag):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        parser.error(f"{flag} must be a new or empty directory: {path}")


def generate(args, parser):
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    empty_directory(output, parser, "--output")
    if not source.is_dir():
        parser.error(f"--source must be an episode directory: {source}")
    if source == output or source in output.parents:
        parser.error("--output must be outside the source dataset")
    if not (math.isfinite(args.cmin) and math.isfinite(args.cmax) and 1 <= args.cmin <= args.cmax):
        parser.error("require finite bounds with 1 <= cmin <= cmax")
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
        "--consensus-mode", args.consensus_mode,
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
        "consensus_mode": args.consensus_mode,
        "labels": "labels", "accelerated_hdf5": "dataset" if args.group == "simulation" else None,
    }
    pending = output / "run.json.pending"
    pending.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    pending.replace(output / "run.json")
    print(f"Ready for ACT training: {output / 'run.json'}", flush=True)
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
    real = args.group == "real-world"
    root_env = "ADATEMPO_REAL_ACT_ROOT" if real else "ADATEMPO_SIM_ACT_ROOT"
    root_setting = args.act_root or os.environ.get(root_env)
    if not root_setting:
        parser.error(f"set {root_env} once, or pass --act-root")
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
        import shlex
        print(shlex.join([sys.executable, str(HERE / "backends" / SCRIPTS[args.group][1]), *map(str, flags)]))
        return 0
    return launch(SCRIPTS[args.group][1], flags)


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
        gen.add_argument("--consensus-mode", choices=("paper", "legacy"), default="paper",
                         help="Use the paper's per-phase median (default) or the legacy smoothed median")
        gen.add_argument("--episodes", type=int)
        if group == "real-world":
            gen.add_argument("--active-arm", choices=("both", "left", "right"), default="both")
            gen.add_argument("--normalize-global-gate", action="store_true")
        tr = stages.add_parser("train", help="Train ACT on the generated AdaTempo run")
        tr.add_argument("--run", type=Path, required=True)
        tr.add_argument("--act-root", type=Path)
        tr.add_argument("--output", type=Path)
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
