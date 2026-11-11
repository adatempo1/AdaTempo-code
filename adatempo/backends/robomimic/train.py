"""Build a portable scratch DP config from a generated AdaTempo dataset."""
import argparse
import json
import math
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dp-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--epochs", type=int)
    budget.add_argument("--target-updates", type=int)
    args = parser.parse_args()

    try:
        import hydra
        from omegaconf import OmegaConf
    except ImportError as exc:
        parser.error(f"activate the compatible Diffusion Policy environment first: {exc}")

    sys.path.insert(0, str(args.dp_root))
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    here = Path(__file__).resolve().parent
    cfg = OmegaConf.load(here.parents[2] / "configs" / "robomimic_dp.yaml")
    cfg.task.dataset.dataset_path = str(args.dataset)
    cfg.task.env_runner.dataset_path = str(args.dataset)
    cfg.training.seed = args.seed
    cfg.training.device = args.device
    cfg.dataloader.batch_size = cfg.val_dataloader.batch_size = args.batch_size
    cfg.hydra = {"run": {"dir": str(args.output)}, "job": {"chdir": False}}

    # Match the historical budget calculation: gradient accumulation is one
    # and the last (possibly short) batch also performs an optimizer update.
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    train_samples = len(dataset)
    batches = math.ceil(train_samples / args.batch_size)
    if not batches:
        parser.error("the Diffusion Policy loader produced no training windows")
    epochs = args.epochs if args.epochs is not None else math.ceil(args.target_updates / batches)
    cfg.training.num_epochs = epochs
    del dataset

    args.output.mkdir(parents=True, exist_ok=True)
    config = args.output / "train.yaml"
    OmegaConf.save(cfg, config)
    plan = {
        "scratch": True, "dataset": str(args.dataset), "seed": args.seed,
        "training_windows": train_samples, "batches_per_epoch": batches,
        "epochs": epochs, "target_updates": args.target_updates,
        "planned_optimizer_updates": batches * epochs,
    }
    (args.output / "training_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Starting offline Diffusion Policy training: {epochs} epochs, "
          f"{batches * epochs} planned optimizer updates", flush=True)

    # Replace the preparation process so it releases the replay buffer before
    # the actual trainer opens the same dataset/cache.
    env = os.environ.copy()
    env["DIFFUSION_POLICY_ROOT"] = str(args.dp_root)
    env["DP_DISABLE_ENV_RUNNER"] = "1"
    env["DP_EARLY_STOP"] = "0"
    env.pop("DP_PRESERVE_CHECKPOINT_NORMALIZER", None)
    env.pop("DP_RESUME_EMA_STEP", None)
    os.execve(sys.executable, [sys.executable, "-u", str(here / "train_final.py"),
                               f"--config-path={config.parent}", "--config-name=train"], env)


if __name__ == "__main__":
    main()
