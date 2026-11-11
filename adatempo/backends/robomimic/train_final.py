"""Run the compatible DP workspace and save its final state synchronously."""
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    root = Path(os.environ["DIFFUSION_POLICY_ROOT"])
    sys.path.insert(0, str(root))
    from diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace import (
        TrainDiffusionUnetHybridWorkspace,
    )

    original_run = TrainDiffusionUnetHybridWorkspace.run

    def run(self):
        if self.cfg.training.resume or self.global_step != 0 or self.epoch != 0:
            raise RuntimeError("AdaTempo DP training must start from scratch")
        output = Path(self.output_dir)
        (output / "scratch_start.json").write_text(json.dumps({
            "scratch": True, "epoch": 0, "global_step": 0,
            "seed": int(self.cfg.training.seed),
            "observation_order": list(self.cfg.task.shape_meta.obs),
        }, indent=2) + "\n")
        original_run(self)
        thread = getattr(self, "_saving_thread", None)
        if thread is not None:
            thread.join()
        final = output / "checkpoints" / "final_budget.ckpt"
        temp = final.with_suffix(".pending.ckpt")
        self.save_checkpoint(path=temp, use_thread=False)
        os.replace(temp, final)
        (output / "final_training.json").write_text(json.dumps({
            "scratch": True, "epochs": int(self.epoch),
            "global_step": int(self.global_step), "checkpoint": str(final),
        }, indent=2) + "\n")

    TrainDiffusionUnetHybridWorkspace.run = run
    runpy.run_path(str(root / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
