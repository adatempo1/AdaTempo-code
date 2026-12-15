"""Unchanged scratch workspace, with a synchronous final-budget checkpoint."""
import json
import os
from pathlib import Path
import runpy
import sys

SRC = str(Path(os.environ["DIFFUSION_POLICY_ROOT"]).resolve())
sys.path.insert(0, SRC)
from diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace import TrainDiffusionUnetHybridWorkspace as W

original = W.run

def run(self):
    assert not self.cfg.training.resume, 'Interrupted training needs explicit audited recovery'
    assert self.global_step == 0 and self.epoch == 0
    initial = dict(scratch=True, global_step=0, epoch=0, seed=self.cfg.training.seed,
                   observation_order=list(self.cfg.task.shape_meta.obs))
    out = Path(self.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out/'scratch_start.json').write_text(json.dumps(initial, indent=2))
    original(self)
    if self._saving_thread is not None:
        self._saving_thread.join()
    final = out/'checkpoints'/'final_budget.ckpt'
    temp = out/'checkpoints'/'final_budget.pending.ckpt'
    self.save_checkpoint(path=temp, use_thread=False)
    os.replace(temp, final)
    (out/'final_training.json').write_text(json.dumps(dict(
        scratch=True, epochs=int(self.epoch), global_step=int(self.global_step),
        checkpoint=str(final), selection='Final predeclared update budget, not validation-loss selection'), indent=2))

W.run = run
runpy.run_path(SRC+'/train.py', run_name='__main__')
