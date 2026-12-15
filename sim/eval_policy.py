"""Keep trained policy config/observation order; borrow only official env runner."""
import copy
import json
from pathlib import Path
import runpy
import sys
import torch

BUNDLE = Path(__file__).resolve().parent/'frozen_eval'
sys.path.insert(0, str(BUNDLE))
checkpoint = Path(sys.argv[sys.argv.index('--checkpoint')+1]).resolve()
runtime = Path(sys.argv[sys.argv.index('--runtime-config-checkpoint')+1]).resolve()
output = Path(sys.argv[sys.argv.index('--output-dir')+1])
if checkpoint == runtime:
    raise ValueError("Reference environment and trained policy must be separate checkpoints")
original_load = torch.load
training_cfg = None
audit = {}

def load(handle, *args, **kwargs):
    global training_cfg
    payload = original_load(handle, *args, **kwargs)
    source = handle if isinstance(handle, (str, Path)) else getattr(handle, 'name', None)
    if not isinstance(source, (str, Path)):
        return payload
    path = Path(source).resolve()
    if path == checkpoint:
        training_cfg = copy.deepcopy(payload['cfg'])
    elif path == runtime:
        if training_cfg is None:
            raise RuntimeError("Missing policy config")
        task = str(training_cfg.task.task_name).lower()
        ref = payload["cfg"].task
        ref_task = str(ref.get("task_name", ref.get("name", ""))).lower()
        if ref_task not in (task, task+"_image", task+"_ph", task+"_image_abs"):
            raise ValueError("Runtime checkpoint belongs to a different task")
        cfg = copy.deepcopy(training_cfg)
        cfg.task.env_runner = copy.deepcopy(payload['cfg'].task.env_runner)
        payload = dict(payload, cfg=cfg)
        audit.update(policy='scratch AdaTempo', action_frame='base', checkpoint=str(checkpoint),
                     training_observation_order=list(training_cfg.policy.shape_meta.obs),
                     preserved_entire_policy_configuration=True)
        print('POLICY_CONFIG_PRESERVED', audit, flush=True)
    return payload

torch.load = load
# The optional gripper observer assumes Square-specific env.nuts and
# crashes on both Lift and Can. Run the exact control and reward core directly.
try:
    runpy.run_path(str(BUNDLE/'core.py'), run_name='__main__')
finally:
    torch.load = original_load
assert audit
(output/'policy_config_verified.json').write_text(json.dumps(audit, indent=2))
