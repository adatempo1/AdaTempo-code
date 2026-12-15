"""Table I sets the paper profile, Tables II–III are comparison targets only."""
import json
from pathlib import Path
ALOHA = {"transfer_cube": "sim_transfer_cube_human", "insertion": "sim_insertion_human"}
DP = {"lift", "can", "square"}
BOUNDS = {
    name: tuple(bounds)
    for name, bounds in json.loads((Path(__file__).resolve().parent / "configs/paper_tasks.json").read_text())["bounds"].items()
}
SIM_TABLE = {
    "transfer_cube": (83.67, 2.77), "insertion": (25.00, 2.65),
    "lift": (100.00, 3.28), "can": (82.67, 3.57), "square": (86.33, 1.90),
}
REAL_TABLE = {
    "picking_cube": (28, 6.1), "sorting": (14, 18.2), "pouring": (26, 18.3),
    "folding": (23, 14.2), "stacking_cups": (20, 7.8), "conveyor_fast": (29, 3.2),
}
# 2026-09-14 archive fingerprints; not a claim of Table II provenance.
DP_SOURCE = {
    "square": "e6e88425e06a8b423de97b3602dd7592014b62beb72a31da8c52c333f6e5d27d",
    "lift": "89c56a91fd5841f9cd822944a6a8bafb5a6659d85922529bbc8ba8e0472a13bb",
    "can": "f1556eb436140a7e5b2339e9f6ebdb0d665c8aded41a5cd02904786d8257fe15",
}
DP_SETTINGS = dict(controller_kp=3000, controller_damping=0.5, control_frequency=20,
                   gripper_speed_scale=5, position_safe_step=0.00924, rotation_safe_step=0.08,
                   max_substeps=5, torque_ctrl_limit=5000, torque_force_limit=40,
                   execute_actions=8, inference_seed=42, max_steps=400, target_schedule="A",
                   action_reference_frame="base")
