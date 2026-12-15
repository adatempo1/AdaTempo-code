"""Recompute metrics from first successes; compare published values only afterwards."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from profiles import ALOHA, BOUNDS, DP, DP_SETTINGS, REAL_TABLE, SIM_TABLE
from reproduce import ROOT, digest


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read_result(task, d):
    if task in DP:
        required = dict(high_gain=True, strict_reload=True, adaptive_microsteps=True,
                        undo_torque_limits=True, velocity_feedforward=False,
                        test_start_seed=100000, num_rollouts_requested=100,
                        num_rollouts_observed=100, policy_prediction_horizon=16)
        aliases = {"control_frequency":"control_frequency_hz", "position_safe_step":"position_safe_step_m",
                   "rotation_safe_step":"rotation_safe_step_rad"}
        required.update({aliases.get(k,k):v for k,v in DP_SETTINGS.items()})
        for key, value in required.items():
            check(d[key] == value, "Mismatch: "+key)
        steps = d["first_success_steps"]
        rewards = {int(k.split("_")[-1]): v for k,v in d.items() if k.startswith("test/sim_max_reward_")}
        check(set(rewards) == set(range(100000,100100)), "Wrong DP seeds")
        for idx, step in enumerate(steps):
            check(rewards[100000+idx] == int(step is not None), "Reward and first success disagree")
        horizon = 400
    else:
        check(d["task"] == ALOHA[task] and d["mode"] == "constant" and d["settings"]["constant_speed"] == 1
              and d["settings"]["high_gain_xml"] and d["settings"]["dt"] == .02
              and d["policy_config"]["num_queries"] == 25, "Wrong ALOHA configuration")
        check(sorted(row["seed"] for row in d["records"]) == list(range(1000,1100)), "Wrong ACT seeds")
        steps = []
        for row in d["records"]:
            check(type(row["success"]) is bool and row["success"] == (row["highest_reward"] == 4),
                  "Invalid ALOHA success")
            steps.append(row["control_steps"] if row["success"] else None)
        horizon = 400 if task == "transfer_cube" else 500
    success = [s for s in steps if s is not None]
    check(len(steps) == 100 and len(success) == d["successes"] and
          math.isclose(d["success_rate"], len(success)/100), "Missing or inconsistent rollouts")
    check(all(type(s) is int and 0 < s <= horizon for s in success), "Invalid completion step")
    return success


def aggregate(task, source_mean, groups):
    check(set(groups) == {0,1,2} and source_mean > 0 and math.isfinite(source_mean), "Need three seeds and source mean")
    per_seed = []
    hz = 20 if task in DP else 50
    for seed in range(3):
        steps = read_result(task, groups[seed])
        per_seed.append(dict(training_seed=seed, successes=len(steps),
                             successful_seconds=mean(steps)/hz if steps else None,
                             sod=source_mean/mean(steps) if steps else None))
    sr = mean(item["successes"] for item in per_seed)
    sod = mean(item["sod"] for item in per_seed) if all(item["successes"] for item in per_seed) else None
    expected = SIM_TABLE[task]
    return dict(task=task, per_seed=per_seed, success_percent=sr, sod=sod,
                table_II_percent_sod=expected,
                numerical_match=sod is not None and (round(sr,2),round(sod,2)) == expected)


def simulation(folder):
    cfg = json.loads((folder/"run.json").read_text())
    task = cfg["preset"]
    check(task in SIM_TABLE and cfg["bounds"] == list(BOUNDS[task]), "Wrong task or bounds")
    check(cfg["episodes"] == (200 if task in DP else 50), "Wrong episode count")
    check(digest(Path(cfg["manifest"])) == cfg["manifest_sha256"], "Changed dataset manifest")
    groups, identities, runtimes = {}, set(), set()
    for seed in range(3):
        path = folder/f"seed{seed}"
        train = json.loads((path/"identity.json").read_text())
        audit = json.loads((path/"eval/audit.json").read_text())
        log = path/"eval/eval_log.json"
        check(train["training_seed"] == audit["training_seed"] == seed and
              train["preset"] == audit["preset"] == task and
              train["sha256"] == audit["sha256"] and train["run_sha256"] == digest(folder/"run.json")
              and digest(log) == audit["log_sha256"], "Wrong checkpoint, task, or changed run log")
        identities.add(train["sha256"])
        runtimes.add(audit["runtime_sha256"])
        groups[seed] = json.loads(log.read_text())
    check(len(identities)==3 and len(runtimes)==1, "Repeated checkpoint or different runtime configs")
    return aggregate(task,cfg["demo_steps"],groups)


def real(task, path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    check(sorted(int(r["trial"]) for r in rows) == list(range(1,31)), "Expected trials 1 through 30")
    times = []
    for r in rows:
        check(r["success"] in ("0","1"), "Use 0 or 1 for success")
        if r["success"] == "1":
            elapsed = float(r["first_success_s"])-float(r["first_motion_s"])
            check(math.isfinite(elapsed) and elapsed > 0, "Invalid completion time")
            times.append(elapsed)
    avg = mean(times) if times else None
    return dict(task=task, successes=len(times), attempts=30, mean_success_seconds=avg,
                table_III_count_seconds=REAL_TABLE[task],
                numerical_match=avg is not None and (len(times),round(avg,1)) == REAL_TABLE[task])


def archived():
    folder = ROOT/"evidence"
    groups = {i:json.loads((folder/f"square_seed{i}.json").read_text()) for i in range(3)}
    result = aggregate("square",30154/200,groups)
    result["origin"] = "20260914 archive; not a new evaluation or proof of Table II provenance"
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("archive")
    sub.add_parser("sim").add_argument("folder", type=Path)
    r = sub.add_parser("real")
    r.add_argument("preset", choices=sorted(REAL_TABLE))
    r.add_argument("csv", type=Path)
    args = p.parse_args()
    result = simulation(args.folder) if args.command == "sim" else (
        real(args.preset,args.csv) if args.command == "real" else archived())
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result["numerical_match"]:
        raise SystemExit(2)
