"""Portable launcher. No remote jobs, automatic downloads of datasets or implicit resume."""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from statistics import mean

from profiles import ALOHA, BOUNDS, DP, DP_SOURCE, DP_SETTINGS, REAL_TABLE

ROOT = Path(__file__).resolve().parent
SIM = ROOT / "sim"
REAL = ROOT / "real"
BACKENDS = ROOT / "adatempo/backends"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprints(folder, paths):
    return {str(p.relative_to(folder)): digest(p) for p in paths}


def verify_generated(folder, meta):
    for relative, expected in meta["artifacts_sha256"].items():
        p = folder / relative
        if digest(p) != expected:
            raise ValueError(f"Generated artifact changed since generation: {p}")


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)


def run(cmd, dry, dp=False):
    cmd = list(map(str, [sys.executable, "-u", *cmd]))
    print(shlex.join(cmd), flush=True)
    if dry:
        return
    env = dict(os.environ, WANDB_MODE="disabled", DP_DISABLE_ENV_RUNNER="1", DP_EARLY_STOP="0")
    gl = "osmesa" if dp else "egl"
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1",
               MUJOCO_GL=gl, PYOPENGL_PLATFORM=gl)
    paths = [str(ROOT)]
    if dp:
        for var, marker in [("DIFFUSION_POLICY_ROOT", "train.py"), ("ROBOSUITE_ROOT", "robosuite/__init__.py")]:
            if not env.get(var) or not (Path(env[var]) / marker).is_file():
                raise ValueError(f"Set {var} to a checkout containing {marker}")
            env[var] = str(Path(env[var]).resolve())
            paths.insert(1, env[var])
        workspace = Path(env["DIFFUSION_POLICY_ROOT"]) / "diffusion_policy/workspace/train_diffusion_unet_hybrid_workspace.py"
        if "DP_DISABLE_ENV_RUNNER" not in workspace.read_text():
            raise ValueError("Apply dependencies/dp.patch first")
    env["PYTHONPATH"] = os.pathsep.join(paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    subprocess.run(cmd, check=True, env=env)


def choose(a):
    pair = (a.cmin, a.cmax)
    if a.preset:
        if pair != (None, None) and pair != BOUNDS[a.preset]:
            raise ValueError("Bounds disagree with Table I")
        return a.preset
    matches = [k for k, v in BOUNDS.items() if v == pair]
    if len(matches) == 1:
        return matches[0]
    if set(matches) == {"lift", "can"}:
        import h5py
        with h5py.File(a.source) as f:
            name = json.loads(f["data"].attrs["env_args"])["env_name"].lower()
        if name in ("lift", "pickplacecan", "can"):
            return "lift" if name == "lift" else "can"
    raise ValueError("Supply a Table I bound pair, or --preset for ambiguous metadata")


def generate(a):
    t, src, out = choose(a), a.source.resolve(), a.output.resolve()
    lo, hi = BOUNDS[t]
    common = ["--labels-dir", out/"labels", "--c-base", lo, "--c-free", hi,
              "--protocol", "paper", "--consensus-mode", "paper"]
    if t in DP:
        pos, rot = ([-0.5, -0.1, 0.912], [-0.15475754, -0.08371098, 1.48884248]) if t == "can" else (
            [-0.56, 0, 0.912], [0, 0, -1.5707963267948966])
        cmds = [[BACKENDS/"robomimic/generate.py", "--source", src, "--output", out/"dataset.hdf5",
                 "--manifest", out/"manifest.json", *common, "--reached-pose-labels", "--confirm-absolute-actions",
                 "--base-pos", *pos, "--base-quat-wxyz", 1, 0, 0, 0, "--eef-to-controller-rotvec", *rot],
                [SIM/"prepare_task.py", "--variant", out, "--source", src, "--task", t,
                 "--method", "adatempo", "--target-updates", 121301]]
        n = 200
        if not a.dry_run and digest(src) != DP_SOURCE[t]:
            raise ValueError("Source differs from archived absolute-action dataset; check task and frame")
    else:
        n = 50 if t in ALOHA else len(list(src.glob("episode_*.hdf5")))
        if not a.dry_run:
            if n < 2 or {p.name for p in src.glob("episode_*.hdf5")} != {f"episode_{i}.hdf5" for i in range(n)}:
                raise ValueError(f"Expected {n} contiguous episodes starting at 0 for {t}; no silent truncation")
            if t == "conveyor_fast" and n != 60:
                raise ValueError("Conveyor Fast requires 60 episodes")
        entry = [BACKENDS/"simulation/aloha_generate.py", "--output-dir", out/"data"] if t in ALOHA else [BACKENDS/"real_world/generate.py"]
        cmds = [[*entry, "--source-dir", src, "--episodes", n, *common]]
    if not a.dry_run:
        if src == out or src in out.parents:
            raise ValueError("--output must be outside the source data")
        out.mkdir(parents=True, exist_ok=False)
    for i, cmd in enumerate(cmds):
        run(cmd, a.dry_run, dp=i == 1)
    if not a.dry_run:
        manifest = out/("manifest.json" if t in DP else "data/manifest.json" if t in ALOHA else "labels/manifest.json")
        data = json.loads(manifest.read_text())
        steps = data["source_total_steps"]/n if t in DP else mean(r["source_length"] for r in data["episode_records"])
        if t in DP:
            artifacts = fingerprints(out, [out/"dataset.hdf5", out/"config/train.yaml"])
            if data["source_sha256"] != DP_SOURCE[t] or artifacts["dataset.hdf5"] != data["output_sha256"]:
                raise ValueError("DP source or generated dataset changed during generation")
            source_hashes = None
        elif t in ALOHA:
            artifacts = fingerprints(out, sorted((out/"data").glob("episode_*.hdf5")))
            source_hashes = fingerprints(src, sorted(src.glob("episode_*.hdf5")))
        else:
            artifacts = fingerprints(out, sorted((out/"labels").glob("episode_*.npz")))
            source_hashes = fingerprints(src, sorted(src.glob("episode_*.hdf5")))
        write(out/"run.json", dict(preset=t, bounds=[lo, hi], episodes=n, source=str(src),
                                   protocol="paper", consensus_mode="paper", demo_steps=steps,
                                   manifest=str(manifest), manifest_sha256=digest(manifest),
                                   artifacts_sha256=artifacts, source_episodes_sha256=source_hashes))


def process(a):
    out = a.run.resolve()
    meta = json.loads((out/"run.json").read_text())
    t = meta["preset"]
    if list(BOUNDS[t]) != meta["bounds"] or digest(Path(meta["manifest"])) != meta["manifest_sha256"]:
        raise ValueError("Run metadata changed since generation")
    if t in REAL_TABLE and a.command == "evaluate":
        raise ValueError("Physical trials are manual. Use score.py real; no robot commands are issued.")
    if not a.dry_run:
        verify_generated(out, meta)
        if t in REAL_TABLE:
            src = Path(meta["source"])
            if fingerprints(src, sorted(src.glob("episode_*.hdf5"))) != meta["source_episodes_sha256"]:
                raise ValueError("Real demonstration files changed since generation")
    seeds = [a.seed] if a.seed is not None else ([0] if t in REAL_TABLE else [0, 1, 2])
    if t in DP and a.command == "evaluate" and not a.runtime:
        raise ValueError("Provide --runtime with a trusted task-matched official checkpoint")
    for seed in seeds:
        job = out/f"seed{seed}"
        ck = job/"checkpoints"
        model = ck/("final_budget.ckpt" if t in DP else "policy_best.ckpt")
        if a.command == "train":
            if not a.dry_run:
                job.mkdir(exist_ok=False)
            if t in REAL_TABLE:
                cmd = [BACKENDS/"real_world/train.py", "--labels-dir", out/"labels",
                       "--act-code-dir", REAL/"act", "--dataset_dir", meta["source"],
                       "--ckpt_dir", ck, "--num_episodes", meta["episodes"], "--num_epochs", 3000,
                       "--batch_size", 4, "--num_workers", 2, "--seed", seed, "--val_ratio", 0.20,
                       "--chunk_size", 25, "--kl_weight", 10, "--save_every", 250]
            elif t in ALOHA:
                cmd = [BACKENDS/"simulation/aloha_train.py", "--dataset-dir", out/"data", "--ckpt-dir", ck,
                       "--num-episodes", 50, "--chunk-size", 25, "--epochs", 16000,
                       "--batch-size", 8, "--lr", 1e-5, "--kl-weight", 10, "--hidden-dim", 512,
                       "--dim-feedforward", 3200, "--seed", seed, "--source-root", SIM,
                       "--task-name", ALOHA[t]+"_adatempo"]
            else:
                cmd = [SIM/"train_final.py", f"--config-path={out/'config'}", "--config-name=train",
                       f"training.seed={seed}", f"hydra.run.dir={job}"]
            run(cmd, a.dry_run, t in DP)
            if not a.dry_run:
                write(job/"identity.json", dict(training_seed=seed, preset=t, sha256=digest(model),
                      run_sha256=digest(out/"run.json"), command=list(map(str, cmd))))
            continue
        result = job/"eval"
        if not a.dry_run:
            identity = json.loads((job/"identity.json").read_text())
            if (identity["training_seed"] != seed or identity["preset"] != t or
                    identity["run_sha256"] != digest(out/"run.json") or digest(model) != identity["sha256"]):
                raise ValueError("Wrong seed, dataset or checkpoint")
            if result.exists():
                raise FileExistsError(result)
        if t in ALOHA:
            cmd = [SIM/"aloha_eval_highgain_const1.py", "--aloha-root", SIM, "--task", ALOHA[t],
                   "--ckpt-dir", ck, "--checkpoint", model.name, "--chunk-size", 25,
                   "--mode", "constant", "--constant-speed", 1, "--num-rollouts", 100,
                   "--seed-offset", 1000, "--device", "cuda", "--output", result/"eval_log.json"]
        else:
            cmd = [SIM/"eval_policy.py", "--checkpoint", model, "--runtime-config-checkpoint",
                   a.runtime.resolve(), "--dataset-path", out/"dataset.hdf5", "--output-dir", result,
                   "--num-rollouts", 100, "--n-envs", 8, "--start-seed", 100000, "--device", "cuda:0",
                   "--high-gain", "--adaptive-microsteps", "--undo-torque-limits"]
            for k, v in DP_SETTINGS.items():
                cmd += ["--"+k.replace("_", "-"), v]
        run(cmd, a.dry_run, t in DP)
        if not a.dry_run:
            write(result/"audit.json", dict(training_seed=seed, preset=t, sha256=identity["sha256"],
                  runtime_sha256=digest(a.runtime) if t in DP else None,
                  log_sha256=digest(result/"eval_log.json"), command=list(map(str, cmd))))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--source", type=Path, required=True)
    g.add_argument("--output", type=Path, required=True)
    g.add_argument("--cmin", type=float)
    g.add_argument("--cmax", type=float)
    g.add_argument("--preset", choices=sorted(BOUNDS))
    g.add_argument("--dry-run", action="store_true")
    for name in ("train", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--seed", type=int, choices=range(3))
        p.add_argument("--dry-run", action="store_true")
        if name == "evaluate":
            p.add_argument("--runtime", type=Path)
    args = parser.parse_args()
    (generate if args.command == "generate" else process)(args)


if __name__ == "__main__":
    main()
