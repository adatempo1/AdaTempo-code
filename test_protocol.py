import ast
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree as ET

from profiles import BOUNDS, REAL_TABLE, SIM_TABLE
from score import archived, read_result, real, ROOT


class ProtocolTests(unittest.TestCase):
    def test_launcher_all_profiles(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from reproduce import generate, process, digest
        for name, bounds in BOUNDS.items():
            with TemporaryDirectory() as tmp, patch("reproduce.run") as runner:
                out = Path(tmp)
                a = SimpleNamespace(preset=name, cmin=None, cmax=None, source=out/"source",
                                    run=out, output=out, dry_run=True, seed=None, runtime=out/"runtime.ckpt")
                generate(a)
                self.assertTrue(runner.called)
                cmd = runner.call_args_list[0].args[0]
                self.assertEqual(cmd[cmd.index("--protocol")+1], "paper")
                self.assertEqual(cmd[cmd.index("--consensus-mode")+1], "paper")
                manifest = out/"manifest.json"
                manifest.write_text("{}")
                (out/"run.json").write_text(json.dumps(dict(preset=name,bounds=bounds,episodes=50,
                    manifest=str(manifest),manifest_sha256=digest(manifest),source="source")))
                for command in ["train", "evaluate"]:
                    runner.reset_mock()
                    a.command = command
                    if command == "evaluate" and name in REAL_TABLE:
                        with self.assertRaises(ValueError):
                            process(a)
                        continue
                    process(a)
                    self.assertEqual(runner.call_count, 1 if name in REAL_TABLE else 3)
                    for call in runner.call_args_list:
                        cmd = call.args[0]
                        self.assertTrue(cmd[0].is_file())
                        if command == "evaluate":
                            self.assertEqual(cmd[cmd.index("--num-rollouts")+1],100)

    def test_tables(self):
        self.assertEqual(set(BOUNDS), set(REAL_TABLE) | set(SIM_TABLE))
        self.assertEqual(len(BOUNDS), 11)

    def test_edited_generated_dataset_rejected(self):
        from reproduce import fingerprints, verify_generated
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            dataset = out / "dataset.hdf5"
            dataset.write_bytes(b"fixture")
            receipt = {"artifacts_sha256": fingerprints(out, [dataset])}
            verify_generated(out, receipt)
            dataset.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_generated(out, receipt)

    def test_historical_mismatch(self):
        report = archived()
        self.assertEqual([r["successes"] for r in report["per_seed"]], [76, 52, 78])
        self.assertAlmostEqual(report["sod"], 1.84178607756)
        self.assertFalse(report["numerical_match"])

    def test_reject_control_drift(self):
        d = json.loads((ROOT/"evidence/square_seed0.json").read_text())
        d["controller_kp"] = 300
        with self.assertRaises(ValueError):
            read_result("square", d)

    def test_aloha(self):
        rows = [dict(seed=1000+i, success=i < 70, highest_reward=4 if i<70 else 2,
                     control_steps=120 if i<70 else 400) for i in range(100)]
        data = dict(task="sim_transfer_cube_human", mode="constant", successes=70, success_rate=.7,
                    settings=dict(constant_speed=1, dt=.02, high_gain_xml=True), records=rows,
                    policy_config=dict(num_queries=25))
        self.assertEqual(read_result("transfer_cube", data), [120]*70)
        rows[-1]["seed"] = 1000
        with self.assertRaises(ValueError):
            read_result("transfer_cube", data)

    def test_real(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"trials.csv"
            with p.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["trial","success","first_motion_s","first_success_s"])
                for i in range(30):
                    w.writerow([i+1,int(i<20),2,9 if i<20 else ""])
            result = real("stacking_cups",p)
            self.assertEqual(result["mean_success_seconds"],7)
            self.assertEqual(result["successes"],20)

    def test_act_contract(self):
        code = ast.parse((ROOT/"real/act/train_server.py").read_text())
        funcs = {f.name:len(f.args.args) for f in code.body if isinstance(f,ast.FunctionDef)}
        for name,n in [("discover_and_validate",2),("make_loaders",5),("atomic_torch_save",2),("main",0)]:
            self.assertEqual(funcs[name],n)
        assets = ROOT/"sim/act/assets"
        self.assertEqual(len(list(assets.glob("*high_gain.xml"))),2)
        for xml in assets.glob("*.xml"):
            for node in ET.parse(xml).iter():
                if "file" in node.attrib:
                    self.assertTrue((assets/node.attrib["file"]).exists(),node.attrib["file"])
