"""CPU smoke tests: tiny artificial inputs, not task performance."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from adatempo.tempo import consensus_mad, plan
from reproduce import ROOT, run


class DataTests(unittest.TestCase):
    def test_equations(self):
        median, q = consensus_mad([[0, 0, 1, 1]]*3, 0.15)
        np.testing.assert_array_equal(median, [0, 0, 1, 1])
        np.testing.assert_array_equal(q, np.ones(4))
        opts = SimpleNamespace(c_base=1, c_free=4, lookahead=10, softmin_temperature=.1,
                               boundary_phase=.035, slew_up=.06, slew_down=.15)
        p, future, c = plan(np.ones(100), opts)
        self.assertEqual(p[0], 1)
        self.assertEqual(p[-1], 1)
        for i in range(100):
            win = p[np.minimum(i+np.arange(10), 99)]
            self.assertAlmostEqual(future[i], -.1*np.log(np.exp(-win/.1).mean()))
        self.assertLessEqual(np.diff(c).max(), .060001)
        self.assertGreaterEqual(np.diff(c).min(), -.150001)

    def test_hdf5(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            times = np.arange(84, dtype=np.float32)
            images = np.broadcast_to(times[:, None, None, None], (84, 84, 84, 3)).astype("uint8")
            with h5py.File(root/"input.hdf5", "w") as dp:
                for i in range(3):
                    a = np.tile(times[:, None], (1, 14))
                    a[:, 1] = np.sin(times/(3+i))
                    with h5py.File(root/f"episode_{i}.hdf5", "w") as f:
                        f["action"] = a
                        f["observations/qpos"] = a
                        f["observations/qvel"] = a
                        for camera in ("top","cam_high","cam_left_wrist","cam_right_wrist"):
                            f["observations/images/"+camera] = images
                    g = dp.create_group(f"data/demo_{i}")
                    g["actions"] = a[:, :7]*.01
                    g["states"] = a
                    g["rewards"] = g["dones"] = times*0
                    for group, offset in (("obs", 0), ("next_obs", 1)):
                        g[group+"/robot0_eef_pos"] = a[:, :3]+offset
                        g[group+"/robot0_eef_quat"] = np.tile([0.,0.,0.,1.], (84,1))
                        g[group+"/agentview_image"] = images
                        g[group+"/robot0_eye_in_hand_image"] = images
                        g[group+"/robot0_gripper_qpos"] = a[:, :2]
            bounds = ["--c-base", 1.85, "--c-free", 3.8, "--protocol", "paper"]
            for entry, dest in [("adatempo/backends/real_world/generate.py","real"),
                                ("adatempo/backends/simulation/aloha_generate.py","sim")]:
                extra = ["--output-dir",root/"data"] if dest=="sim" else []
                run([ROOT/entry,"--episodes",3,"--source-dir",root,"--labels-dir",root/dest,*extra,*bounds],False)
            with np.load(root/"real/episode_0.npz") as z:
                self.assertEqual(z["virtual_next_phase"][-1],83)
                np.testing.assert_allclose(z["virtual_next_phase"][:-1],z["virtual_phase"][1:])
            with h5py.File(root/"data/episode_0.hdf5") as f:
                n = f.attrs["valid_length"]
                np.testing.assert_allclose(f["action"][:n,0],f["source_next_phase"][:n],atol=1e-5)
                np.testing.assert_allclose(f["observations/images/top"][:n,0,0,0],np.rint(f["source_phase"][:n]))
            run([ROOT/"adatempo/backends/robomimic/generate.py","--source",root/"input.hdf5","--output",root/"dp.hdf5",
                 "--manifest",root/"manifest.json","--labels-dir",root/"dp","--reached-pose-labels","--confirm-absolute-actions",
                 "--base-pos",0,0,0,"--eef-to-controller-rotvec",0,0,0,*bounds],False)
            with h5py.File(root/"dp.hdf5") as f:
                g=f["data/demo_0"]
                np.testing.assert_allclose(g["actions"][:,0],g["adatempo/source_next_phase"][:],atol=1e-5)
                np.testing.assert_allclose(g["obs/robot0_eef_pos"][:,0],g["adatempo/source_phase"][:],atol=1e-5)
                self.assertEqual(g["actions"][-1,0],84)


if __name__ == "__main__":
    unittest.main()
