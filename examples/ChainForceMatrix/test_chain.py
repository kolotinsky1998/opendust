"""Local checks. No GPU, cluster connection or production data required."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

import workflow as w
import reconstruction as rec


class TestChain(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.p, self.cfg, self.case = w.settings(self.out)
        self.r = w.configurations()
        self.m = self.cfg.dust_mass_kg
        self.h = np.ptp(self.r[0, :, 2]) / 21
        self.bounds = (self.r[:, :, 2].min(), self.r[:, :, 2].max())

    def test_geometry(self):
        geo = [w.geometry(self.cfg, self.case, self.r, i) for i in range(17)]
        pos = np.stack([g.simulation_positions_m for g in geo])
        np.testing.assert_allclose(pos-pos[0], self.r-self.r[0], atol=1e-17)
        self.assertEqual(len({(g.radius_m, g.height_m) for g in geo}), 1)
        self.assertAlmostEqual(self.h, 1.336837995e-4, places=12)

    def test_trap(self):
        q = -np.linspace(1, 2, 8)*1e-15
        z = self.r[0, :, 2]
        force = -self.m*self.cfg.gravity_m_s2 - q*(750 + 2e5*z - 5e7*z**2)
        trap = w.fit_trap(z, q, force, self.cfg, 8., z_bounds=self.bounds)
        e = rec.field(self.r[0], trap)
        np.testing.assert_allclose(force + q*e[:, 2], -self.m*self.cfg.gravity_m_s2)
        self.assertAlmostEqual(np.sqrt(q*trap["kappa_V_m2"]/self.m).mean()/(2*np.pi), 8.)

    def test_monotone_trap_including_displacements(self):
        z = self.r[0, :, 2]
        q = -np.linspace(1, 2, 8)*1e-15
        for curvature in (-1e8, 1e8):
            force = -self.m*self.cfg.gravity_m_s2 - q*(1000 + 1e5*z + curvature*z**2)
            trap = w.fit_trap(z, q, force, self.cfg, 8., z_bounds=self.bounds)
            slopes = trap["E1_V_m2"] + 2*trap["E2_V_m3"]*np.array(self.bounds)
            self.assertTrue(np.all(slopes > 0))
            self.assertAlmostEqual(min(slopes), 1.)
            values = rec.field(self.r, trap)[:, :, 2]
            self.assertTrue(np.all(values[9:].diagonal() > values[0]))

    def test_bonds_and_rotation(self):
        b = np.eye(8, 7, -1) + 2*np.eye(8, 7, -2)
        forces = -(self.r - self.r[0])
        forces[1:9, :, 2] = self.h*((np.eye(8)[:-1]+np.eye(8)[1:]).T @ b.T)
        forces[1, 7, 1] = 3*self.h
        result = rec.matrices(self.r, forces)
        np.testing.assert_allclose(result["signed_axes_N_m"], -np.eye(24))
        np.testing.assert_allclose(result["B_N_m"], b)
        np.testing.assert_allclose(result["closure_N_m"], 0, atol=1e-12)
        self.assertAlmostEqual(result["forward_N_m"][21, 1], -3)
        self.assertAlmostEqual(result["forward_N_m"][5, 1], 1)
        with self.assertRaisesRegex(ValueError, "Unstable"):
            rec.spectra(rec.matrices(self.r, -forces), self.m, self.p)

    def test_synthetic_pipeline(self):
        # Known harmonic response, varying charge, nonzero equilibrium residual.
        trap = dict(kappa_V_m2=-3e5, E0_V_m=950., E1_V_m2=3e5, E2_V_m3=1e7, z_star_m=0.)
        expected = -self.m*(2*np.pi*8)**2
        paths = []
        for i, r in enumerate(self.r):
            q = np.full((100, 8), -(1+i/100)*1e-15)
            p = expected*(r-self.r[0]) - q[..., None]*rec.field(r, trap)
            p[..., 2] -= self.m*self.cfg.gravity_m_s2
            p += 1e-14
            meta = dict(status="complete", parent="ref", fingerprint="ref", config={},
                        field={}, mach=.5, experimental_sha256="test", radius_m=.01,
                        height_m=.02, dt_s=1e-6, burn_in_step=10, stationarity_warning=False)
            data = dict(laboratory_positions_m=r, charge_history_C=q, mean_charge_C=q.mean(0),
                        sem_charge_C=np.zeros(8), nonexternal_force_history_N=p)
            paths.append(w.prefix(self.cfg, i))
            w.sim.save_iteration_artifact(paths[-1], data, meta)
        rec.analyze(self.cfg, self.r, dict(trap=trap, parameters=self.p), meta, paths)
        self.assertTrue(json.loads((self.out/"stability.json").read_text())["stable"])
        mat = np.loadtxt(self.out/"forward_N_m.csv", delimiter=",")
        np.testing.assert_allclose(mat, np.eye(24)*expected, atol=1e-22)
        with np.load(self.out/"spectra.npz") as s:
            self.assertEqual(s["G"].shape, (251, 8, 3))
            np.testing.assert_allclose(s["G_normalized"][20], 1., atol=1e-9)
            np.testing.assert_allclose(s["S_a"], s["S_a"].conj().swapaxes(1, 2), atol=1e-22)
        self.assertTrue((self.out/"spectra.png").is_file())

    def test_vertical_forcing(self):
        result = rec.matrices(self.r, -(self.r-self.r[0])*self.m*(2*np.pi*8)**2)
        result["B_N_m"][1, 0] = self.m*1000
        spec = rec.spectra(result, self.m, self.p)
        self.assertGreater(spec["G"][20, 1, 2], spec["G"][20, 1, 0])
        np.testing.assert_allclose(spec["G"][:, 0, 2], spec["G"][:, 0, 0])

    def test_submission(self):
        stub = self.out / "sbatch"
        stub.write_text("""#!/bin/bash
echo "$@" >> "$OPENDUST_OUTPUT/calls"
echo "$(wc -l < "$OPENDUST_OUTPUT/calls" | tr -d ' ');test"
""")
        stub.chmod(0o700)
        env = dict(os.environ, OPENDUST_OUTPUT=str(self.out), PATH=f"{self.out}:/usr/bin:/bin")
        subprocess.run(["bash", str(w.HERE/"submit_slurm.sh")], check=True, env=env)
        calls = (self.out/"calls").read_text().splitlines()
        self.assertEqual(len(calls), 3)
        self.assertIn("--array=1-16", calls[1])
        self.assertIn("--dependency=afterok:1", calls[1])
        self.assertIn("--dependency=afterok:2", calls[2])

        script = self.out / "submit_slurm.sh"
        script.write_bytes((w.HERE / script.name).read_bytes())
        env.pop("OPENDUST_OUTPUT")
        subprocess.run(["bash", str(script)], check=True, env=env)
        default_calls = (self.out / "results_2p19" / "calls").read_text().splitlines()
        self.assertEqual(len(default_calls), 3)
        self.assertFalse((self.out / "results").exists())


if __name__ == "__main__":
    unittest.main()
