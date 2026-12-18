"""Offline scheduler simulations. No Slurm access or GPU required."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign
import controller
from common import save
import target


def options(root, **kw):
    opts = dict(
        root=root,
        source=root.parent / "pilot",
        phase="target",
        submit_controller=True,
        controller_step=False,
        after_array=None,
        one_batch=False,
        auto=False,
        batch=12,
        parallel=6,
        gpu_hours=80.0,
        minutes=60,
        dry_run=False,
    )
    opts.update(kw)
    return SimpleNamespace(**opts)


@pytest.fixture
def queue(monkeypatch):
    calls = []
    monkeypatch.setattr(campaign.shutil, "which", lambda exe: exe)

    def sbatch(cmd, **kwargs):
        assert cmd[0] == "sbatch"
        calls.append((cmd, kwargs["env"]))
        return SimpleNamespace(returncode=0, stdout=f"{100+len(calls)};cluster\n", stderr="")

    monkeypatch.setattr(campaign.subprocess, "run", sbatch)
    monkeypatch.setattr(controller, "live_ids", lambda: set())
    monkeypatch.setattr(
        target,
        "initialize",
        lambda *a, **k: dict(
            q_e=-4462.0, se_e=14.0, background="test", sources=[1, 2], averaged_snapshots=20
        ),
    )
    return calls


def worker(root, after=None, **kwargs):
    return options(root, submit_controller=False, controller_step=True, after_array=after, **kwargs)


def test_controller_chain(tmp_path, queue, monkeypatch):
    campaign.main(options(tmp_path))
    assert len(queue) == 1 and "slurm_controller.sh" in queue[0][0]
    monkeypatch.setenv("SLURM_JOB_ID", "101")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("SBATCH_PARTITION", "cpu")
    campaign.main(worker(tmp_path))
    assert len(queue) == 3
    gpu, env = queue[1]
    assert "slurm_case.sh" in gpu and "--array=0-11%6" in gpu and "--time=60" in gpu
    assert (
        not {"SLURM_JOB_ID", "JAX_PLATFORMS", "CUDA_VISIBLE_DEVICES", "SBATCH_PARTITION"}
        & env.keys()
    )
    cpu = queue[2][0]
    assert "--dependency=afterany:102" in cpu
    assert cpu[cpu.index("--after-array") + 1] == "102"
    assert cpu[cpu.index("--gpu-hours") + 1] == "80.0"
    with pytest.raises(SystemExit, match="Not the current"):
        campaign.main(worker(tmp_path))
    monkeypatch.setenv("SLURM_JOB_ID", "103")
    monkeypatch.setattr(campaign, "accounting", lambda *_: 12000)
    with pytest.raises(SystemExit, match="incomplete"):
        campaign.main(worker(tmp_path, "102"))
    assert len(queue) == 3
    assert campaign.status(tmp_path) == 12000


def test_existing_array_and_duplicate_guard(tmp_path, queue, monkeypatch):
    save(tmp_path / "batches" / "42.json", dict(phase="target", count=4, id="751"))
    monkeypatch.setattr(controller, "live_ids", lambda: {"751", "101"})
    campaign.main(options(tmp_path))
    assert "--dependency=afterany:751" in queue[0][0]
    with pytest.raises(SystemExit, match="already active"):
        campaign.main(options(tmp_path))
    assert len(queue) == 1


def test_controller_no_submit_at_budget(tmp_path, queue, monkeypatch):
    save(tmp_path / "controller.json", dict(id="500"))
    save(tmp_path / "batches" / "99.json", dict(id="300", count=1, phase="target"))
    save(tmp_path / "manifests" / "99.json", [dict(id="existing")])
    monkeypatch.setenv("SLURM_JOB_ID", "500")
    monkeypatch.setattr("common.complete", lambda *args: True)
    seq = iter([None, None, 3600])
    monkeypatch.setattr(campaign, "accounting", lambda *args: next(seq))
    monkeypatch.setattr(campaign.time, "sleep", lambda _: None)
    campaign.main(worker(tmp_path, "300", gpu_hours=1))
    assert not queue


def test_controller_dry(tmp_path, queue, capsys):
    campaign.main(options(tmp_path, dry_run=True))
    assert "slurm_controller.sh" in capsys.readouterr().out
    assert not queue and not list(tmp_path.iterdir())


def test_controller_next_round(tmp_path, queue, monkeypatch):
    save(tmp_path / "controller.json", dict(id="999"))
    save(tmp_path / "batches" / "89.json", dict(id="400", count=1, phase="target"))
    save(tmp_path / "manifests" / "89.json", [dict(id="existing")])
    monkeypatch.setenv("SLURM_JOB_ID", "999")
    monkeypatch.setattr("common.complete", lambda *args: True)
    monkeypatch.setattr(campaign, "accounting", lambda *args: 3600)
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr("analyse.report", lambda *a, **k: [target.first_batch(-4462.0)[0]])
    campaign.main(worker(tmp_path, "400", gpu_hours=3))
    assert len(queue) == 2
    assert "--array=0-1%2" in queue[0][0]
    manifest = json.loads(Path(queue[0][0][-1]).read_text())
    assert [j["kind"] for j in manifest] == ["fixed", "fixed"]
    assert "--dependency=afterany:101" in queue[1][0]


def test_controller_memory_request_and_rejection(tmp_path, queue, monkeypatch):
    script = (controller.HERE / "slurm_controller.sh").read_text()
    assert "#SBATCH --mem" not in script
    monkeypatch.setenv("SBATCH_MEM_PER_NODE", "8G")

    def reject(cmd, **kwargs):
        assert "SBATCH_MEM_PER_NODE" not in kwargs["env"]
        assert not any(arg.startswith("--mem") for arg in cmd)
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="sbatch: error: Memory specification can not be satisfied\n"
            "sbatch: error: Batch job submission failed: Requested node configuration is not available",
        )

    monkeypatch.setattr(controller.subprocess, "run", reject)
    with pytest.raises(SystemExit, match="Initial controller rejected") as error:
        campaign.main(options(tmp_path))
    assert "Memory specification" in str(error.value)
    assert not (tmp_path / "controller.json").exists()
    assert not (tmp_path / "batches").exists()
