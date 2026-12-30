"""Launcher regressions for the real distributed smoke check."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_local_check_configures_rendezvous_before_launch(
    monkeypatch, tmp_path, platform
):
    helpers = runpy.run_path(
        str(Path(__file__).parents[1] / "tools/check_distributed.py")
    )
    monkeypatch.setattr(helpers["sys"], "platform", platform)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("GLOO_SOCKET_IFNAME", raising=False)
    monkeypatch.setattr(
        helpers["sys"],
        "argv",
        ["check_distributed", "--work-dir", str(tmp_path / "work")],
    )
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(helpers["subprocess"], "run", run)
    assert helpers["main"]() == 7
    assert len(calls) == 1
    command, kwargs = calls[0]
    assert "--rdzv-backend=static" in command
    assert "--master-addr=127.0.0.1" in command
    assert "--standalone" not in command
    assert "--nproc_per_node=2" in command
    port = next(
        arg.split("=", 1)[1] for arg in command if arg.startswith("--master-port=")
    )
    assert 0 < int(port) <= 65535
    assert kwargs["env"]["ACCELERATE_USE_CPU"] == "true"
    assert kwargs["env"].get("GLOO_SOCKET_IFNAME") == (
        "lo0" if platform == "darwin" else None
    )


def test_rank_worker_forces_gloo_without_mpi_env(monkeypatch, tmp_path):
    """CPU torchrun must select Gloo on MPI-compiled PyTorch when MPI env vars are absent."""
    helpers = runpy.run_path(
        str(Path(__file__).parents[1] / "tools/check_distributed.py")
    )
    for var in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(
        helpers["sys"],
        "argv",
        ["check_distributed", "--work-dir", str(tmp_path / "work")],
    )
    captured_kwargs = {}

    def fake_accelerator(*args, **kwargs):
        captured_kwargs.update(kwargs)
        raise RuntimeError("stop-after-init")

    monkeypatch.setitem(helpers["main"].__globals__, "Accelerator", fake_accelerator)
    with pytest.raises(RuntimeError, match="stop-after-init"):
        helpers["main"]()

    handlers = captured_kwargs.get("kwargs_handlers") or []
    assert len(handlers) == 1
    assert handlers[0].backend == "gloo"


def test_local_check_strips_inherited_mpi_env_vars(monkeypatch, tmp_path):
    """launch_local() must strip inherited MPI env vars so torchrun still picks Gloo."""
    helpers = runpy.run_path(
        str(Path(__file__).parents[1] / "tools/check_distributed.py")
    )
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    monkeypatch.setenv("PMI_SIZE", "4")
    monkeypatch.setenv("PMIX_RANK", "0")
    monkeypatch.setattr(
        helpers["sys"],
        "argv",
        ["check_distributed", "--work-dir", str(tmp_path / "work")],
    )
    captured_env = {}

    def run(command, **kwargs):
        captured_env.update(kwargs["env"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(helpers["subprocess"], "run", run)
    assert helpers["main"]() == 0
    for var in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK"):
        assert var not in captured_env
