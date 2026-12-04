"""Mocked end-to-end graph run: exercises orchestration (repo setup, fan-out,
operator.add reducers, collector) with stubbed agents and a fake Docker env —
no real containers, no LLM calls.
"""
import subprocess

import agent.docker_env as docker_env_mod
from graph import graph_builder as gb


class FakeDockerEnv:
    started = []  # container IDs, in start order

    def __init__(self, instance_id, timeout=600, image_name=None, repo_path=None):
        self.instance_id = instance_id
        self.repo_path = repo_path or "/app"
        self.container_id = None

    def start(self):
        self.container_id = f"fake-{self.instance_id}-{len(FakeDockerEnv.started)}"
        FakeDockerEnv.started.append(self.container_id)
        return True

    def run_command(self, cmd, timeout=None, **kw):
        return (0, "", "")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *a):
        return False


def _stub(result):
    class _Agent:
        def __init__(self, *a, **k):
            pass

        def run(self):
            return dict(result)
    return _Agent


def _init_state():
    return {
        "instance_id": "inst-1",
        "repo": "NodeBB/NodeBB",
        "base_commit": "abc1234",
        "problem_statement": "bug",
        "test_cmds": [],
        "image_key": "jefzda/sweap-images:fake",
        "instance_setup_script": "",
        "swe_bench_subset": "pro",
        "model_name": "anthropic:claude-sonnet-4-5",
        "log_dir": "/tmp/e2e-logs",
        "max_cost": 3.0,
        "localizer_plan": "", "reproducer_plan": "", "patch_editor_plan": "",
        "feasibility_status": None, "feasibility_score": None, "feasibility_details": None,
        "plan_refinement_count": 0,
        "triage_buggy_files": None, "triage_buggy_functions": None,
        "localizer_file": [], "localizer_rationale": [],
        "reproducer_status": [], "reproducer_output": [],
        "reproducer_script": None, "reproducer_expected": None, "reproducer_actual": None,
        "patch_editor_modified_file": [], "patch_editor_patch": [], "patch_editor_unified_diff": [],
        "done_count": 0,
        "reproducer_baseline_regression": None,
        "patch_attempt_count": 0, "patch_validation_status": None, "patch_validation_details": None,
        "reproducer_docker_id": None, "patch_editor_docker_id": None,
        "last_n_observations": 0, "truncate_view": False,
    }


def _patch_env(monkeypatch):
    """Fake Docker + stubbed agents; returns the list of `docker rm -f` targets."""
    FakeDockerEnv.started = []
    monkeypatch.setattr(docker_env_mod, "DockerEnvironment", FakeDockerEnv)

    # Stub the three execution agents with canned state updates
    monkeypatch.setattr(gb, "LocalizerAgent", _stub({
        "localizer_file": ["pkg/core.py"], "localizer_rationale": ["root cause"], "done_count": 1,
    }))
    monkeypatch.setattr(gb, "ReproducerAgent", _stub({
        "reproducer_status": ["validated_passed"], "reproducer_output": ["ok"], "done_count": 1,
    }))
    monkeypatch.setattr(gb, "PatchEditorAgent", _stub({
        "patch_editor_modified_file": ["pkg/core.py"],
        "patch_editor_patch": ["patch"],
        "patch_editor_unified_diff": ["diff --git a/pkg/core.py b/pkg/core.py"],
        "done_count": 1,
    }))

    # Don't spawn real `docker rm`; record what would have been removed
    removed = []
    real_run = subprocess.run
    def fake_run(args, *a, **k):
        if isinstance(args, (list, tuple)) and args and args[0] == "docker":
            if args[1:3] == ["rm", "-f"]:
                removed.append(args[3])
            class R:
                returncode = 0
                stdout = ""
                stderr = ""
            return R()
        return real_run(args, *a, **k)
    monkeypatch.setattr(subprocess, "run", fake_run)
    return removed


def _stub_triage(monkeypatch, status):
    monkeypatch.setattr(gb, "triage_node", lambda state: {"feasibility_status": status})


def test_no_plan_graph_end_to_end(monkeypatch):
    removed = _patch_env(monkeypatch)

    app = gb.compile_graph(no_plan=True)
    result = app.invoke(_init_state())

    # Orchestration aggregated all three agents' outputs via operator.add reducers
    assert result["localizer_file"] == ["pkg/core.py"]
    assert result["reproducer_status"] == ["validated_passed"]
    assert result["patch_editor_modified_file"] == ["pkg/core.py"]
    assert result["patch_editor_unified_diff"] == ["diff --git a/pkg/core.py b/pkg/core.py"]
    assert result["done_count"] == 3  # 1 per agent, summed by the reducer
    # repo_node starts reproducer + editor containers only; the localizer starts its own
    assert result["reproducer_docker_id"] in FakeDockerEnv.started
    assert result["patch_editor_docker_id"] in FakeDockerEnv.started
    assert "shared_docker_id" not in result
    assert len(FakeDockerEnv.started) == 3
    # every container started is removed
    assert sorted(removed) == sorted(FakeDockerEnv.started)


def test_triage_high_skips_localizer_container(monkeypatch):
    removed = _patch_env(monkeypatch)
    _stub_triage(monkeypatch, "HIGH")

    app = gb.compile_graph(triage_sequential=True)
    result = app.invoke(_init_state())

    assert result["localizer_file"] == ["(skipped - HIGH feasibility)"]
    assert len(FakeDockerEnv.started) == 2  # reproducer + patch editor only
    assert sorted(removed) == sorted(FakeDockerEnv.started)


def test_triage_low_starts_localizer_container(monkeypatch):
    removed = _patch_env(monkeypatch)
    _stub_triage(monkeypatch, "MEDIUM")

    app = gb.compile_graph(triage_sequential=True)
    result = app.invoke(_init_state())

    assert result["localizer_file"] == ["pkg/core.py"]
    assert len(FakeDockerEnv.started) == 3
    assert sorted(removed) == sorted(FakeDockerEnv.started)


def test_crash_cleanup_uses_registry(monkeypatch):
    removed = _patch_env(monkeypatch)
    docker_env_mod._register_container("inst-1", "leaked-a")
    docker_env_mod._register_container("inst-1", "leaked-b")
    docker_env_mod._register_container("other", "keep-me")

    assert docker_env_mod.remove_instance_containers("inst-1") == 2
    assert sorted(removed) == ["leaked-a", "leaked-b"]
    assert docker_env_mod.remove_instance_containers("inst-1") == 0
    docker_env_mod.forget_container("keep-me")
