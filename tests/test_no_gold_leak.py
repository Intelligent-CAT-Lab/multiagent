"""Guards against leaking gold information (fix patch, gold tests, test lists, the
repository's future) to the agents."""
import json
import os
import subprocess

import pytest

import agent.docker_env as docker_env_mod
from graph import graph_builder as gb

SENTINEL = "GOLD_SENTINEL_7f3a"
GOLD_FIELDS = ("patch", "test_patch", "fail_to_pass", "pass_to_pass", "FAIL_TO_PASS", "PASS_TO_PASS",
               "selected_test_files_to_run", "instance_data", "hints_text")


# --- graph state --------------------------------------------------------------

def test_state_schema_has_no_gold_fields():
    assert not set(GOLD_FIELDS) & set(gb.GraphState.__annotations__)


def test_run_instance_keeps_gold_out_of_state(monkeypatch, tmp_path):
    import main

    captured = {}

    class _App:
        def get_graph(self):
            raise RuntimeError("no png in tests")

        def invoke(self, state):
            captured.update(state)
            return {"patch_editor_unified_diff": [], "patch_editor_patch": []}

    monkeypatch.setattr(gb, "compile_graph", lambda **kw: _App())
    instance = {
        "instance_id": "inst-gold", "repo": "o/r", "base_commit": "abc1234",
        "problem_statement": "bug report", "image_key": "img",
        "patch": f"diff {SENTINEL} patch", "test_patch": f"diff {SENTINEL} tests",
        "fail_to_pass": [f"test_{SENTINEL}"], "pass_to_pass": [f"test_{SENTINEL}"],
        "selected_test_files_to_run": [f"tests/{SENTINEL}.py"],
    }
    main.run_instance("inst-gold", instance, "m", log_dir=str(tmp_path), swe_bench_subset="pro")

    assert captured, "graph was not invoked"
    assert not set(GOLD_FIELDS) & set(captured)
    assert SENTINEL not in json.dumps(captured, default=str)


# --- setup scripts --------------------------------------------------------------

def test_pro_has_no_agent_setup():
    assert gb._get_instance_setup_commands({"instance_id": "x"}, repo_path="/app", swe_bench_subset="pro") == ""


def test_verified_setup_stops_before_evaluation_steps():
    pytest.importorskip("swebench")
    instance = {
        "instance_id": "django__django-11790", "repo": "django/django", "version": "3.0",
        "base_commit": "b1d6b35e146aea83b171c1b921178bbaae2795ed", "problem_statement": "x",
        "patch": f"diff {SENTINEL}",
        "test_patch": f"diff --git a/tests/{SENTINEL}.py b/tests/{SENTINEL}.py\n--- a/tests/{SENTINEL}.py\n"
                      f"+++ b/tests/{SENTINEL}.py\n@@ -1 +1 @@\n-a\n+{SENTINEL}\n",
        "FAIL_TO_PASS": "[]", "PASS_TO_PASS": "[]",
        "environment_setup_commit": "419a78300f7cd27611196e1e464d50fd0385ff27",
        "hints_text": "", "created_at": "2019",
    }
    script = gb._get_instance_setup_commands(instance)
    if not script:
        pytest.skip("installed swebench cannot build a TestSpec for this instance")
    assert SENTINEL not in script
    for forbidden in ("git apply", "git checkout", "runtests.py"):
        assert forbidden not in script


# --- git history scrub -------------------------------------------------------------

def _git(repo, *args, env=None):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True, env=env).stdout.strip()


@pytest.fixture
def benchmark_like_repo(tmp_path):
    """A repo shaped like a benchmark image: full clone with the fix commit on
    branches, a tag, a remote, a stash and reflog, HEAD detached at the base."""
    env = {**os.environ, "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"}
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main", env=env)
    _git(repo, "config", "user.email", "t@t", env=env)
    _git(repo, "config", "user.name", "t", env=env)
    (repo / "mod.py").write_text("def f(): return 1\n")
    _git(repo, "add", "-A", env=env)
    _git(repo, "commit", "-q", "-m", "old", env=env)
    (repo / "mod.py").write_text("def f(): return 2  # buggy\n")
    _git(repo, "commit", "-q", "-am", "base", env=env)
    base = _git(repo, "rev-parse", "HEAD", env=env)

    (repo / "mod.py").write_text("def f(): return 3  # the fix\n")
    (repo / "test_mod.py").write_text(f"def test_{SENTINEL}(): pass\n")
    _git(repo, "add", "-A", env=env)
    _git(repo, "commit", "-q", "-m", f"fix {SENTINEL}", env=env)
    fix = _git(repo, "rev-parse", "HEAD", env=env)
    _git(repo, "tag", "v-fix", env=env)
    _git(repo, "branch", "feature", env=env)
    _git(repo, "remote", "add", "origin", "https://example.invalid/repo.git", env=env)
    _git(repo, "update-ref", "refs/remotes/origin/main", fix, env=env)
    # Symbolic refs, as a clone leaves them; deleting these by name must not dangle
    _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main", env=env)
    _git(repo, "symbolic-ref", "refs/heads/alias", "refs/heads/feature", env=env)

    _git(repo, "checkout", "-q", "--detach", base, env=env)
    (repo / "scratch.py").write_text("x = 1\n")
    _git(repo, "stash", "push", "-q", "-u", env=env)
    (repo / "setup_artifact.txt").write_text("made by instance setup\n")  # must survive
    return repo, base, fix, env


def _scrub(repo, base, env):
    return subprocess.run(["bash", "-c", gb._get_history_scrub_commands(str(repo), base)],
                          capture_output=True, text=True, env=env)


def test_scrub_removes_the_future(benchmark_like_repo):
    repo, base, fix, env = benchmark_like_repo
    r = _scrub(repo, base, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "SCRUB: ok" in r.stdout

    assert _git(repo, "rev-parse", "HEAD", env=env) == base
    assert _git(repo, "for-each-ref", env=env) == ""
    assert _git(repo, "remote", env=env) == ""
    assert _git(repo, "stash", "list", env=env) == ""
    assert subprocess.run(["git", "-C", str(repo), "cat-file", "-e", fix], env=env).returncode != 0
    everything = _git(repo, "log", "--all", "--reflog", "-p", env=env)
    assert SENTINEL not in everything and "the fix" not in everything
    unreachable = _git(repo, "fsck", "--unreachable", "--no-reflogs", env=env)
    assert unreachable == ""
    # History up to the base and the working tree are untouched
    assert _git(repo, "log", "--format=%s", env=env).splitlines() == ["base", "old"]
    assert (repo / "setup_artifact.txt").exists()
    assert "buggy" in (repo / "mod.py").read_text()


def test_scrub_fails_closed(benchmark_like_repo):
    repo, base, fix, env = benchmark_like_repo
    assert _scrub(repo, "0" * 40, env).returncode != 0         # base not in the repo
    assert _scrub(repo, fix, env).returncode != 0              # HEAD is not the base
    with pytest.raises(ValueError):
        gb._get_history_scrub_commands(str(repo), "HEAD; rm -rf /")


def test_container_is_discarded_when_scrub_fails(monkeypatch):
    started, removed = [], []

    class _Env:
        def __init__(self, instance_id, **kw):
            self.container_id = None

        def start(self):
            self.container_id = "c1"
            started.append("c1")

        def run_command(self, cmd, timeout=None, **kw):
            return (1, "SCRUB: 3 unreachable objects remain", "") if "SCRUB" in cmd else (0, "", "")

    monkeypatch.setattr(docker_env_mod, "DockerEnvironment", _Env)
    monkeypatch.setattr(gb, "_remove_container", lambda cid, role, log: removed.append(cid))
    state = {"instance_id": "i", "base_commit": "abc1234", "instance_setup_script": ""}
    import logging
    assert gb._start_instance_container(state, "reproducer", logging.getLogger("t")) is None
    assert removed == started == ["c1"]



# --- working-tree reset --------------------------------------------------------------

def _reset(repo, env, base=None):
    base = base or _git(repo, "rev-parse", "HEAD", env=env)
    return subprocess.run(["bash", "-c", gb._get_worktree_reset_commands(str(repo), base)], capture_output=True, text=True, env=env)


def test_worktree_reset_removes_image_dirt_but_keeps_ignored(benchmark_like_repo):
    repo, base, fix, env = benchmark_like_repo
    # image-style dirt: a modified tracked file, an untracked file, and an ignored build dir
    (repo / "mod.py").write_text("def f(): return 2  # buggy\n# modified by image build\n")
    (repo / "yarn.lock").write_text("generated\n")
    (repo / ".gitignore").write_text("node_modules/\n")
    _git(repo, "add", ".gitignore", env=env); _git(repo, "commit", "-q", "-m", "ignore", env=env)
    (repo / "node_modules").mkdir(); (repo / "node_modules" / "dep.js").write_text("x")
    assert _git(repo, "status", "--porcelain", env=env) != ""
    head = _git(repo, "rev-parse", "HEAD", env=env)  # the .gitignore commit, one past the fixture's base

    r = _reset(repo, env, base=head)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RESET: ok (3 dirty paths removed, tree = base" in r.stdout
    assert _git(repo, "status", "--porcelain", "--ignore-submodules", env=env) == ""
    assert "modified by image build" not in (repo / "mod.py").read_text()
    assert not (repo / "yarn.lock").exists()
    assert (repo / "node_modules" / "dep.js").exists()      # ignored files survive (deps stay installed)
    assert _git(repo, "rev-parse", "HEAD", env=env) == head  # HEAD untouched
    assert not (repo / "test_mod.py").exists()              # the fix commit's test file never appears


def test_worktree_reset_refuses_a_head_past_the_base(benchmark_like_repo):
    """If an image were checked out at a later commit, the reset must not adopt it."""
    repo, base, fix, env = benchmark_like_repo
    _git(repo, "checkout", "-q", "--detach", fix, env=env)      # simulate a mis-built image
    r = _reset(repo, env, base=base)
    assert r.returncode != 0 and "is not the base commit" in r.stdout
    assert (repo / "test_mod.py").exists()                       # nothing was touched
    with pytest.raises(ValueError):
        gb._get_worktree_reset_commands(str(repo), "HEAD")


def test_container_is_discarded_when_reset_fails(monkeypatch):
    removed = []

    class _Env:
        def __init__(self, instance_id, **kw):
            self.container_id = None

        def start(self):
            self.container_id = "c1"

        def run_command(self, cmd, timeout=None, **kw):
            return (1, "RESET: 2 paths still dirty", "") if "git clean" in cmd else (0, "SCRUB: ok", "")

    monkeypatch.setattr(docker_env_mod, "DockerEnvironment", _Env)
    monkeypatch.setattr(gb, "_remove_container", lambda cid, role, log: removed.append(cid))
    import logging
    assert gb._start_instance_container({"instance_id": "i", "base_commit": "abc1234", "instance_setup_script": ""},
                                        "reproducer", logging.getLogger("t")) is None
    assert removed == ["c1"]


def test_reset_runs_before_setup_and_scrub(monkeypatch):
    order = []

    class _Env:
        def __init__(self, instance_id, **kw):
            self.container_id = None

        def start(self):
            self.container_id = "c1"

        def run_command(self, cmd, timeout=None, **kw):
            order.append("reset" if "git clean" in cmd else "scrub" if "SCRUB" in cmd else "setup")
            return 0, "RESET: ok" if "git clean" in cmd else "SCRUB: ok", ""

    monkeypatch.setattr(docker_env_mod, "DockerEnvironment", _Env)
    import logging
    assert gb._start_instance_container({"instance_id": "i", "base_commit": "abc1234", "instance_setup_script": "pip install -e ."},
                                        "reproducer", logging.getLogger("t")) == "c1"
    assert order == ["reset", "setup", "scrub"]
