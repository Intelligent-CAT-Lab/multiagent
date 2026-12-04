"""Cost-cap fixes: observation clipping, grep caps, per-agent budget shares, the
reproducer-done wait, reproduction handoff (run_reproduction), test-file edit refusal,
test-hunk stripping and best-of-rounds submission."""
import json
import logging
import time

import pytest

from agent import tools as T
from agent import context_sharing as CS
from agent import patch_editor_agent as PE
from agent.utils import DetailedLogger


# --- observation size ------------------------------------------------------------------

def test_clip_observation_keeps_small_and_bounds_large():
    assert T.clip_observation("short") == "short"
    assert T.clip_observation(None) is None
    big = "x" * 100_000
    out = T.clip_observation(big)
    assert len(out) < 19_000 and "observation truncated: 100,000 chars" in out and out.startswith("x" * 100) and out.endswith("x" * 100)


class _GrepDocker:
    repo_path = "/app"
    def __init__(self, stdout): self.stdout = stdout
    def run_command(self, cmd, timeout=None, **kw): return 0, self.stdout, ""
    def path_exists(self, p): return True


def test_grep_content_caps_minified_lines_and_total():
    minified = "\n".join(f"public/x{i}.js:1:" + "a" * 20_000 for i in range(40))  # 800 KB like the NodeBB case
    grep = T.make_grep_content(_GrepDocker(minified))
    out = grep.invoke({"pattern": "dropup"})
    assert len(out) < 21_000
    assert "line truncated, 20,0" in out


# --- per-agent budget share ------------------------------------------------------------------

def test_agent_budget_share_stops_before_the_shared_cap(tmp_path, monkeypatch):
    log = DetailedLogger("localizer", "inst", log_dir=str(tmp_path), max_cost=2.0, agent_max_cost=0.7)
    monkeypatch.setattr(log.cost_tracker, "get_summary", lambda: {"total_cost_usd": 0.69})
    monkeypatch.setattr(log.cost_tracker, "check_limit", lambda: False)
    assert log.should_stop() is False
    monkeypatch.setattr(log.cost_tracker, "get_summary", lambda: {"total_cost_usd": 0.71})
    assert log.should_stop() is True          # own share exhausted although the instance cap is not
    log2 = DetailedLogger("patch_editor", "inst", log_dir=str(tmp_path), max_cost=2.0)   # no share: only the cap
    monkeypatch.setattr(log2.cost_tracker, "get_summary", lambda: {"total_cost_usd": 1.9})
    monkeypatch.setattr(log2.cost_tracker, "check_limit", lambda: False)
    assert log2.should_stop() is False


def test_cost_shares_are_declared():
    from agent.localizer_agent import LocalizerAgent
    from agent.reproducer_agent import ReproducerAgent
    assert LocalizerAgent.COST_SHARE == 0.35 and ReproducerAgent.COST_SHARE == 0.0   # reproducer: no hard share (2026-09-25)
    assert not hasattr(PE.PatchEditorAgent, "COST_SHARE")  # the editor must be able to finish


# --- validator gone ------------------------------------------------------------------------

def test_wait_for_validation_returns_when_reproducer_already_done():
    bus = CS.AgentMessageBus()
    bus.post("reproducer", "reproducer_done", "completed")
    pid = bus.post("patch_editor", "patch_generated", "diff --git a/x b/x")
    t0 = time.time()
    fb = bus.wait_for_validation(timeout=30, after_id=pid, stop_when_reproducer_done=True)
    assert fb["type"] == "reproducer_done" and time.time() - t0 < 2
    # without the flag the old behaviour (wait until timeout) is unchanged
    assert bus.wait_for_validation(timeout=0.2, after_id=pid) is None
    # a real verdict newer than the share still wins
    bus.post("reproducer", "validation_passed", "ok")
    assert bus.wait_for_validation(timeout=5, after_id=pid, stop_when_reproducer_done=True)["type"] == "validation_passed"


def test_share_findings_tells_editor_to_self_verify_when_reproducer_is_gone():
    bus = CS.AgentMessageBus()
    bus.post("reproducer", "reproducer_done", "completed")
    share = T.make_share_findings(bus, agent_name="patch_editor", wait_for_validation=True, docker_env=None)
    out = share.invoke({"finding_type": "patch_generated", "data": "fix"})
    assert "reproducer has finished" in out and "run_reproduction" not in out


# --- reproduction handoff -----------------------------------------------------------------------

class _ReproDocker:
    repo_path = "/app"
    def __init__(self): self.files, self.cmds = {}, []
    def write_file(self, path, content): self.files[path] = content; return True
    def run_command(self, cmd, timeout=None, **kw):
        self.cmds.append(cmd)
        if "icat_reproduction.py" in cmd: return 1, "AssertionError: still broken", ""
        return 0, "3 passed", ""


def test_register_regression_tests_publishes_reproduction_steps():
    bus = CS.AgentMessageBus()
    run, register = T.make_run_regression_tests(_ReproDocker(), instance_id="i", message_bus=bus, available_tests=[])
    register.invoke({"test_commands": ["pytest tests/test_a.py -q", "pytest tests/test_b.py -q"]})
    cmds, script = T.latest_reproduction_steps(bus)
    assert cmds == ["pytest tests/test_a.py -q", "pytest tests/test_b.py -q"] and script is None


def test_run_reproduction_runs_script_and_commands_in_editor_container():
    bus = CS.AgentMessageBus()
    tool = T.make_run_reproduction(_ReproDocker(), bus)
    assert "No reproduction steps" in tool.invoke({})
    bus.post("reproducer", "reproduction_steps", {"commands": ["pytest tests/test_a.py -q"]})
    bus.post("reproducer", "reproduction_script", {"script": "assert False, 'still broken'"})
    docker = _ReproDocker(); tool = T.make_run_reproduction(docker, bus)
    out = tool.invoke({})
    assert docker.files["/tmp/icat_reproduction.py"] == "assert False, 'still broken'"
    assert "1 passed, 1 failed" in out and "[FAIL exit=1]" in out and "[PASS exit=0]" in out
    assert any("pytest tests/test_a.py -q" in c for c in docker.cmds)


def test_bus_rendering_never_dumps_large_payloads():
    bus = CS.AgentMessageBus()
    bus.post("patch_editor", "patch_generated", "diff --git a/src/a.py b/src/a.py\n" + "+x\n" * 50_000)
    bus.post("reproducer", "reproduction_script", {"script": "y" * 15_000})
    bus.post("reproducer", "reproduction_steps", {"commands": ["a", "b"]})
    text = bus.read_formatted()
    assert len(text) < 1_000 and "files: src/a.py" in text and "2 registered test command(s)" in text
    assert "reproduction_steps" in PE.PatchEditorAgent._SKIP_TYPES and "reproduction_script" in PE.PatchEditorAgent._SKIP_TYPES


# --- test files and rounds ---------------------------------------------------------------------------

def test_test_paths_and_hunk_stripping():
    assert PE._is_test_path("tests/unit/misc/test_guiprocess.py") and PE._is_test_path("utils/slice/slice_test.go")
    assert not PE._is_test_path("qutebrowser/misc/guiprocess.py")
    diff = ("diff --git a/qutebrowser/misc/guiprocess.py b/qutebrowser/misc/guiprocess.py\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"
            "diff --git a/tests/unit/misc/test_guiprocess.py b/tests/unit/misc/test_guiprocess.py\n--- a/t\n+++ b/t\n@@ -1 +1 @@\n-c\n+d\n")
    out = PE.strip_test_file_hunks(diff)
    assert "guiprocess.py" in out and "test_guiprocess" not in out and out.count("diff --git") == 1
    assert PE.strip_test_file_hunks("") == "" and PE.strip_test_file_hunks("not a diff") == "not a diff"


def test_choose_best_round():
    rounds = [{"diff": "d1", "verdict": "failed", "failed": 1}, {"diff": "d2", "verdict": "failed", "failed": 5}, {"diff": "d3", "verdict": "failed", "failed": None}]
    assert PE.choose_best_round(rounds) == "d1"                       # fewest failing tests wins over "latest"
    assert PE.choose_best_round(rounds + [{"diff": "d4", "verdict": "passed", "failed": 0}]) == "d4"
    assert PE.choose_best_round([{"diff": "a", "verdict": None, "failed": None}, {"diff": "b", "verdict": None, "failed": None}]) == "b"
    assert PE.choose_best_round([]) is None


def test_record_round_reads_after_phase_failures():
    ed = PE.PatchEditorAgent.__new__(PE.PatchEditorAgent)
    ed._rounds, ed.logger = [], logging.getLogger("t")
    ed.message_bus = CS.AgentMessageBus()
    t0 = time.time() - 1
    ed.message_bus.post("reproducer", "regression_test_results", {"phase": "before", "failed": 9})
    ed.message_bus.post("reproducer", "regression_test_results", {"phase": "after", "failed": 2, "errors": 1})
    ed._record_round("diff", "failed", t0)
    assert ed._rounds == [{"diff": "diff", "verdict": "failed", "failed": 3}]


def test_editor_prompt_mentions_run_reproduction_and_reproducer_expected_changes():
    from agent.prompt_loader import get_raw_prompt
    ed = get_raw_prompt("patch_editor", "initial_message"); rp = get_raw_prompt("reproducer", "initial_message")
    assert "run_reproduction" not in ed   # handoff reverted 2026-09-25
    if "MATRIX of scenarios" in rp and "EXPECTED CHANGES" not in rp:
        return  # prompts.yaml holds the archive-era (Apr-May 2026) prompts for ablations; v2 text lives in prompts_matrix_v2.yaml
    assert "REFUSED" in ed
    assert "EXPECTED CHANGES" in rp and "exact command(s) that reproduce" in rp


def test_cap_exit_only_substitutes_a_round_that_passed():
    """At the cap, an earlier round replaces the current tree only if it PASSED validation;
    a failed earlier round must never displace the (possibly improved) latest tree."""
    import inspect
    src = inspect.getsource(PE.PatchEditorAgent)
    seg = src[src.index("Cost limit exceeded at step"):src.index("keep the cost summary on this exit path too")]
    assert 'r.get("verdict") == "passed"' in seg and "choose_best_round" not in seg


def test_editor_has_no_run_reproduction_tool():
    import inspect
    src = inspect.getsource(PE.PatchEditorAgent._setup_tools)
    assert "run_reproduction" not in src.replace("no run_reproduction tool", "")


# --- pre-existing regression failures ---------------------------------------------------------

class _BaselineDocker:
    """`always_broken` fails identically before and after the patch (e.g. a Qt abort); `regress`
    passes before the patch and fails after it."""
    repo_path = "/app"
    def __init__(self): self.patched = False
    def run_command(self, cmd, timeout=None, **kw):
        if "always_broken" in cmd: return 1, "collecting ...\nFatal Python error: Aborted\nqapp fixture setup took 12 ms", ""
        if "regress" in cmd and self.patched: return 1, "1 failed in 0.3s", ""
        return 0, "3 passed", ""


def test_regression_failures_identical_at_baseline_are_pre_existing():
    bus = CS.AgentMessageBus(); dk = _BaselineDocker()
    run, register = T.make_run_regression_tests(dk, instance_id="i", message_bus=bus, available_tests=[],
                                                patch_applied_fn=lambda: dk.patched)
    register.invoke({"test_commands": ["pytest always_broken.py -q", "pytest regress.py -q"]})
    before = run.invoke({})
    assert "before patch" in before and "Failed: 1" in before and "PRE-EXISTING" not in before
    dk.patched = True
    after = run.invoke({})
    assert "after patch" in after
    assert "[PRE-EXISTING] pytest always_broken.py -q" in after   # same abort as at baseline: not the patch's fault
    assert "[FAILED] pytest regress.py -q" in after                # new failure: still a failure
    assert "Failed: 1 | Pre-existing failures" in after
    post = bus.read(msg_type="regression_test_results")[-1]["data"]
    assert post["phase"] == "after" and post["failed"] == 1 and post["pre_existing"] == 1


def test_regression_tool_without_patch_state_keeps_call_count_phases():
    dk = _BaselineDocker()
    run, register = T.make_run_regression_tests(dk, instance_id="i", available_tests=[])
    register.invoke({"test_commands": ["pytest always_broken.py -q"]})
    assert "before patch" in run.invoke({})
    assert "[PRE-EXISTING] pytest always_broken.py -q" in run.invoke({})   # second call = after, same failure
