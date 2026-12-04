"""RQ3 ablation switches (agent/src/agent/ablation.py)."""
import os
import pytest

from agent import ablation
from agent import context_sharing as CS
from agent.prompt_loader import get_raw_prompt


@pytest.fixture
def variant(monkeypatch):
    def _set(v):
        monkeypatch.setenv("ICAT_ABLATION", v)
    return _set


def test_default_and_unknown(variant):
    os.environ.pop("ICAT_ABLATION", None)
    assert ablation.variant() == "default"
    assert not (ablation.merged() or ablation.never_explore() or ablation.test_source_to_editor() or ablation.patch_to_validator())
    variant("bogus")
    with pytest.raises(ValueError):
        ablation.variant()


@pytest.mark.parametrize("v,test_src,patch", [("default", 0, 0), ("test_exposed", 1, 0), ("patch_exposed", 0, 1), ("mutual", 1, 1),
                                              ("merged", 0, 0), ("never_explore", 0, 0), ("always_explore", 0, 0)])
def test_information_flow_matrix(variant, v, test_src, patch):
    variant(v)
    assert ablation.test_source_to_editor() == bool(test_src) and ablation.patch_to_validator() == bool(patch)
    bus = CS.AgentMessageBus()
    bus.post("reproducer", "reproduction_script", {"script": "def test_x():\n    assert f() == 1\n"})
    bus.post("patch_editor", "patch_generated", "diff --git a/src/f.py b/src/f.py\n--- a/src/f.py\n+++ b/src/f.py\n@@ -1 +1 @@\n-x\n+y\n")
    editor_view = bus.read_formatted(exclude_from="patch_editor")
    validator_view = bus.read_formatted(exclude_from="reproducer")
    assert ("assert f() == 1" in editor_view) == bool(test_src)
    assert ("+y" in validator_view) == bool(patch)


def test_route_never_explore(variant):
    from graph.graph_builder import _route_after_triage
    variant("default")
    assert _route_after_triage({"feasibility_status": "MEDIUM"}) == "localize_first"
    assert _route_after_triage({"feasibility_status": "HIGH"}) == "execute"
    variant("never_explore")
    assert _route_after_triage({"feasibility_status": "MEDIUM"}) == "execute"


def test_merged_prompt_hands_validation_to_the_editor():
    ed = get_raw_prompt("patch_editor", "initial_message"); rp = get_raw_prompt("reproducer", "initial_message")
    sp = ablation.merged_system_prompt(get_raw_prompt("patch_editor", "system_prompt"))
    msg = ablation.merged_initial_message(ed, rp)
    assert "DO NOT RUN TESTS" not in msg and "reproducer confirms" not in msg and "wait for validation" not in msg
    assert "YOU ALSO VALIDATE" in msg and "VALIDATION WORKFLOW" in msg and "MATRIX of scenarios" in msg
    assert "CRITICAL VALIDATION RULES" in msg and "Do NOT declare DONE if ANY test failed" in msg
    assert "apply_patch()" not in msg and "share_findings(\"validation_passed\"" not in msg and "patch_generated" not in msg
    assert "There is no separate reproducer" in sp and "a reproducer (which" not in sp


@pytest.mark.parametrize("v,expect", [("default", False), ("test_exposed", True), ("patch_exposed", False), ("mutual", True)])
def test_failed_verdict_carries_test_source_only_when_exposed(variant, v, expect):
    import threading, time
    from agent import tools as T
    variant(v)
    bus = CS.AgentMessageBus()
    bus.post("reproducer", "reproduction_script", {"script": "assert make_work({}) == 'SECRET'"})
    share = T.make_share_findings(bus, agent_name="patch_editor", wait_for_validation=True, docker_env=None)
    threading.Timer(0.5, lambda: bus.post("reproducer", "validation_failed", "KeyError: author_key")).start()
    out = share.invoke({"finding_type": "patch_generated", "data": "diff --git a/x b/x\n"})
    assert "VALIDATION FAILED" in out and ("SECRET" in out) == expect
