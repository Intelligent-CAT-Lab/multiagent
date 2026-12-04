"""RQ3 ablation switches, selected with the ICAT_ABLATION environment variable.

Each variant differs from `default` in exactly one mechanism:

| variant          | Explorer policy | separate Editor/Validator | test source -> Editor | patch -> Validator |
|------------------|-----------------|---------------------------|-----------------------|--------------------|
| default          | adaptive        | yes                       | no                    | no                 |
| always_explore   | always          | yes                       | no                    | no                 |
| never_explore    | never           | yes                       | no                    | no                 |
| merged           | adaptive        | no (one agent does both)  | n/a                   | n/a                |
| test_exposed     | adaptive        | yes                       | yes                   | no                 |
| patch_exposed    | adaptive        | yes                       | no                    | yes                |
| mutual           | adaptive        | yes                       | yes                   | yes                |

`always_explore` is the existing --triage-sequential-always graph (the runner passes that flag);
the other switches are read where the mechanism lives (graph routing, reproducer node, bus
rendering, editor prompt/tools).
"""
from __future__ import annotations

import os
import re

VARIANTS = ("default", "always_explore", "never_explore", "merged", "test_exposed", "patch_exposed", "mutual")
MAX_EXPOSED_CHARS = 20000


def variant() -> str:
    v = os.environ.get("ICAT_ABLATION", "default") or "default"
    if v not in VARIANTS:
        raise ValueError(f"ICAT_ABLATION={v!r}; expected one of {VARIANTS}")
    return v


def never_explore() -> bool:
    return variant() == "never_explore"


def merged() -> bool:
    return variant() == "merged"


def test_source_to_editor() -> bool:
    return variant() in ("test_exposed", "mutual")


def patch_to_validator() -> bool:
    return variant() in ("patch_exposed", "mutual")


def clip(text: str) -> str:
    text = str(text or "")
    return text if len(text) <= MAX_EXPOSED_CHARS else text[:MAX_EXPOSED_CHARS] + f"\n... [clipped, {len(text):,} chars]"


def render_test_source(data) -> str:
    """Validator-generated test source, as shown to the Editor in the test-exposed variants."""
    script = data.get("script", "") if isinstance(data, dict) else str(data)
    return f"(validator-generated test source)\n```\n{clip(script)}\n```"


def render_patch(diff: str) -> str:
    """Candidate patch, as shown to the Validator in the patch-exposed variants."""
    return ("(current candidate patch from the patch editor; you may inspect it while designing or "
            f"refining your tests)\n```diff\n{clip(diff)}\n```")


# --- merged Editor + Validator -------------------------------------------------------------------
# The editor keeps its own prompt; the rules that hand testing to a separate reproducer are
# replaced, and the reproducer's workflow + validation rules (same wording) are appended with the
# hand-off steps (wait for / apply the editor's patch, share verdicts) rewritten for one agent.

_SYSTEM_OLD = ("You run in parallel with a localizer (which may share localization information) and a reproducer "
               "(which can generate reproduction tests and do reproduction/validation by running tests).")
_SYSTEM_NEW = ("You run in parallel with a localizer (which may share localization information). There is no separate "
               "reproducer: you also generate reproduction tests and do reproduction/validation by running tests yourself.")

_EDITOR_REPLACEMENTS = [
    ("- DO NOT RUN TESTS. The reproducer agent handles ALL testing. Your only job is to analyze the bug and edit source code.\n"
     "- CONSENSUS ENDING: The process ends when the reproducer confirms ALL tests pass.",
     "- YOU ALSO VALIDATE. There is no separate reproducer agent: you reproduce the bug with tests, fix it, and validate the fix\n"
     "  by running tests yourself (see VALIDATION WORKFLOW below). Write scratch scripts under /tmp, never inside the repository.\n"
     "- ENDING: The process ends when YOUR test runs confirm the fix works and nothing regressed."),
    (None, "3. When your changes are done, validate them yourself following the VALIDATION WORKFLOW below.\n"
           "4. If validation fails, analyze the failure, revise your fix, and validate again."),
    (None, "**INTER-AGENT COMMUNICATION:**\n"
           "You are running in parallel with the localizer agent. You should check its findings:\n"
           "- Localizer findings (buggy files/functions) tell you relevant information about files and functions.\n"
           "- If you're stuck and need the localizer to re-investigate, call: share_findings(\"re_localize\", \"reason why\")\n"
           "- Do NOT declare DONE until your own test runs confirm your patch passes all tests.\n"),
    ("**When done (after the reproducer confirms all tests pass), respond with:**",
     "**When done (after your own test runs confirm all tests pass), respond with:**"),
]


def merged_system_prompt(system_prompt: str) -> str:
    return system_prompt.replace(_SYSTEM_OLD, _SYSTEM_NEW)


def merged_initial_message(editor_message: str, reproducer_template: str) -> str:
    msg = editor_message
    # rules
    old, new = _EDITOR_REPLACEMENTS[0]
    msg = msg.replace(old, new)
    # steps 3-4 (share patch / wait for validation) -> validate yourself
    msg = re.sub(r"3\. When your changes are done, call share_findings\(\"patch_generated\".*?"
                 r"IMPORTANT: Always use finding_type \"patch_generated\"[^\n]*\n",
                 _EDITOR_REPLACEMENTS[1][1] + "\n", msg, flags=re.S)
    # inter-agent block
    msg = re.sub(r"\*\*INTER-AGENT COMMUNICATION:\*\*.*?(?=\*\*When done)", _EDITOR_REPLACEMENTS[2][1] + "\n", msg, flags=re.S)
    old, new = _EDITOR_REPLACEMENTS[3]
    msg = msg.replace(old, new)
    return msg.rstrip() + "\n\n" + _validation_workflow(reproducer_template)


def _validation_workflow(rep: str) -> str:
    """The reproducer's Workflow + CRITICAL VALIDATION RULES, rewritten for a single agent."""
    start = rep.index("Workflow:")
    end = rep.index("**FILE VIEWING") if "**FILE VIEWING" in rep else len(rep)
    wf = rep[start:end]
    wf = wf.replace("Workflow:", "**VALIDATION WORKFLOW (you are also the validator):**", 1)
    wf = re.sub(r"\n\s*Share: share_findings\(\"bug_confirmed\", \"<details>\"\)", "", wf)
    wf = re.sub(r"3\. Wait for the patch editor's fix[^\n]*\n",
                "3. Implement the fix with your edit tools (source code only).\n", wf)
    wf = re.sub(r"4\. THOROUGHLY validate the patch", "4. THOROUGHLY validate your fix", wf)
    wf = re.sub(r"5\. Share results:.*?(?=\n\s*\*\*CRITICAL VALIDATION RULES)",
                "5. Decide:\n"
                "  - If your fix FIXES the bug AND all regression tests pass AND your reproduction script passes:\n"
                "    respond with DONE (format below) — this ends the process.\n"
                "  - If ANY test fails, ANY error occurs, or the reproduction script still shows the bug,\n"
                "    revise your fix and validate again.\n"
                "  - IMPORTANT: After a validation failure, REFLECT on whether your reproduction script is correct.\n"
                "    Consider whether your test expectations are wrong or incomplete.\n"
                "    Refine your reproduction tests if needed before the next validation cycle.\n"
                "    Don't blindly re-run the same failing tests.\n", wf, flags=re.S)
    wf = wf.replace("Do NOT declare validation_passed", "Do NOT declare DONE")
    wf = wf.replace("When in doubt, report validation_failed with details.", "When in doubt, keep fixing and re-validating.")
    wf = wf.replace("Report validation_failed with which scenarios pass and fail.", "Keep fixing until every scenario passes.")
    wf = wf.replace("A patch that fixes", "A fix that fixes").replace("NOT a valid fix", "NOT a valid fix")
    return wf.rstrip() + "\n"
