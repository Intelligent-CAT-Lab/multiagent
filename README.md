# iCAT-Agent

[The paper is currently under review and code is being refactored, but the overall implementation remains the same. Thanks for your patience.]

iCAT-Agent is a multi-agent system for resolving GitHub issues (SWE-bench style). Instead of one agent
that accumulates an ever-growing context, it splits the work across agents with separate contexts that
exchange **short, typed findings** (localized files, a confirmed bug, a candidate patch, a validation verdict).

> The paper is under review and the code is being refactored. Interfaces may still change.

## How it works

```
                 ┌──────────────────────────┐
  issue ───────▶ │  Issue Quality Checker   │  one LLM call: is the issue specific enough
                 └────────────┬─────────────┘  to locate the bug directly?
                              │ low confidence           │ high confidence
                              ▼                          │
                 ┌──────────────────────────┐            │
                 │        Explorer          │            │
                 │  finds buggy files /     │            │
                 │  classes / functions     │            │
                 └────────────┬─────────────┘            │
                              ▼                          ▼
        ┌──────────────────────────┐   typed findings   ┌──────────────────────────┐
        │      Patch Editor        │ ◀────────────────▶ │        Validator         │
        │ reads code, traces call  │  (message bus)     │ reproduces the bug, runs │
        │ chains, writes the fix   │                    │ regression tests, judges │
        └──────────────────────────┘                    │ each candidate patch     │
                                                        └──────────────────────────┘
```

| Agent | File | Role |
|---|---|---|
| Issue Quality Checker | `graph/graph_builder.py` (`triage_node`) | Reads the issue and decides whether the bug location is clear. If it is, the Explorer is skipped. |
| Explorer | `agent/localizer_agent.py` | Explores the repository and reports the buggy files and functions. |
| Patch Editor | `agent/patch_editor_agent.py` | Writes the fix, submits it as a candidate patch, and revises it on feedback. |
| Validator | `agent/reproducer_agent.py` | Writes a reproduction test before the patch exists, registers relevant existing tests, then applies each candidate patch and reports `validation_passed` / `validation_failed` with the evidence. |

Agents never read each other's histories. They communicate through a message bus
(`agent/context_sharing.py`) with the `share_findings` / `check_findings` tools, posting typed messages such
as `localized_files`, `bug_confirmed`, `patch_generated` and `validation_passed` / `validation_failed`. The
Editor–Validator loop repeats until the Validator accepts a patch or the budget runs out.

By default, the agents also get **spec context** (`--spec-context`): the symbols named in the issue's
requirements/interface are resolved at the base commit, together with existing tests that reach the
suspected code.

## Setup

Requirements: Linux, Python 3.10, and a running Docker daemon. The agents work inside the benchmark's
container images (`jefzda/sweap-images:<tag>` for SWE-bench Pro), which are pulled on first use. Pulling many
images in a short time can hit Docker Hub's anonymous rate limit, so log in with `docker login` for batch runs.

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=...        # for openrouter/... models
# or OPENAI_API_KEY / ANTHROPIC_API_KEY for openai:... / anthropic:... models
```

The SWE-bench Pro instances are read from the public Hugging Face dataset `ScaleAI/SWE-bench_Pro`
(a pinned revision, downloaded once and cached by `huggingface_hub`); no token is needed.

Run the mock tests (no containers, no LLM calls) from the repository root:

```bash
pytest
```

## Running

Run one SWE-bench Pro instance:

```bash
python agent/src/main.py \
  --swe-bench pro --split test \
  --instance <instance_id> \
  --model openrouter/anthropic/claude-sonnet-4.5 \
  --logdir logs_myrun
```

`main.py` can be started from any directory; paths such as `--logdir` are relative to the current directory.
Instance IDs are the `instance_id` column of the dataset, e.g.
`instance_gravitational__teleport-0cb341c926713bdfcbb490c69659a9b101df99eb`.

With the defaults, it runs in triage-sequential mode with spec context, a $2 budget, step caps of 200 and
truncated file views.

To run a batch, call `main.py` once per instance, for example over a file with one instance ID per line:

```bash
xargs -P 4 -I{} python agent/src/main.py --instance {} \
  --model openrouter/anthropic/claude-sonnet-4.5 --logdir logs_myrun < instance_ids.txt
```

Each instance gets its own container, so the parallelism is limited by CPU, memory and disk.

> The dataset loader in `run/batch_instances.py` currently implements **SWE-bench Pro only**; the
> SWE-bench Verified results above were produced with the previous harness.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--swe-bench` | `pro` | Benchmark subset (only `pro` is implemented by the loader) |
| `--instance ID` | *required* | Instance to run |
| `--split {dev,test}` | `test` | Dataset split |
| `--model` | `openai:gpt-5-mini` | LLM for all agents: `openrouter/...`, `openai:...` or `anthropic:...` |
| `--localizer-model`, `--reproducer-model` | same as `--model` | Use a different model for the Explorer or the Validator |
| `--max-cost USD` | `2.0` | Budget per instance |
| `--logdir DIR` | `logs` | Output directory |
| `--triage-sequential` / `--no-triage-sequential` | on | Issue Quality Checker first; run the Explorer only if the bug location is unclear |
| `--triage-sequential-always` | off | Always run the Explorer before the Editor and Validator |
| `--triage` | off | A single triage LLM call, no Explorer |
| `--no-plan` | off | No planning step; agents explore on their own |
| `--shared-plan` | off | One shared exploration pass that produces all three plans |
| `--spec-context` / `--no-spec-context` | on | Give the agents the resolved requirement symbols and related tests |
| `--reproducer-max-steps N` | `200` | Step cap for the Validator |
| `--localizer-max-steps N` | `200` | Step cap for the Explorer |
| `--reproducer-prepatch-nudges 10,14,18` | off | Validator steps at which to force the baseline hand-off if no `bug_confirmed` has been shared yet |
| `--last-n-observations N` | `0` (off) | Keep only the last N tool outputs verbatim. Breaks prompt caching, so it usually costs more |
| `--truncate-view` / `--no-truncate-view` | on | Truncate `view_file` output to the first and last 5K characters |

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | — | Credentials for the chosen `--model` provider |
| `ICAT_INCLUDE_SPEC` | `1` | `0` gives the agents the issue text only, without the dataset's Requirements / Interface sections |
| `ICAT_SPEC_FORMAT` | — | `archive` renders those sections as bare headings, as in the earlier runs |
| `ICAT_REASONING_EFFORT` | `high` | Reasoning effort sent to OpenAI GPT-5.x models through OpenRouter; `default` sends nothing |
| `ICAT_ABLATION` | `default` | Ablation variant: `always_explore`, `never_explore`, `merged`, `test_exposed`, `patch_exposed`, `mutual` (see `agent/ablation.py`) |

## Output

Each instance writes to `<logdir>/<instance_id>/`:

| File | Content |
|---|---|
| `<id>.pred` | Final prediction: `instance_id`, `model_name_or_path`, `model_patch` |
| `<id>_summary.json` | Headline results, the final patch, and the Validator's reproduction script and result |
| `<id>_patch_editor.json` | Patch Editor trajectory: tool calls, responses, LLM costs |
| `<id>_reproducer.json` | Validator trajectory |
| `<id>_localizer.json` | Explorer trajectory (only if the Explorer ran) |
| `<id>_shared_context.json` | Messages exchanged on the message bus |
| `<id>.traj` | Snapshot of the final graph state |
| `<id>.log`, `<id>_*.log` | Run logs |

## Evaluation

Predictions are scored with the official harness of each benchmark: the
[SWE-bench Pro harness](https://github.com/scaleapi/SWE-bench_Pro-os) for Pro, and
[SWE-bench](https://github.com/SWE-bench/SWE-bench) for Verified. Convert each `.pred` file into the
harness's patch format (`instance_id`, `patch`).

The per-instance cost of a run is the sum of the `llm_interaction` costs in its trajectory files.

## Repository layout

```
agent/src/
  main.py                      entry point (one instance per run)
  config/prompts.yaml          agent prompts
  graph/graph_builder.py       LangGraph workflow, Issue Quality Checker, container setup
  agent/
    localizer_agent.py         Explorer
    patch_editor_agent.py      Patch Editor
    reproducer_agent.py        Validator
    base_agent.py              shared agent loop
    context_sharing.py         message bus and shared context
    context_window.py          prompt-cache strategy
    spec_symbols.py            spec context: requirement/interface symbols
    related_tests.py           spec context: existing tests reaching the suspected code
    ablation.py                ablation switches (ICAT_ABLATION)
    tools.py                   agent tools (view, search, edit, run, share/check findings, regression tests)
    docker_env.py              container execution
    treesitter_outline.py      code outlines (Python, JS/TS, Go, Java)
  run/
    batch_instances.py         dataset loading
    common.py                  writing predictions, trajectories, summaries
tests/                         mock tests (pytest)
analysis_figures/              scripts, inputs and case studies for the paper's figures
scripts/                       dataset analysis scripts (language, difficulty)
logs_cc_sonnet/results.csv     Claude Code baseline results on SWE-bench Pro
```
