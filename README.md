# iCAT-Agent

[The paper is currently under review and code is being refactored. Thanks for your patience.]

## Roles

- **Issue quality checker**: LLM call to analyze the issue, identify buggy files/functions, and determine if the localizer should run.
- **Explorer Agent**: Explores the codebase to find buggy files, classes, and functions. Skipped when the issue quality confidence is HIGH.
- **Patch Editor Agent**: Reads source code, traces call chains, and generates code fixes. Communicates with the reproducer via MessageBus.
- **Reproducer Agent**: Writes reproduction/regression tests and runs validation, and sends `validation_passed`/`validation_failed` feedback to drive iterative refinement.

## Setup

- Python 3.10
- Linux platform
- Set up:
```
export OPENROUTER_API_KEY=[KEY]   # for openrouter/... models
pip install -r requirements.txt
```

Credentials depend on the `--model` provider: `openrouter/...` reads `OPENROUTER_API_KEY`,
and `openai:...` / `anthropic:...` read their own provider keys.

Docker must be running: agent-generated tests execute inside SWE-bench container images.

Run the mock tests (no containers, no LLM calls) from the repository root:
```
pytest
```

## Directory Structure

```
agent/src/
    main.py                       
    config/prompts.yaml           # agent prompts
    graph/graph_builder.py        # LangGraph graph builder
    agent/
      base_agent.py               
      patch_editor_agent.py       # patch editor
      reproducer_agent.py         # validation agent
      localizer_agent.py          # explorer/localizer
      repo_setup.py               # repo checkout/setup helpers
      docker_env.py               
      tools.py                    # agent tools (view/edit/run/...)
      context_window.py           # prompt-cache strategy
      utils.py                    
    run/
      batch_instances.py          # dataset loading (load_instances)
      common.py                   # prediction/trajectory saving

  tests/  # mock tests       
  ```

## Trajectory Files

Each instance directory in `trajs/` contains:

- `*_summary.json`: Instance metadata and final patch
- `*_patch_editor.json`: Full trajectory of the patch editor agent (tool calls, responses)
- `*_reproducer.json`: Full trajectory of the reproducer agent
- `*_localizer.json`: Full trajectory of the localizer agent (if run)
- `*.pred`: Prediction file with `instance_id`, `model_name_or_path`, `model_patch`

## Usage

```bash
cd agent/src
python main.py \
  --swe-bench pro --split test \
  --instance <instance_id> \
  --model "openrouter/anthropic/claude-sonnet-4.5" \
  --triage-sequential \
  --max-cost 3.0 \
  --last-n-observations 0 --truncate-view \
  --logdir ../../logs_myrun
```

### Key arguments

| Flag | Setting | Meaning |
|------|---------|---------|
| `--swe-bench {verified,pro,}` | `lite` | Dataset subset|
| `--instance ID` | *required* | Instance to run, e.g. `astropy__astropy-13033` |
| `--split {dev,test}` | `test` | Dataset split |
| `--model PROVIDER:MODEL` | `openai:gpt-5-mini` | LLM (e.g. `openrouter/...`, `anthropic:...`) |
| `--max-cost FLOAT` | `3.0` | USD budget per instance |
| `--logdir DIR` | `logs` | Output directory |
| `--triage` | off | One fast LLM triage call, no tool-based planning (fastest) |
| `--triage-sequential` | on | First run issue quality checker, then run localizer first only if localization is unknown |
| `--triage-sequential-always` | off | Always run localizer first, then editor + reproducer |
| `--no-plan` | off | Disable planners; agents explore on their own |
| `--shared-plan` | off | One shared exploration pass, three plan-generation calls |
| `--last-n-observations N` | `0` | Keep only the last N tool observations verbatim (`0` = disabled/no elision) |
| `--truncate-view` | on | Truncate `view_file` at 10K chars (first 5K + last 5K) |

