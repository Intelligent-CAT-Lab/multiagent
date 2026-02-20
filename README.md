# MultiAgent

Parallel Multi-Agent System for SWE issue repair.


## Installation

```bash
# Install dependencies
pip install langgraph langchain langchain-anthropic

# Set up API keys
export ANTHROPIC_API_KEY="your-api-key"
```

## Usage

### Command Line

```bash
python main.py \
  --jsonl path/to/swebench.jsonl \
  --instance instance-id \
  --model claude-sonnet-4-20250514 \
  --logdir logs
```