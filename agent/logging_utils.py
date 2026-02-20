# agent/logging_utils.py
"""
Enhanced logging utilities for capturing all agent interactions.
Uses LiteLLM for accurate cost tracking (similar to SWE-agent).
"""
import json
import logging
from pathlib import Path
from datetime import datetime
from threading import Lock
from typing import Any, Dict, List, Optional

import litellm


# Default maximum cost per instance in USD
DEFAULT_MAX_COST_PER_INSTANCE = 2.0


# ============================================================================
# Cost Limit Exceptions (similar to SWE-agent)
# ============================================================================

class CostLimitExceededError(Exception):
    """Base exception for cost limit exceeded."""
    pass


class InstanceCostLimitExceededError(CostLimitExceededError):
    """Raised when we exceed the cost limit set for one task instance."""
    def __init__(self, current_cost: float, max_cost: float):
        self.current_cost = current_cost
        self.max_cost = max_cost
        super().__init__(f"Instance cost limit exceeded: ${current_cost:.4f} >= ${max_cost:.2f}")


class TotalCostLimitExceededError(CostLimitExceededError):
    """Raised when we exceed the total cost limit across all instances."""
    def __init__(self, current_cost: float, max_cost: float):
        self.current_cost = current_cost
        self.max_cost = max_cost
        super().__init__(f"Total cost limit exceeded: ${current_cost:.4f} >= ${max_cost:.2f}")


# ============================================================================
# Global Stats (thread-safe, tracks costs across all instances)
# ============================================================================

class GlobalStats:
    """Tracks usage numbers (costs etc.) across all instances."""
    def __init__(self):
        self.total_cost: float = 0.0
        self.total_tokens_sent: int = 0
        self.total_tokens_received: int = 0
        self.total_api_calls: int = 0
        self.last_query_timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_cost": round(self.total_cost, 6),
            "total_tokens_sent": self.total_tokens_sent,
            "total_tokens_received": self.total_tokens_received,
            "total_api_calls": self.total_api_calls,
        }


# Global singleton for tracking costs across all instances
GLOBAL_STATS = GlobalStats()
GLOBAL_STATS_LOCK = Lock()


def get_global_stats() -> Dict[str, Any]:
    """Get current global stats in a thread-safe manner."""
    with GLOBAL_STATS_LOCK:
        return GLOBAL_STATS.to_dict()


def reset_global_stats():
    """Reset global stats (useful for testing)."""
    global GLOBAL_STATS
    with GLOBAL_STATS_LOCK:
        GLOBAL_STATS = GlobalStats()


# ============================================================================
# Instance Stats (tracks costs for a single instance/task)
# ============================================================================

class InstanceStats:
    """Tracks usage numbers for a single instance."""
    def __init__(self):
        self.instance_cost: float = 0.0
        self.tokens_sent: int = 0
        self.tokens_received: int = 0
        self.api_calls: int = 0

    def __add__(self, other: 'InstanceStats') -> 'InstanceStats':
        result = InstanceStats()
        result.instance_cost = self.instance_cost + other.instance_cost
        result.tokens_sent = self.tokens_sent + other.tokens_sent
        result.tokens_received = self.tokens_received + other.tokens_received
        result.api_calls = self.api_calls + other.api_calls
        return result

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instance_cost": round(self.instance_cost, 6),
            "tokens_sent": self.tokens_sent,
            "tokens_received": self.tokens_received,
            "total_tokens": self.tokens_sent + self.tokens_received,
            "api_calls": self.api_calls,
        }


# ============================================================================
# Cost Tracker (uses LiteLLM for accurate cost calculation)
# ============================================================================

class CostTracker:
    """
    Tracks costs for LLM API calls using LiteLLM's cost calculator.
    Similar to SWE-agent's implementation.
    """

    def __init__(
        self,
        max_cost: float = DEFAULT_MAX_COST_PER_INSTANCE,
        total_cost_limit: float = 0.0,  # 0 = no global limit
    ):
        self.max_cost = max_cost
        self.total_cost_limit = total_cost_limit
        self.stats = InstanceStats()
        self.calls: List[Dict[str, Any]] = []
        self.logger = logging.getLogger("CostTracker")

    def add_call_from_response(
        self,
        response: Any,
        model: str,
        metadata: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Add a call and calculate cost from LLM response object.
        Uses LiteLLM's cost calculator for accurate pricing.

        Args:
            response: The LLM response object (from langchain or litellm)
            model: Model name (e.g., "claude-sonnet-4-20250514")
            metadata: Optional metadata about the call

        Returns:
            Dict with cost information
        """
        # Extract token counts from response
        input_tokens = 0
        output_tokens = 0
        cost = 0.0

        # Try to get usage from response (works with langchain responses)
        if hasattr(response, 'usage_metadata'):
            usage = response.usage_metadata
            input_tokens = getattr(usage, 'input_tokens', 0) or usage.get('input_tokens', 0) if isinstance(usage, dict) else 0
            output_tokens = getattr(usage, 'output_tokens', 0) or usage.get('output_tokens', 0) if isinstance(usage, dict) else 0
        elif hasattr(response, 'response_metadata'):
            meta = response.response_metadata
            if isinstance(meta, dict) and 'usage' in meta:
                usage = meta['usage']
                input_tokens = usage.get('input_tokens', 0)
                output_tokens = usage.get('output_tokens', 0)

        # Calculate cost using LiteLLM model info
        litellm_model = model.replace("anthropic:", "")
        try:
            model_info = litellm.get_model_info(litellm_model)
            input_cost_per_token = model_info.get('input_cost_per_token', 3e-06)
            output_cost_per_token = model_info.get('output_cost_per_token', 1.5e-05)
        except Exception:
            # Fallback to Claude Sonnet pricing
            input_cost_per_token = 3e-06  # $3 per 1M tokens
            output_cost_per_token = 1.5e-05  # $15 per 1M tokens

        cost = (input_tokens * input_cost_per_token) + (output_tokens * output_cost_per_token)

        return self._update_stats(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            model=model,
            metadata=metadata
        )

    def add_call(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        metadata: Optional[Dict] = None,
        cost: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Add a call with explicit token counts.
        Uses LiteLLM for cost calculation if cost not provided.

        Args:
            model: Model name
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            metadata: Optional metadata about the call
            cost: Optional pre-calculated cost (if None, will be calculated)

        Returns:
            Dict with cost information
        """
        if cost is None:
            litellm_model = model.replace("anthropic:", "")
            try:
                model_info = litellm.get_model_info(litellm_model)
                input_cost_per_token = model_info.get('input_cost_per_token', 3e-06)
                output_cost_per_token = model_info.get('output_cost_per_token', 1.5e-05)
            except Exception:
                # Fallback to Claude Sonnet pricing
                input_cost_per_token = 3e-06  # $3 per 1M tokens
                output_cost_per_token = 1.5e-05  # $15 per 1M tokens

            cost = (input_tokens * input_cost_per_token) + (output_tokens * output_cost_per_token)

        return self._update_stats(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            model=model,
            metadata=metadata
        )

    def _update_stats(
        self,
        input_tokens: int,
        output_tokens: int,
        cost: float,
        model: str,
        metadata: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Update stats and check limits."""
        # Update global stats (thread-safe)
        with GLOBAL_STATS_LOCK:
            GLOBAL_STATS.total_cost += cost
            GLOBAL_STATS.total_tokens_sent += input_tokens
            GLOBAL_STATS.total_tokens_received += output_tokens
            GLOBAL_STATS.total_api_calls += 1

        # Update instance stats
        self.stats.instance_cost += cost
        self.stats.tokens_sent += input_tokens
        self.stats.tokens_received += output_tokens
        self.stats.api_calls += 1

        # Create call record
        call_record = {
            "timestamp": datetime.now().isoformat(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": round(cost, 6),
            "cumulative_instance_cost": round(self.stats.instance_cost, 6),
            "cumulative_global_cost": round(GLOBAL_STATS.total_cost, 6),
            "metadata": metadata or {}
        }
        self.calls.append(call_record)

        self.logger.debug(
            f"input_tokens={input_tokens:,}, "
            f"output_tokens={output_tokens:,}, "
            f"instance_cost=${self.stats.instance_cost:.4f}, "
            f"call_cost=${cost:.4f}"
        )

        # Check limits (similar to SWE-agent)
        if self.total_cost_limit > 0 and GLOBAL_STATS.total_cost >= self.total_cost_limit:
            raise TotalCostLimitExceededError(GLOBAL_STATS.total_cost, self.total_cost_limit)

        if self.max_cost > 0 and self.stats.instance_cost >= self.max_cost:
            raise InstanceCostLimitExceededError(self.stats.instance_cost, self.max_cost)

        return call_record

    def check_limit(self) -> bool:
        """Check if instance cost limit has been exceeded."""
        return self.max_cost > 0 and self.stats.instance_cost >= self.max_cost

    def get_remaining_budget(self) -> float:
        """Get remaining budget in USD."""
        if self.max_cost <= 0:
            return float('inf')
        return max(0, self.max_cost - self.stats.instance_cost)

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all costs."""
        return {
            "total_calls": self.stats.api_calls,
            "total_input_tokens": self.stats.tokens_sent,
            "total_output_tokens": self.stats.tokens_received,
            "total_tokens": self.stats.tokens_sent + self.stats.tokens_received,
            "total_cost_usd": round(self.stats.instance_cost, 6),
            "max_cost_usd": self.max_cost,
            "remaining_budget_usd": round(self.get_remaining_budget(), 6),
            "limit_exceeded": self.check_limit(),
            "global_stats": get_global_stats(),
            "calls": self.calls
        }

    def get_total_cost(self) -> float:
        """Get total instance cost in USD."""
        return round(self.stats.instance_cost, 6)


# ============================================================================
# Utility Functions
# ============================================================================

def count_tokens(text: str, model: str = "claude-sonnet-4-20250514") -> int:
    """
    Count tokens in text using LiteLLM's token counter.
    """
    if not text:
        return 0

    litellm_model = model.replace("anthropic:", "")
    return litellm.utils.token_counter(text=text, model=litellm_model)


def count_message_tokens(messages: List[Dict], model: str = "claude-sonnet-4-20250514") -> int:
    """
    Count tokens in a list of messages using LiteLLM.
    """
    if not messages:
        return 0

    litellm_model = model.replace("anthropic:", "")
    return litellm.utils.token_counter(messages=messages, model=litellm_model)


# ============================================================================
# Detailed Logger (with LiteLLM cost tracking)
# ============================================================================

class DetailedLogger:
    """
    Logger that captures all interactions including prompts, responses, context, and costs.
    Uses LiteLLM for accurate cost tracking.
    Writes to both .log (human-readable) and .jsonl (machine-readable) files.
    """

    def __init__(
        self,
        agent_name: str,
        instance_id: str,
        log_dir: str = "logs",
        model_name: str = "anthropic:claude-sonnet-4-20250514",
        max_cost: float = DEFAULT_MAX_COST_PER_INSTANCE,
        total_cost_limit: float = 0.0,
    ):
        self.agent_name = agent_name
        self.instance_id = instance_id
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True, parents=True)
        self.model_name = model_name
        self.max_cost = max_cost

        # Create both text and JSON logs
        self.text_log_path = self.log_dir / f"{instance_id}_{agent_name}.log"
        self.json_log_path = self.log_dir / f"{instance_id}_{agent_name}.jsonl"

        # Initialize text logger with dedicated file handler
        self.logger = logging.getLogger(f"{agent_name}.{instance_id}")
        self.logger.setLevel(logging.DEBUG)

        # Remove existing handlers to avoid duplicates
        self.logger.handlers = []

        # Add file handler for this agent's log file
        self.file_handler = logging.FileHandler(self.text_log_path, mode='w')
        self.file_handler.setLevel(logging.DEBUG)
        self.file_handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s"
        ))
        self.logger.addHandler(self.file_handler)

        # Also add console handler for visibility
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        ))
        self.logger.addHandler(console_handler)

        # Prevent propagation to root logger to avoid duplicate logs
        self.logger.propagate = False

        # Interaction counter
        self.interaction_count = 0

        # Cost tracker with LiteLLM support
        self.cost_tracker = CostTracker(
            max_cost=max_cost,
            total_cost_limit=total_cost_limit
        )

    def log_start(self, config: Dict[str, Any]):
        """Log agent startup configuration."""
        self.logger.info(f"{'='*80}")
        self.logger.info(f"[{self.agent_name}] STARTING")
        self.logger.info(f"{'='*80}")
        self.logger.info(f"Instance: {self.instance_id}")
        self.logger.info(f"Model: {self.model_name}")
        self.logger.info(f"Max Cost: ${self.max_cost:.2f}")
        self.logger.info(f"Config: {json.dumps(config, indent=2)}")
        self.logger.info(f"{'='*80}")
        self._write_json_log({
            "type": "agent_start",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "config": config,
            "cost_limits": {
                "max_cost_per_instance": self.max_cost,
            }
        })

    def log_plan(self, plan: str):
        """Log the plan received by this agent."""
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"[{self.agent_name}] PLAN RECEIVED")
        self.logger.info(f"{'='*80}")
        self.logger.info(f"{plan}")
        self.logger.info(f"{'='*80}\n")
        self._write_json_log({
            "type": "plan",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "plan": plan
        })

    def log_context_received(self, source: str, context: Dict[str, Any]):
        """Log context received from another agent."""
        self.logger.info(f"\n{'-'*60}")
        self.logger.info(f"[{self.agent_name}] CONTEXT RECEIVED from {source}")
        self.logger.info(f"{'-'*60}")
        self.logger.info(f"{json.dumps(context, indent=2, default=str)}")
        self.logger.info(f"{'-'*60}\n")
        self._write_json_log({
            "type": "context_received",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "source": source,
            "context": context
        })

    def log_llm_call_from_response(
        self,
        prompt: str,
        response: Any,
        metadata: Optional[Dict] = None
    ):
        """
        Log LLM call using the response object for accurate token/cost tracking.
        This is the preferred method when you have access to the full response.
        """
        self.interaction_count += 1

        # Get model from metadata or use default
        model = (metadata or {}).get("model", self.model_name)

        # Extract response text
        response_text = ""
        if hasattr(response, 'content'):
            response_text = response.content if isinstance(response.content, str) else str(response.content)
        else:
            response_text = str(response)

        # Track cost using response object
        try:
            cost_info = self.cost_tracker.add_call_from_response(
                response=response,
                model=model,
                metadata={"interaction": self.interaction_count, "agent": self.agent_name}
            )
        except (InstanceCostLimitExceededError, TotalCostLimitExceededError):
            # Log the exceeded state but don't re-raise here
            cost_info = {
                "cost": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "limit_exceeded": True
            }

        self._log_llm_interaction(prompt, response_text, cost_info, metadata)

    def log_llm_call(
        self,
        prompt: str,
        response: str,
        metadata: Optional[Dict] = None,
        input_tokens: int = None,
        output_tokens: int = None
    ):
        """
        Log LLM prompt and response with cost tracking.
        Uses LiteLLM for token counting if tokens not provided.
        """
        self.interaction_count += 1

        # Get model from metadata or use default
        model = (metadata or {}).get("model", self.model_name)

        # Count tokens if not provided
        if input_tokens is None:
            input_tokens = count_tokens(prompt, model)
        if output_tokens is None:
            output_tokens = count_tokens(response, model)

        # Track cost
        try:
            cost_info = self.cost_tracker.add_call(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                metadata={"interaction": self.interaction_count, "agent": self.agent_name}
            )
        except (InstanceCostLimitExceededError, TotalCostLimitExceededError):
            cost_info = {
                "cost": 0,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "limit_exceeded": True
            }

        self._log_llm_interaction(prompt, response, cost_info, metadata)

    def _log_llm_interaction(
        self,
        prompt: str,
        response: str,
        cost_info: Dict[str, Any],
        metadata: Optional[Dict] = None
    ):
        """Internal method to log LLM interaction."""
        input_tokens = cost_info.get('input_tokens', 0)
        output_tokens = cost_info.get('output_tokens', 0)
        cost = cost_info.get('cost', 0)

        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"[{self.agent_name}] LLM CALL #{self.interaction_count}")
        self.logger.info(f"{'='*80}")
        self.logger.info(f"PROMPT:")
        self.logger.info(f"{'-'*40}")
        self.logger.info(f"{prompt}")
        self.logger.info(f"{'-'*40}")
        self.logger.info(f"RESPONSE:")
        self.logger.info(f"{'-'*40}")
        self.logger.info(f"{response}")
        self.logger.info(f"{'-'*40}")
        self.logger.info(
            f"COST: ${cost:.6f} "
            f"(in: {input_tokens:,}, out: {output_tokens:,}) "
            f"[total: ${self.cost_tracker.stats.instance_cost:.4f}]"
        )
        self.logger.info(f"{'='*80}\n")

        self._write_json_log({
            "type": "llm_interaction",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "interaction_number": self.interaction_count,
            "prompt": prompt,
            "response": response,
            "metadata": metadata or {},
            "tokens": {
                "input": input_tokens,
                "output": output_tokens,
                "total": input_tokens + output_tokens
            },
            "cost": cost_info
        })

    def log_tool_call(self, tool_name: str, args: Dict[str, Any], result: str):
        """Log tool usage."""
        self.logger.info(f"\n{'-'*60}")
        self.logger.info(f"[{self.agent_name}] TOOL CALL: {tool_name}")
        self.logger.info(f"{'-'*60}")
        self.logger.info(f"Arguments:")
        self.logger.info(f"{json.dumps(args, indent=2)}")
        self.logger.info(f"Result:")
        # Truncate very long results for readability but log full result
        result_preview = result[:2000] + "..." if len(result) > 2000 else result
        self.logger.info(f"{result_preview}")
        self.logger.info(f"{'-'*60}\n")

        self._write_json_log({
            "type": "tool_call",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "tool": tool_name,
            "args": args,
            "result": result
        })

    def log_parsed_plans(self, stage: str, plans: Dict[str, Any]):
        """Log parsed plans from planner."""
        self.logger.info(f"[{self.agent_name}] Parsed plans from {stage}")
        self._write_json_log({
            "type": "parsed_plans",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "stage": stage,
            "plans": plans
        })

    def log_result(self, result: Dict[str, Any]):
        """Log final agent result with cost summary."""
        cost_summary = self.cost_tracker.get_summary()

        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"[{self.agent_name}] COMPLETED")
        self.logger.info(f"{'='*80}")
        self.logger.info(f"RESULT:")
        self.logger.info(f"{json.dumps(result, indent=2, default=str)}")
        self.logger.info(f"{'-'*40}")
        self.logger.info(f"COST SUMMARY:")
        self.logger.info(f"  Total Cost: ${cost_summary['total_cost_usd']:.4f}")
        self.logger.info(
            f"  Total Tokens: {cost_summary['total_tokens']:,} "
            f"(in: {cost_summary['total_input_tokens']:,}, out: {cost_summary['total_output_tokens']:,})"
        )
        self.logger.info(f"  Total LLM Calls: {cost_summary['total_calls']}")
        self.logger.info(f"  Remaining Budget: ${cost_summary['remaining_budget_usd']:.4f}")
        self.logger.info(f"{'='*80}\n")

        self._write_json_log({
            "type": "agent_result",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "result": result,
            "cost_summary": cost_summary
        })

    def get_cost_summary(self) -> Dict[str, Any]:
        """Get the cost summary for this agent."""
        return self.cost_tracker.get_summary()

    def get_instance_stats(self) -> InstanceStats:
        """Get instance stats object."""
        return self.cost_tracker.stats

    def is_cost_limit_exceeded(self) -> bool:
        """Check if the cost limit has been exceeded."""
        return self.cost_tracker.check_limit()

    def get_remaining_budget(self) -> float:
        """Get remaining budget in USD."""
        return self.cost_tracker.get_remaining_budget()

    def should_stop(self) -> bool:
        """Check if the agent should stop due to cost limit."""
        if self.cost_tracker.check_limit():
            self.logger.warning(
                f"[{self.agent_name}] Cost limit exceeded! "
                f"Current: ${self.cost_tracker.stats.instance_cost:.4f}, "
                f"Max: ${self.max_cost:.2f}"
            )
            return True
        return False

    def log_error(self, error: Exception, context: Optional[str] = None):
        """Log errors with context."""
        import traceback
        self.logger.error(f"\n{'!'*80}")
        self.logger.error(f"[{self.agent_name}] ERROR")
        self.logger.error(f"{'!'*80}")
        self.logger.error(f"Error Type: {type(error).__name__}")
        self.logger.error(f"Error Message: {str(error)}")
        if context:
            self.logger.error(f"Context: {context}")
        self.logger.error(f"Traceback:\n{traceback.format_exc()}")
        self.logger.error(f"{'!'*80}\n")

        self._write_json_log({
            "type": "error",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "error": str(error),
            "error_type": type(error).__name__,
            "context": context,
            "traceback": traceback.format_exc()
        })

    def log_step(self, step_num: int, description: str, details: Optional[Dict[str, Any]] = None):
        """Log a step in the agent's execution."""
        self.logger.info(f"\n[{self.agent_name}] Step {step_num}: {description}")
        if details:
            self.logger.info(f"  Details: {json.dumps(details, indent=2, default=str)}")
        self._write_json_log({
            "type": "step",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "step_num": step_num,
            "description": description,
            "details": details
        })

    def log_message(self, level: str, message: str):
        """Log a general message."""
        if level.upper() == "DEBUG":
            self.logger.debug(message)
        elif level.upper() == "WARNING":
            self.logger.warning(message)
        elif level.upper() == "ERROR":
            self.logger.error(message)
        else:
            self.logger.info(message)
        self._write_json_log({
            "type": "message",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "level": level,
            "message": message
        })

    def log_file_operation(self, operation: str, file_path: str, content: Optional[str] = None):
        """Log file read/write operations."""
        self.logger.info(f"\n[{self.agent_name}] FILE {operation.upper()}: {file_path}")
        if content:
            preview = content[:1000] + "..." if len(content) > 1000 else content
            self.logger.debug(f"Content preview:\n{preview}")
        self._write_json_log({
            "type": "file_operation",
            "timestamp": datetime.now().isoformat(),
            "agent": self.agent_name,
            "operation": operation,
            "file_path": file_path,
            "content_length": len(content) if content else 0
        })

    def close(self):
        """Close the file handler."""
        if hasattr(self, 'file_handler') and self.file_handler:
            self.file_handler.close()
            self.logger.removeHandler(self.file_handler)

    def _write_json_log(self, entry: Dict[str, Any]):
        """Write a JSON log entry."""
        with open(self.json_log_path, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")


# ============================================================================
# Result Saver
# ============================================================================

class ResultSaver:
    """
    Saves final results for each instance.
    """

    def __init__(
        self,
        results_dir: str = "results",
        log_dir: str = "logs",
        submission_file: str = "results/submissions.jsonl",
        model_name: str = "PLAgent"
    ):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True, parents=True)
        self.log_dir = Path(log_dir)
        self.submission_file = Path(submission_file)
        self.submission_file.parent.mkdir(exist_ok=True, parents=True)
        self.model_name = model_name

    def _parse_jsonl_log(self, log_path: Path) -> List[Dict[str, Any]]:
        """Parse a JSONL log file and return all entries."""
        if not log_path.exists():
            return []

        entries = []
        with open(log_path, "r") as f:
            for line in f:
                if line.strip():
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return entries

    def _extract_agent_details(self, agent_name: str, instance_id: str) -> Dict[str, Any]:
        """Extract detailed execution information from agent JSONL logs."""
        log_path = self.log_dir / f"{instance_id}_{agent_name}.jsonl"
        entries = self._parse_jsonl_log(log_path)

        details = {
            "llm_interactions": [],
            "tool_calls": [],
            "errors": [],
            "config": {},
            "final_result": {},
            "cost_summary": {}
        }

        for entry in entries:
            entry_type = entry.get("type")

            if entry_type == "agent_start":
                details["config"] = entry.get("config", {})

            elif entry_type == "llm_interaction":
                details["llm_interactions"].append({
                    "interaction_number": entry.get("interaction_number"),
                    "timestamp": entry.get("timestamp"),
                    "prompt": entry.get("prompt"),
                    "response": entry.get("response"),
                    "tokens": entry.get("tokens", {}),
                    "cost": entry.get("cost", {}),
                    "metadata": entry.get("metadata", {})
                })

            elif entry_type == "tool_call":
                details["tool_calls"].append({
                    "tool": entry.get("tool"),
                    "timestamp": entry.get("timestamp"),
                    "args": entry.get("args"),
                    "result": entry.get("result")
                })

            elif entry_type == "error":
                details["errors"].append({
                    "timestamp": entry.get("timestamp"),
                    "error": entry.get("error"),
                    "error_type": entry.get("error_type"),
                    "context": entry.get("context")
                })

            elif entry_type == "agent_result":
                details["final_result"] = entry.get("result", {})
                details["cost_summary"] = entry.get("cost_summary", {})

        return details

    def save_result(
        self,
        instance_id: str,
        instance_data: Dict[str, Any],
        execution_result: Dict[str, Any]
    ):
        """
        Save the complete result for an instance, including all detailed logs.
        """
        # Extract detailed execution logs from JSONL files
        localizer_details = self._extract_agent_details("localizer", instance_id)
        patch_editor_details = self._extract_agent_details("patch_editor", instance_id)

        result = {
            "instance_id": instance_id,
            "timestamp": datetime.now().isoformat(),

            # Original instance data
            "instance": {
                "repo": instance_data.get("repo"),
                "base_commit": instance_data.get("base_commit"),
                "problem_statement": instance_data.get("problem_statement"),
                "test_cmds": instance_data.get("test_cmds", []),
                "gold_patch": instance_data.get("patch"),
            },

            # Plans generated by planner
            "plans": {
                "localizer_plan": execution_result.get("localizer_plan", ""),
                "reproducer_plan": execution_result.get("reproducer_plan", ""),
                "patch_editor_plan": execution_result.get("patch_editor_plan", ""),
            },

            # Execution results with full details
            "execution": {
                "localizer": {
                    "plan": execution_result.get("localizer_plan", ""),
                    "files": execution_result.get("localizer_file", []),
                    "rationale": execution_result.get("localizer_rationale", []),
                    "details": localizer_details,
                },
                "reproducer": {
                    "plan": execution_result.get("reproducer_plan", ""),
                    "status": execution_result.get("reproducer_status", []),
                },
                "patch_editor": {
                    "plan": execution_result.get("patch_editor_plan", ""),
                    "modified_files": execution_result.get("patch_editor_modified_file", []),
                    "patches": execution_result.get("patch_editor_patch", []),
                    "unified_diff": execution_result.get("patch_editor_unified_diff", ""),
                    "details": patch_editor_details,
                },
            },

            # Cost tracking
            "model_stats": get_global_stats(),

            # Summary
            "success": self._determine_success(execution_result),
        }

        # Save to file
        result_file = self.results_dir / f"{instance_id}.json"
        with open(result_file, "w") as f:
            json.dump(result, f, indent=2)

        logging.info(f"Results saved to {result_file}")

        # Also save in SWE-bench submission format
        self._save_submission_entry(instance_id, execution_result)

        return str(result_file)

    def _save_submission_entry(self, instance_id: str, execution_result: Dict[str, Any]):
        """Save a submission entry in SWE-bench JSONL format."""
        unified_diff = execution_result.get("patch_editor_unified_diff", "")

        # Handle both string and list formats
        if isinstance(unified_diff, list):
            unified_diff = "\n".join(d for d in unified_diff if d)

        # Determine exit status
        has_patch = bool(unified_diff and unified_diff.strip())
        exit_status = "submitted" if has_patch else "error"

        submission_entry = {
            "model_name_or_path": self.model_name,
            "instance_id": instance_id,
            "model_patch": unified_diff,
            "exit_status": exit_status
        }

        # Append to JSONL file
        with open(self.submission_file, "a") as f:
            f.write(json.dumps(submission_entry) + "\n")

        logging.info(f"Submission entry appended to {self.submission_file}")

    def _determine_success(self, result: Dict[str, Any]) -> bool:
        """Determine if the execution was successful."""
        patches = result.get("patch_editor_patch", [])
        return any(p and p != "(none)" for p in patches)
