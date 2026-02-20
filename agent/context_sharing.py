# agent/context_sharing.py
"""
Context sharing utilities for parallel agents.
Allows agents to read and share information with each other via JSON files.
Includes AgentMessageBus for real-time inter-agent communication.
"""
from __future__ import annotations
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging
import threading


class AgentMessageBus:
    """
    Thread-safe message bus for real-time communication between parallel agents.

    Agents can post messages (findings, patches, test results) and read messages
    from other agents. Supports blocking wait for specific message types.

    Message types:
      - localized_files: Localizer found buggy files
      - localized_functions: Localizer found buggy functions
      - test_info: Reproducer found test files and failure info
      - bug_confirmed: Reproducer confirmed the bug exists
      - patch_generated: Patch editor generated a patch diff
      - test_results: Reproducer tested a patch (pass/fail)
    """

    def __init__(self):
        self._messages: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._patch_ready = threading.Event()
        self._test_results_ready = threading.Event()
        self.logger = logging.getLogger("AgentMessageBus")

    def post(self, from_agent: str, msg_type: str, data: Any) -> None:
        """Post a message visible to all agents."""
        with self._lock:
            msg = {
                "from": from_agent,
                "type": msg_type,
                "data": data,
                "time": time.time(),
            }
            self._messages.append(msg)
            self.logger.info(
                f"[MessageBus] {from_agent} posted '{msg_type}': "
                f"{str(data)[:200]}"
            )

        # Signal waiting agents
        if msg_type == "patch_generated":
            self._patch_ready.set()
        elif msg_type == "test_results":
            self._test_results_ready.set()

    def read(
        self,
        since: Optional[float] = None,
        msg_type: Optional[str] = None,
        exclude_from: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Read messages, optionally filtered by time, type, or sender."""
        with self._lock:
            msgs = []
            for m in self._messages:
                if since is not None and m["time"] <= since:
                    continue
                if msg_type is not None and m["type"] != msg_type:
                    continue
                if exclude_from is not None and m["from"] == exclude_from:
                    continue
                msgs.append(m)
            return msgs

    def read_formatted(
        self,
        since: Optional[float] = None,
        exclude_from: Optional[str] = None,
    ) -> str:
        """Read messages and format them as a human-readable string."""
        msgs = self.read(since=since, exclude_from=exclude_from)
        if not msgs:
            return ""
        lines = []
        for m in msgs:
            data_str = str(m["data"])
            if len(data_str) > 500:
                data_str = data_str[:500] + "..."
            lines.append(f"[{m['from']}] {m['type']}: {data_str}")
        return "\n".join(lines)

    def wait_for_patch(self, timeout: float = 300) -> bool:
        """Block until a patch_generated message arrives. Returns True if received."""
        return self._patch_ready.wait(timeout=timeout)

    def wait_for_test_results(self, timeout: float = 300) -> bool:
        """Block until a test_results message arrives. Returns True if received."""
        # Reset the event first so we wait for NEW results
        self._test_results_ready.clear()
        return self._test_results_ready.wait(timeout=timeout)

    def get_latest(self, msg_type: str) -> Optional[Dict[str, Any]]:
        """Get the most recent message of a given type."""
        with self._lock:
            for m in reversed(self._messages):
                if m["type"] == msg_type:
                    return m
            return None

    def has_messages(self, msg_type: Optional[str] = None) -> bool:
        """Check if there are any messages (optionally of a specific type)."""
        with self._lock:
            if msg_type is None:
                return len(self._messages) > 0
            return any(m["type"] == msg_type for m in self._messages)


class SharedContextManager:
    """
    JSON-based shared context manager for inter-agent communication.

    Each agent can save and load context from a shared JSON file.
    The context includes:
    - Localizer: top candidates of buggy files/functions, call chains
    - Reproducer: reproduction test and regression test info/results
    - Patch Editor: which file/function/lines are modified

    Thread-safe for concurrent agent access.
    """

    _lock = threading.RLock()
    _instances: Dict[str, 'SharedContextManager'] = {}

    @classmethod
    def get_instance(cls, instance_id: str, log_dir: str = "logs") -> 'SharedContextManager':
        """Get or create a SharedContextManager for an instance."""
        with cls._lock:
            key = f"{instance_id}:{log_dir}"
            if key not in cls._instances:
                cls._instances[key] = cls(instance_id, log_dir)
            return cls._instances[key]

    def __init__(self, instance_id: str, log_dir: str = "logs"):
        self.instance_id = instance_id
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.context_file = self.log_dir / f"{instance_id}_shared_context.json"
        self.logger = logging.getLogger(f"SharedContext.{instance_id}")

        # Initialize empty context if file doesn't exist
        if not self.context_file.exists():
            self._save_context(self._create_empty_context())

    def _create_empty_context(self) -> Dict[str, Any]:
        """Create an empty context structure."""
        return {
            "instance_id": self.instance_id,
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),

            # Localizer context
            "localizer": {
                "status": "not_started",  # not_started, in_progress, completed
                "top_candidates": [],  # List of {file, function, confidence, rationale}
                "call_chains": [],  # List of call chain analysis
                "explored_files": [],
                "findings": ""
            },

            # Reproducer context
            "reproducer": {
                "status": "not_started",
                "reproduction_script": None,
                "reproduction_result": None,  # pass, fail, error
                "reproduction_output": None,
                "regression_tests": {
                    "available_tests": [],  # Tests from regression_tests/tests.json
                    "tests_before_patch": [],  # Results before patch
                    "tests_after_patch": [],  # Results after patch
                },
                "expected_behavior": None,
                "actual_behavior": None
            },

            # Patch Editor context
            "patch_editor": {
                "status": "not_started",
                "modified_files": [],  # List of {file, function, lines, change_type}
                "patches": [],  # List of patch descriptions
                "unified_diff": None,
                "attempts": []  # List of edit attempts
            },

            # Communication log between agents
            "communication": [],  # List of {from_agent, to_agent, message, timestamp}

            # Trajectory steps (for debugging and analysis)
            "trajectory": []  # List of {agent, action, result, timestamp}
        }

    def _load_context(self) -> Dict[str, Any]:
        """Load context from JSON file."""
        with self._lock:
            if self.context_file.exists():
                try:
                    with open(self.context_file, 'r') as f:
                        return json.load(f)
                except json.JSONDecodeError:
                    self.logger.warning(f"Failed to load context, creating new one")
                    return self._create_empty_context()
            return self._create_empty_context()

    def _save_context(self, context: Dict[str, Any]):
        """Save context to JSON file."""
        with self._lock:
            context["last_updated"] = datetime.now().isoformat()
            with open(self.context_file, 'w') as f:
                json.dump(context, f, indent=2)

    # ========== Localizer Methods ==========

    def update_localizer_status(self, status: str):
        """Update localizer status."""
        context = self._load_context()
        context["localizer"]["status"] = status
        self._save_context(context)
        self.logger.info(f"[Localizer] Status updated to: {status}")

    def add_localizer_candidate(self, file: str, function: str = None,
                                 confidence: float = 0.0, rationale: str = ""):
        """Add a candidate buggy location from localizer."""
        context = self._load_context()
        candidate = {
            "file": file,
            "function": function,
            "confidence": confidence,
            "rationale": rationale,
            "timestamp": datetime.now().isoformat()
        }
        context["localizer"]["top_candidates"].append(candidate)
        self._save_context(context)
        self.logger.info(f"[Localizer] Added candidate: {file}:{function}")

    def add_localizer_call_chain(self, call_chain: List[str], description: str = ""):
        """Add a call chain analysis from localizer."""
        context = self._load_context()
        context["localizer"]["call_chains"].append({
            "chain": call_chain,
            "description": description,
            "timestamp": datetime.now().isoformat()
        })
        self._save_context(context)
        self.logger.info(f"[Localizer] Added call chain: {' -> '.join(call_chain)}")

    def set_localizer_findings(self, findings: str):
        """Set the final findings summary from localizer."""
        context = self._load_context()
        context["localizer"]["findings"] = findings
        context["localizer"]["status"] = "completed"
        self._save_context(context)
        self.logger.info(f"[Localizer] Findings saved")

    # ========== Reproducer Methods ==========

    def update_reproducer_status(self, status: str):
        """Update reproducer status."""
        context = self._load_context()
        context["reproducer"]["status"] = status
        self._save_context(context)
        self.logger.info(f"[Reproducer] Status updated to: {status}")

    def set_reproduction_script(self, script: str, expected: str = None, actual: str = None):
        """Set the reproduction script and expected behavior."""
        context = self._load_context()
        context["reproducer"]["reproduction_script"] = script
        context["reproducer"]["expected_behavior"] = expected
        context["reproducer"]["actual_behavior"] = actual
        self._save_context(context)
        self.logger.info(f"[Reproducer] Reproduction script saved")

    def set_reproduction_result(self, result: str, output: str = None):
        """Set the reproduction test result."""
        context = self._load_context()
        context["reproducer"]["reproduction_result"] = result
        context["reproducer"]["reproduction_output"] = output
        self._save_context(context)
        self.logger.info(f"[Reproducer] Reproduction result: {result}")

    def set_available_regression_tests(self, tests: List[str]):
        """Set available regression tests from tests.json."""
        context = self._load_context()
        context["reproducer"]["regression_tests"]["available_tests"] = tests
        self._save_context(context)
        self.logger.info(f"[Reproducer] {len(tests)} regression tests available")

    def add_regression_test_result(self, phase: str, test: str, result: str, output: str = ""):
        """Add a regression test result (before or after patch)."""
        context = self._load_context()
        key = f"tests_{phase}_patch"
        if key in context["reproducer"]["regression_tests"]:
            context["reproducer"]["regression_tests"][key].append({
                "test": test,
                "result": result,
                "output": output,
                "timestamp": datetime.now().isoformat()
            })
            self._save_context(context)
            self.logger.info(f"[Reproducer] Regression test {phase} patch: {test} -> {result}")

    # ========== Patch Editor Methods ==========

    def update_patch_editor_status(self, status: str):
        """Update patch editor status."""
        context = self._load_context()
        context["patch_editor"]["status"] = status
        self._save_context(context)
        self.logger.info(f"[PatchEditor] Status updated to: {status}")

    def add_modified_file(self, file: str, function: str = None,
                          lines: str = None, change_type: str = "modified"):
        """Track a file modification from patch editor."""
        context = self._load_context()
        context["patch_editor"]["modified_files"].append({
            "file": file,
            "function": function,
            "lines": lines,
            "change_type": change_type,
            "timestamp": datetime.now().isoformat()
        })
        self._save_context(context)
        self.logger.info(f"[PatchEditor] Modified: {file}:{function}")

    def add_patch_attempt(self, file: str, before: str, after: str, success: bool):
        """Track a patch editing attempt."""
        context = self._load_context()
        context["patch_editor"]["attempts"].append({
            "file": file,
            "before": before[:500] if before else None,  # Truncate for storage
            "after": after[:500] if after else None,
            "success": success,
            "timestamp": datetime.now().isoformat()
        })
        self._save_context(context)
        self.logger.info(f"[PatchEditor] Attempt on {file}: {'success' if success else 'failed'}")

    def set_unified_diff(self, diff: str):
        """Set the final unified diff."""
        context = self._load_context()
        context["patch_editor"]["unified_diff"] = diff
        context["patch_editor"]["status"] = "completed"
        self._save_context(context)
        self.logger.info(f"[PatchEditor] Unified diff saved ({len(diff)} bytes)")

    # ========== Communication Methods ==========

    def send_message(self, from_agent: str, to_agent: str, message: str):
        """Send a message from one agent to another."""
        context = self._load_context()
        context["communication"].append({
            "from": from_agent,
            "to": to_agent,
            "message": message,
            "timestamp": datetime.now().isoformat()
        })
        self._save_context(context)
        self.logger.info(f"[Comm] {from_agent} -> {to_agent}: {message[:100]}...")

    def get_messages_for(self, agent: str) -> List[Dict[str, Any]]:
        """Get all messages sent to an agent."""
        context = self._load_context()
        return [m for m in context["communication"] if m["to"] == agent or m["to"] == "all"]

    def ask_agent(self, from_agent: str, to_agent: str, question: str) -> Dict[str, Any]:
        """Ask another agent a question (check their context)."""
        context = self._load_context()

        # Log the query
        self.send_message(from_agent, to_agent, f"QUERY: {question}")

        # Return relevant context based on the target agent
        if to_agent == "localizer":
            return context["localizer"]
        elif to_agent == "reproducer":
            return context["reproducer"]
        elif to_agent == "patch_editor":
            return context["patch_editor"]
        else:
            return {"error": f"Unknown agent: {to_agent}"}

    def has_agent_looked_at_file(self, file_path: str) -> Dict[str, Any]:
        """Check if any agent has already looked at a file."""
        context = self._load_context()
        result = {
            "file": file_path,
            "localizer_explored": file_path in context["localizer"].get("explored_files", []),
            "localizer_candidates": [c for c in context["localizer"]["top_candidates"]
                                     if c["file"] == file_path],
            "patch_editor_modified": any(m["file"] == file_path
                                         for m in context["patch_editor"]["modified_files"])
        }
        return result

    # ========== Trajectory Tracking ==========

    def add_trajectory_step(self, agent: str, action: str, result: str, metadata: Dict = None):
        """Add a trajectory step for debugging and analysis."""
        context = self._load_context()
        context["trajectory"].append({
            "agent": agent,
            "action": action,
            "result": result[:1000] if result else None,  # Truncate long results
            "metadata": metadata or {},
            "timestamp": datetime.now().isoformat()
        })
        self._save_context(context)

    # ========== Query Methods ==========

    def get_full_context(self) -> Dict[str, Any]:
        """Get the full shared context."""
        return self._load_context()

    def get_localizer_context(self) -> Dict[str, Any]:
        """Get localizer context."""
        return self._load_context()["localizer"]

    def get_reproducer_context(self) -> Dict[str, Any]:
        """Get reproducer context."""
        return self._load_context()["reproducer"]

    def get_patch_editor_context(self) -> Dict[str, Any]:
        """Get patch editor context."""
        return self._load_context()["patch_editor"]

    def get_context_summary(self) -> str:
        """Get a summary of the shared context for agent prompts."""
        context = self._load_context()

        summary_parts = []

        # Localizer summary
        loc = context["localizer"]
        if loc["status"] != "not_started":
            summary_parts.append(f"=== Localizer ({loc['status']}) ===")
            if loc["top_candidates"]:
                candidates = [f"  - {c['file']}:{c.get('function', 'N/A')} (conf: {c['confidence']})"
                             for c in loc["top_candidates"][:5]]
                summary_parts.append("Top candidates:\n" + "\n".join(candidates))
            if loc["findings"]:
                summary_parts.append(f"Findings: {loc['findings'][:500]}")

        # Reproducer summary
        rep = context["reproducer"]
        if rep["status"] != "not_started":
            summary_parts.append(f"\n=== Reproducer ({rep['status']}) ===")
            if rep["reproduction_result"]:
                summary_parts.append(f"Reproduction: {rep['reproduction_result']}")
            reg_tests = rep["regression_tests"]
            if reg_tests["available_tests"]:
                summary_parts.append(f"Available regression tests: {len(reg_tests['available_tests'])}")

        # Patch Editor summary
        pe = context["patch_editor"]
        if pe["status"] != "not_started":
            summary_parts.append(f"\n=== Patch Editor ({pe['status']}) ===")
            if pe["modified_files"]:
                files = [f"  - {m['file']}" for m in pe["modified_files"]]
                summary_parts.append("Modified files:\n" + "\n".join(files))

        return "\n".join(summary_parts) if summary_parts else "No context available yet."


class AgentContext:
    """
    Shared context object that agents can use to communicate.
    This is passed through the graph state.
    """

    @staticmethod
    def get_localizer_context(state: Dict[str, Any]) -> str:
        """
        Extract localizer context from state for use by other agents.

        Returns:
            Formatted string with localizer findings.
        """
        files = state.get("localizer_file", [])
        rationale = state.get("localizer_rationale", [])

        if not files or not any(files):
            return ""

        context = "\n--- Localizer Context ---\n"
        for i, (file, rat) in enumerate(zip(files, rationale), 1):
            if file and file != "(not found)":
                context += f"{i}. File: {file}\n"
                if rat:
                    context += f"   Rationale: {rat}\n"

        return context

    @staticmethod
    def get_reproducer_context(state: Dict[str, Any]) -> str:
        """
        Extract reproducer context from state for use by other agents.

        Returns:
            Formatted string with reproducer findings.
        """
        statuses = state.get("reproducer_status", [])

        if not statuses:
            return ""

        context = "\n--- Reproducer Context ---\n"
        for i, status in enumerate(statuses, 1):
            context += f"{i}. Test status: {status}\n"

        return context

    @staticmethod
    def get_patch_editor_context(state: Dict[str, Any]) -> str:
        """
        Extract patch editor context from state for use by other agents.

        Returns:
            Formatted string with patch editor findings.
        """
        modified = state.get("patch_editor_modified_file", [])
        patches = state.get("patch_editor_patch", [])

        if not modified or not any(modified):
            return ""

        context = "\n--- Patch Editor Context ---\n"
        for i, (mod, patch) in enumerate(zip(modified, patches), 1):
            if mod and mod != "(none)":
                context += f"{i}. Modified: {mod}\n"
                if patch and patch != "(none)":
                    context += f"   Patch: {patch}...\n"

        return context

    @staticmethod
    def get_all_context(state: Dict[str, Any]) -> str:
        """
        Get all available context from other agents.

        Returns:
            Formatted string with all agent contexts.
        """
        contexts = []

        localizer = AgentContext.get_localizer_context(state)
        if localizer:
            contexts.append(localizer)

        reproducer = AgentContext.get_reproducer_context(state)
        if reproducer:
            contexts.append(reproducer)

        patch_editor = AgentContext.get_patch_editor_context(state)
        if patch_editor:
            contexts.append(patch_editor)

        if not contexts:
            return ""

        return "\n".join(contexts)

    @staticmethod
    def should_use_context(state: Dict[str, Any], agent_name: str) -> bool:
        """
        Determine if an agent should use context from other agents.
        This allows for adaptive behavior based on what other agents have found.

        Args:
            state: The current graph state
            agent_name: Name of the agent checking for context

        Returns:
            True if context is available and should be used
        """
        if agent_name == "patch_editor":
            # Patch editor should always try to use context from localizer and reproducer
            return (
                bool(state.get("localizer_file")) or
                bool(state.get("reproducer_status"))
            )
        elif agent_name == "localizer":
            # Localizer could use reproducer context if available
            return bool(state.get("reproducer_status"))
        elif agent_name == "reproducer":
            # Reproducer could use localizer context to focus testing
            return bool(state.get("localizer_file"))

        return False


class FileCoordinator:
    """
    Coordinates file access between parallel agents to avoid redundant work.
    Provides real-time communication about which files agents are working on.
    """

    def __init__(self):
        self.file_registry = {}  # file_path -> {"agent": str, "status": str, "findings": str}
        self.log = logging.getLogger("FileCoordinator")

    def announce_file_access(self, agent_name: str, file_path: str, status: str = "inspecting"):
        """
        Announce that an agent is accessing a file.

        Args:
            agent_name: Name of the agent
            file_path: Path to the file being accessed
            status: Status of access (inspecting, modifying, completed)
        """
        if file_path in self.file_registry:
            existing = self.file_registry[file_path]
            self.log.info(
                f"[FileCoordinator] {agent_name} wants to access '{file_path}', "
                f"but {existing['agent']} is already {existing['status']} it"
            )
            return {
                "already_accessed": True,
                "by_agent": existing['agent'],
                "status": existing['status'],
                "findings": existing.get('findings', 'No findings yet')
            }
        else:
            self.file_registry[file_path] = {
                "agent": agent_name,
                "status": status,
                "findings": ""
            }
            self.log.info(f"[FileCoordinator] {agent_name} started {status} '{file_path}'")
            return {"already_accessed": False}

    def update_file_findings(self, agent_name: str, file_path: str, findings: str):
        """
        Update findings for a file after inspection.

        Args:
            agent_name: Name of the agent
            file_path: Path to the file
            findings: What the agent found
        """
        if file_path in self.file_registry and self.file_registry[file_path]['agent'] == agent_name:
            self.file_registry[file_path]['findings'] = findings
            self.file_registry[file_path]['status'] = 'completed'
            self.log.info(f"[FileCoordinator] {agent_name} completed '{file_path}': {findings}")
        else:
            self.log.warning(f"[FileCoordinator] {agent_name} tried to update '{file_path}' but doesn't own it")

    def get_file_info(self, file_path: str) -> Dict[str, any]:
        """
        Get information about a file if another agent has accessed it.

        Returns:
            Dict with agent name, status, and findings if available
        """
        return self.file_registry.get(file_path, None)

    def get_all_accessed_files(self) -> List[str]:
        """Get list of all files that have been accessed by any agent."""
        return list(self.file_registry.keys())

    def get_summary(self) -> str:
        """Get a summary of all file accesses for logging."""
        if not self.file_registry:
            return "No files accessed yet"

        summary = "\n--- File Coordination Summary ---\n"
        for file_path, info in self.file_registry.items():
            summary += f"  {file_path}: {info['agent']} ({info['status']})\n"
            if info['findings']:
                summary += f"    Findings: {info['findings']}\n"
        return summary


class AgentCommunicationLogger:
    """
    Logger for agent communication and context sharing.
    """

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.log = logging.getLogger(f"AgentComm.{agent_name}")

    def log_context_received(self, context_source: str, context_preview: str):
        """Log when an agent receives context from another agent."""
        preview = context_preview #[:100] + "..." if len(context_preview) > 100 else context_preview
        self.log.info(f"[{self.agent_name}] Received context from {context_source}: {preview}")

    def log_context_sent(self, context_data: str):
        """Log when an agent sends context to the shared state."""
        preview = context_data #[:100] + "..." if len(context_data) > 100 else context_data
        self.log.info(f"[{self.agent_name}] Sending context: {preview}")

    def log_no_context(self):
        """Log when no context is available."""
        self.log.info(f"[{self.agent_name}] No context available from other agents")

    def log_file_coordination(self, file_path: str, coordination_info: Dict[str, any]):
        """Log file coordination information."""
        if coordination_info.get("already_accessed"):
            self.log.info(
                f"[{self.agent_name}] File '{file_path}' already accessed by {coordination_info['by_agent']} "
                f"({coordination_info['status']}). Findings: {coordination_info.get('findings', 'None')}"
            )
        else:
            self.log.info(f"[{self.agent_name}] Starting work on '{file_path}' (first access)")
