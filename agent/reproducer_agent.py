# agent/reproducer_agent.py
"""
Intelligent Reproducer Agent that:
1. Generates reproduction scripts using LLM based on the problem statement
2. Runs regression tests from regression_tests/tests.json
3. Validates patches by running tests before and after
4. Shares context with other agents via SharedContextManager
"""
from __future__ import annotations
import json
import time
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from .logging_utils import DetailedLogger
from .docker_env import DockerEnvironment
from .context_sharing import SharedContextManager, AgentMessageBus
from .context_window import SlidingWindowManager, create_window_manager
from .prompt_loader import get_reproducer_prompt, get_analyze_issue_prompt

# Import the test runner from regression_tests_tool
import sys
from pathlib import Path
_tool_lib = Path(__file__).parent.parent / "regression_tests_tool" / "lib"
if str(_tool_lib) not in sys.path:
    sys.path.insert(0, str(_tool_lib))

try:
    from test_runner import RegressionTestRunner, detect_framework, TEST_COMMANDS
    HAS_TEST_RUNNER = True
except ImportError:
    HAS_TEST_RUNNER = False
    RegressionTestRunner = None
    detect_framework = None
    TEST_COMMANDS = {}


class RegressionTestsManager:
    """
    Manages regression tests from regression_tests/tests.json.
    """

    def __init__(self, tests_file: str = "regression_tests/tests.json"):
        self.tests_file = Path(tests_file)
        self.tests_cache: Dict[str, List[str]] = {}
        self._load_tests()

    def _load_tests(self):
        """Load tests from JSON file."""
        if self.tests_file.exists():
            try:
                with open(self.tests_file, 'r') as f:
                    self.tests_cache = json.load(f)
            except json.JSONDecodeError:
                logging.warning(f"Failed to load regression tests from {self.tests_file}")
                self.tests_cache = {}
        else:
            logging.warning(f"Regression tests file not found: {self.tests_file}")
            self.tests_cache = {}

    def get_tests_for_instance(self, instance_id: str) -> List[str]:
        """Get regression tests for a specific instance."""
        return self.tests_cache.get(instance_id, [])

    def has_tests(self, instance_id: str) -> bool:
        """Check if an instance has regression tests."""
        return instance_id in self.tests_cache and len(self.tests_cache[instance_id]) > 0


class ReproducerAgent:
    """
    Intelligent Reproducer Agent that:
    - Uses LLM to generate minimal reproduction scripts
    - Runs regression tests to ensure patches don't break functionality
    - Validates reproduction (exit code 1 = bug reproduced, 0 = not reproduced)
    """

    def __init__(
        self,
        repo_path: str,
        problem: str,
        instance_id: str,
        test_cmds: List[str] = None,
        max_steps: int = 10,
        log_path: str = "reproducer_agent.log",
        log_dir: str = "logs",
        plan: Optional[str] = None,
        shared_docker_id: Optional[str] = None,
        model_name: str = "anthropic:claude-sonnet-4-20250514",
        regression_tests_file: str = "regression_tests/tests.json",
        enable_sliding_window: bool = True,  # Enable sliding window context management
        enable_prompt_caching: bool = True,  # Enable Anthropic prompt caching
        message_bus: Optional[AgentMessageBus] = None,  # Real-time inter-agent communication
    ):
        self.repo_path = Path(repo_path)
        self.problem = problem
        self.instance_id = instance_id
        self.test_cmds = test_cmds or []
        self.max_steps = max_steps
        self.plan = plan
        self.shared_docker_id = shared_docker_id
        self.model_name = model_name
        self.message_bus = message_bus  # Real-time inter-agent communication
        self._last_bus_check_time = 0.0  # Track when we last checked for messages
        self.enable_sliding_window = enable_sliding_window
        self.enable_prompt_caching = enable_prompt_caching

        # Docker environment
        self.docker_env = None
        self.owns_docker = False

        # Sliding window manager for context management
        self.window_manager: Optional[SlidingWindowManager] = None
        if enable_sliding_window:
            self.window_manager = create_window_manager(
                model_name=model_name,
                enable_prompt_caching=enable_prompt_caching,
                summarization_threshold=0.85,
                min_recent_turns=3,
            )

        # Logging
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w") as f:
            f.write(f"[ReproducerAgent] {time.ctime()}\n")

        self.detailed_log = DetailedLogger("reproducer", instance_id, log_dir=log_dir)
        self.logger = logging.getLogger(f"ReproducerAgent.{instance_id}")

        # Shared context
        self.shared_context = SharedContextManager.get_instance(instance_id, log_dir)

        # Regression tests manager
        self.regression_tests = RegressionTestsManager(regression_tests_file)
        self.available_regression_tests = self.regression_tests.get_tests_for_instance(instance_id)

        # Trajectory tracking - saves all steps and actions
        self.trajectory: List[Dict[str, Any]] = []
        self.log_dir = Path(log_dir)

        # Initialize model
        self.model = init_chat_model(model_name, temperature=0.3)  # Lower temp for precise scripts

        # Create tools
        self.run_python = self._make_run_python()
        self.run_test = self._make_run_test()
        self.view_file = self._make_view_file()
        self.run_command = self._make_run_command()
        self.query_agents = self._make_query_agents()
        self.analyze_issue = self._make_analyze_issue()
        self.share_findings = self._make_share_findings()
        self.check_findings = self._make_check_findings()

        all_tools = [self.run_python, self.run_test, self.view_file, self.run_command, self.query_agents, self.analyze_issue, self.share_findings, self.check_findings]
        self.model_with_tools = self.model.bind_tools(all_tools)

        # Build system prompt
        self._build_system_prompt()

    def _build_system_prompt(self):
        """Build the system prompt for the reproducer agent."""
        regression_tests_info = ""
        if self.available_regression_tests:
            tests_list = "\n".join([f"  - {t}" for t in self.available_regression_tests[:10]])
            if len(self.available_regression_tests) > 10:
                tests_list += f"\n  ... and {len(self.available_regression_tests) - 10} more"
            regression_tests_info = get_reproducer_prompt(
                "regression_tests_template",
                tests_list=tests_list,
            ) or ""

        system_prompt = get_reproducer_prompt(
            "agent_system_prompt",
            problem=self.problem,
            regression_tests_info=regression_tests_info,
        )
        if not system_prompt:
            raise ValueError("Missing reproducer.agent_system_prompt in prompts.yaml")

        # Initialize messages with sliding window if enabled
        if self.window_manager:
            self.window_manager.set_system_message(system_prompt)

            if self.plan:
                plan_content = get_reproducer_prompt("plan_injection", plan=self.plan)
                if not plan_content:
                    raise ValueError("Missing reproducer.plan_injection in prompts.yaml")
                self.window_manager.set_plan_message(plan_content)
            else:
                no_plan_msg = get_reproducer_prompt("no_plan_message")
                if not no_plan_msg:
                    raise ValueError("Missing reproducer.no_plan_message in prompts.yaml")
                self.window_manager.set_plan_message(no_plan_msg)

            # Messages property will be computed from window manager
            self.messages = self.window_manager.get_messages()
        else:
            # Original message list (no sliding window)
            self.messages = [
                SystemMessage(content=system_prompt),
            ]

            if self.plan:
                plan_content = get_reproducer_prompt("plan_injection", plan=self.plan)
                if not plan_content:
                    raise ValueError("Missing reproducer.plan_injection in prompts.yaml")
                self.messages.append(HumanMessage(content=plan_content))
            else:
                no_plan_msg = get_reproducer_prompt("no_plan_message")
                if not no_plan_msg:
                    raise ValueError("Missing reproducer.no_plan_message in prompts.yaml")
                self.messages.append(HumanMessage(content=no_plan_msg))

    # ==================== Trajectory Logging ====================

    def _log_trajectory_step(
        self,
        action: str,
        action_type: str,
        input_data: Any = None,
        output_data: Any = None,
        metadata: Dict[str, Any] = None
    ):
        """Log a step to the trajectory."""
        step = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "action": action,
            "action_type": action_type,
            "input": input_data if isinstance(input_data, (str, dict, list)) else str(input_data),
            "output": output_data,
            "metadata": metadata or {}
        }
        self.trajectory.append(step)
        self.logger.debug(f"Trajectory step: {action_type}/{action}")

    def _save_trajectory(self):
        """Save the full trajectory to a JSON file."""
        traj_dir = self.log_dir / self.instance_id
        traj_dir.mkdir(parents=True, exist_ok=True)
        traj_file = traj_dir / f"{self.instance_id}_reproducer.traj.json"

        traj_data = {
            "instance_id": self.instance_id,
            "agent": "reproducer",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "steps": self.trajectory,
            "summary": {
                "total_steps": len(self.trajectory),
                "tool_calls": len([s for s in self.trajectory if s["action_type"] == "tool_call"]),
                "llm_calls": len([s for s in self.trajectory if s["action_type"] == "llm_call"]),
                "regression_tests_run": len([s for s in self.trajectory if s["action_type"] == "regression_test"]),
            }
        }

        with open(traj_file, "w") as f:
            json.dump(traj_data, f, indent=2, default=str)

        self.logger.info(f"Trajectory saved to {traj_file}")
        return str(traj_file)

    def _share_tool_findings(self, tool_name: str, args: dict, output: str):
        """
        Share tool findings with other agents in real-time.
        Called after each tool execution to enable inter-agent communication.
        """
        try:
            # Share when running python scripts (especially reproduction attempts)
            if tool_name == "run_python":
                code = args.get("code", "")[:100]
                if "error" in output.lower() or "exception" in output.lower():
                    self.shared_context.send_message(
                        "reproducer", "all",
                        f"REPRODUCTION ATTEMPT: Error found - {output[:200]}"
                    )
                elif "pass" in output.lower() or "success" in output.lower():
                    self.shared_context.send_message(
                        "reproducer", "all",
                        f"REPRODUCTION ATTEMPT: Test passed"
                    )
                self.logger.debug(f"[RealTimeShare] Shared run_python result")

            # Share test results
            elif tool_name == "run_test":
                test_cmd = args.get("test_command", "")
                if "PASSED" in output or "passed" in output:
                    self.shared_context.send_message(
                        "reproducer", "all",
                        f"TEST RESULT: PASSED - {test_cmd[:100]}"
                    )
                elif "FAILED" in output or "failed" in output:
                    self.shared_context.send_message(
                        "reproducer", "all",
                        f"TEST RESULT: FAILED - {test_cmd[:100]}"
                    )
                self.logger.debug(f"[RealTimeShare] Shared test result")

            # Share when viewing files
            elif tool_name == "view_file":
                file_path = args.get("path", "")
                if file_path:
                    self.shared_context.send_message(
                        "reproducer", "all",
                        f"VIEWING: {file_path}"
                    )
                    self.logger.debug(f"[RealTimeShare] Shared viewed file")

        except Exception as e:
            self.logger.warning(f"Failed to share tool findings: {e}")

    # ==================== Tools ====================

    def _make_run_python(self):
        agent = self
        @tool
        def run_python(code: str) -> str:
            """Execute Python code in the repository environment.

            The code should:
            - sys.exit(1) if the bug is reproduced (test fails)
            - sys.exit(0) if no bug (test passes)
            - print() diagnostic output
            """
            if agent.docker_env is None:
                return "[ERROR] Docker environment not initialized"

            # Write code to a temp file and run it
            escaped_code = code.replace("'", "'\"'\"'")
            cmd = f"cd /testbed && python3 -c '{escaped_code}' 2>&1"
            returncode, stdout, stderr = agent.docker_env.run_command(cmd, timeout=60)

            result = f"Exit code: {returncode}\n"
            if stdout:
                result += f"Output:\n{stdout}\n"
            if stderr:
                result += f"Stderr:\n{stderr}\n"

            # Log to trajectory
            agent._log_trajectory_step(
                action="run_python",
                action_type="tool_call",
                input_data={"code": code},
                output_data=result,
                metadata={"exit_code": returncode, "command": cmd}
            )

            # Log to shared context
            agent.shared_context.add_trajectory_step(
                "reproducer", "run_python", result,
                {"exit_code": returncode}
            )

            # Save reproduction test result to shared context
            # Exit code 1 = bug reproduced, 0 = not reproduced/fixed
            if returncode == 1:
                repro_status = "reproduced"
            elif returncode == 0:
                repro_status = "not_reproduced"
            else:
                repro_status = "error"

            agent.shared_context.set_reproduction_result(repro_status, result)

            # Also save the code as reproduction script
            agent.shared_context.set_reproduction_script(code, expected="exit code 1 (bug present)", actual=f"exit code {returncode}")

            return result
        return run_python

    def _make_run_test(self):
        agent = self
        @tool
        def run_regression_tests() -> str:
            """Run ALL regression tests for this instance from the regression_tests.json file.

            This tool automatically:
            1. Loads all regression tests defined for this instance
            2. Uses the correct test command for each project framework:
               - Django: ./tests/runtests.py
               - Sympy: ./bin/test
               - Sphinx: tox
               - Others: python -m pytest
            3. Runs all tests and returns a summary

            Returns:
                Summary of all test results with pass/fail status for each test.
            """
            if agent.docker_env is None:
                return "[ERROR] Docker environment not initialized"

            if not agent.available_regression_tests:
                return "[INFO] No regression tests available for this instance."

            # Detect framework and get proper test command
            if HAS_TEST_RUNNER and detect_framework:
                framework = detect_framework(agent.instance_id)
                base_cmd = TEST_COMMANDS.get(framework, TEST_COMMANDS.get("pytest", "python -m pytest -xvs"))
                agent.logger.info(f"Detected framework: {framework}, using: {base_cmd}")
            else:
                # Fallback: detect based on instance_id prefix
                instance_lower = agent.instance_id.lower()
                if instance_lower.startswith("django"):
                    base_cmd = "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1"
                    framework = "django"
                elif instance_lower.startswith("sympy"):
                    base_cmd = "./bin/test -C --verbose"
                    framework = "sympy"
                elif instance_lower.startswith("sphinx"):
                    base_cmd = "tox --current-env -epy39 -v --"
                    framework = "sphinx"
                else:
                    base_cmd = "python -m pytest -xvs"
                    framework = "pytest"
                agent.logger.info(f"Using fallback framework detection: {framework}")

            # Run all regression tests
            results = []
            passed_count = 0
            failed_count = 0

            agent.logger.info(f"Running {len(agent.available_regression_tests)} regression tests...")

            for test_name in agent.available_regression_tests:
                cmd = f"cd /testbed && {base_cmd} {test_name} 2>&1"
                returncode, stdout, stderr = agent.docker_env.run_command(cmd, timeout=300)

                status = "PASSED" if returncode == 0 else "FAILED"
                if returncode == 0:
                    passed_count += 1
                else:
                    failed_count += 1

                test_result = {
                    "test": test_name,
                    "status": status,
                    "exit_code": returncode,
                    "output": stdout if stdout else "",
                    "stderr": stderr if stderr else ""
                }
                results.append(test_result)

                # Log each test to trajectory
                agent._log_trajectory_step(
                    action=f"run_test:{test_name}",
                    action_type="regression_test",
                    input_data={"test_name": test_name, "framework": framework, "command": cmd},
                    output_data=f"{status}: {stdout}" if stdout else status,
                    metadata={"exit_code": returncode, "passed": returncode == 0}
                )

                # Save to shared context using proper regression test method
                agent.shared_context.add_regression_test_result(
                    phase="before",  # Running before patch is applied
                    test=test_name,
                    result="passed" if returncode == 0 else "failed",
                    output=stdout if stdout else ""
                )

            # Build summary result
            summary = f"""
=== REGRESSION TEST RESULTS ===
Framework: {framework}
Total tests: {len(agent.available_regression_tests)}
Passed: {passed_count}
Failed: {failed_count}

"""
            for r in results:
                summary += f"[{r['status']}] {r['test']}\n"
                if r['status'] == 'FAILED' and r['output']:
                    # Show output for failed tests
                    summary += f"  Output: {r['output'][:500]}...\n" if len(r['output']) > 500 else f"  Output: {r['output']}\n"

            return summary
        return run_regression_tests

    def _make_view_file(self):
        agent = self
        @tool
        def view_file(path: str, max_lines: int = 100) -> str:
            """View a file's contents for reference."""
            if agent.docker_env is None:
                return "[ERROR] Docker environment not initialized"

            full_path = f"/testbed/{path}" if not path.startswith("/") else path
            returncode, stdout, stderr = agent.docker_env.run_command(
                f"head -n {max_lines} {full_path} 2>&1"
            )

            if returncode != 0:
                return f"[ERROR] Cannot read {path}: {stderr or stdout}"

            return f"[{path}] (first {max_lines} lines):\n{stdout}"
        return view_file

    def _make_run_command(self):
        agent = self
        @tool
        def run_command(cmd: str) -> str:
            """Run a shell command in the repository environment.

            Useful for setup, checking dependencies, or debugging.
            """
            if agent.docker_env is None:
                return "[ERROR] Docker environment not initialized"

            returncode, stdout, stderr = agent.docker_env.run_command(
                f"cd /testbed && {cmd}", timeout=60
            )

            result = f"Exit code: {returncode}\n"
            if stdout:
                result += f"Output:\n{stdout}\n"
            if stderr:
                result += f"Stderr:\n{stderr}\n"

            # Log to trajectory
            agent._log_trajectory_step(
                action="run_command",
                action_type="tool_call",
                input_data={"cmd": cmd},
                output_data=result,
                metadata={"exit_code": returncode}
            )

            # Log to shared context
            agent.shared_context.add_trajectory_step(
                "reproducer", "run_command", result,
                {"exit_code": returncode, "command": cmd}
            )

            return result
        return run_command

    def _make_query_agents(self):
        """Create tool for querying other agents' context."""
        agent = self
        @tool
        def query_agents(agent_name: str = "all"):
            """Query what other agents have found so far.

            Args:
                agent_name: Which agent to query - "localizer", "patch_editor", or "all"

            Returns context from the specified agent(s) including:
            - Files identified as buggy (localizer)
            - Modified files and patches (patch_editor)

            Use this to understand what other agents have discovered about the bug.
            """
            context_parts = []

            if agent_name in ("all", "localizer"):
                loc_ctx = agent.shared_context.get_localizer_context()
                if loc_ctx.get("status") != "not_started":
                    context_parts.append(f"=== Localizer Agent ({loc_ctx.get('status', 'unknown')}) ===")
                    if loc_ctx.get("top_candidates"):
                        context_parts.append("Buggy file candidates:")
                        for c in loc_ctx["top_candidates"][:10]:
                            confidence = c.get('confidence', 0)
                            context_parts.append(f"  - {c.get('file', '?')} (confidence: {confidence:.0%})")
                            if c.get('rationale'):
                                context_parts.append(f"    Rationale: {c['rationale'][:200]}")
                    if loc_ctx.get("findings"):
                        context_parts.append(f"Findings: {loc_ctx['findings'][:500]}")
                else:
                    context_parts.append("=== Localizer Agent: Not started yet ===")

            if agent_name in ("all", "patch_editor"):
                pe_ctx = agent.shared_context.get_patch_editor_context()
                if pe_ctx.get("status") != "not_started":
                    context_parts.append(f"\n=== Patch Editor Agent ({pe_ctx.get('status', 'unknown')}) ===")
                    if pe_ctx.get("modified_files"):
                        files = [m.get("file", "?") for m in pe_ctx["modified_files"]]
                        context_parts.append(f"Modified files: {', '.join(files)}")
                    if pe_ctx.get("unified_diff"):
                        context_parts.append(f"Unified diff available: {len(pe_ctx['unified_diff'])} bytes")
                else:
                    context_parts.append("\n=== Patch Editor Agent: Not started yet ===")

            # Also show communication messages
            messages = agent.shared_context.get_messages_for("reproducer")
            if messages:
                context_parts.append(f"\n=== Messages for Reproducer ({len(messages)}) ===")
                for msg in messages[-5:]:  # Last 5 messages
                    context_parts.append(f"  [{msg.get('from', '?')}]: {msg.get('message', '')[:200]}")

            return "\n".join(context_parts) if context_parts else "No context available from other agents yet."
        return query_agents

    def _make_analyze_issue(self):
        """Create tool for analyzing the problem statement to extract entities."""
        agent = self
        @tool
        def analyze_issue_description() -> str:
            """Analyze the problem statement to extract likely buggy files, functions, classes, modules, and entry point.

            Returns:
                JSON with files, functions, classes, modules, entry_point
            """
            import json as _json
            import re as _re

            system_prompt = get_analyze_issue_prompt("system_prompt")
            if not system_prompt:
                return '{"error": "Missing analyze_issue.system_prompt in prompts.yaml"}'

            try:
                llm = init_chat_model(agent.model_name, temperature=0.0)
                resp = llm.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=f"Problem statement:\n\n{agent.problem[:4000]}")
                ])
                txt = resp.content
                if isinstance(txt, list):
                    txt = " ".join(str(block) for block in txt if block)
                txt = str(txt).strip()
                if "```" in txt:
                    match = _re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', txt)
                    if match:
                        txt = match.group(1).strip()
                json_match = _re.search(r'\{.*\}', txt, _re.DOTALL)
                if json_match:
                    txt = json_match.group(0)
                result = _json.loads(txt)
                agent.logger.info(f"[Reproducer] analyze_issue result: {_json.dumps(result)[:300]}")
                return _json.dumps(result, indent=2)
            except Exception as e:
                agent.logger.warning(f"[Reproducer] analyze_issue failed: {e}")
                return _json.dumps({"error": str(e), "files": [], "functions": [], "classes": [], "modules": [], "entry_point": ""})
        return analyze_issue_description

    def _make_share_findings(self):
        """Create tool for sharing findings with other agents via message bus."""
        agent = self
        @tool
        def share_findings(finding_type: str, data: str) -> str:
            """Share your findings with other agents (localizer, patch_editor) in real-time.

            Call this when you have important information:
            - After confirming the bug: finding_type="bug_confirmed", data="Bug reproduced with exit code 1"
            - After finding test info: finding_type="test_info", data="test file paths, failure output"
            - After testing a patch: finding_type="test_results", data="PASSED/FAILED + output"

            Args:
                finding_type: Type of finding (bug_confirmed, test_info, test_results)
                data: Description of what you found

            Returns:
                Confirmation message
            """
            if agent.message_bus:
                agent.message_bus.post("reproducer", finding_type, data)
                return f"[Shared with other agents] {finding_type}: {data[:200]}"
            return "[No message bus available - findings not shared]"
        return share_findings

    def _make_check_findings(self):
        """Create tool for checking findings from other agents."""
        agent = self
        @tool
        def check_findings() -> str:
            """Check what other agents (localizer, patch_editor) have discovered so far.

            Call this to see if:
            - Localizer found buggy files/functions
            - Patch editor has generated a patch to validate

            Returns:
                Messages from other agents, or empty if none available
            """
            if agent.message_bus:
                msgs = agent.message_bus.read_formatted(exclude_from="reproducer")
                if msgs:
                    return f"[Messages from other agents]\n{msgs}"
                return "[No messages from other agents yet]"
            return "[No message bus available]"
        return check_findings

    def _inject_bus_messages(self):
        """Check message bus and inject new messages into the conversation if any."""
        if not self.message_bus:
            return
        new_msgs = self.message_bus.read_formatted(
            since=self._last_bus_check_time,
            exclude_from="reproducer",
        )
        if new_msgs:
            self._last_bus_check_time = time.time()
            injection = HumanMessage(
                content=f"[LIVE UPDATE from other agents]\n{new_msgs}"
            )
            if self.window_manager:
                self.window_manager.add_message(injection)
            else:
                self.messages.append(injection)
            self.logger.info(f"[Reproducer] Injected bus messages into context")

    # ==================== Regression Tests ====================

    def run_regression_tests(self, phase: str = "before") -> Dict[str, Any]:
        """
        Run all available regression tests using the correct test framework.

        Args:
            phase: "before" or "after" patch

        Returns:
            Dict with test results
        """
        results = {
            "phase": phase,
            "total": len(self.available_regression_tests),
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "details": [],
            "framework": None,
        }

        if not self.available_regression_tests:
            self.logger.info(f"No regression tests available for {self.instance_id}")
            return results

        # Detect framework and get proper test command
        if HAS_TEST_RUNNER and detect_framework:
            framework = detect_framework(self.instance_id)
            base_cmd = TEST_COMMANDS.get(framework, TEST_COMMANDS.get("pytest", "python -m pytest -xvs"))
        else:
            # Fallback: detect based on instance_id prefix
            instance_lower = self.instance_id.lower()
            if instance_lower.startswith("django"):
                base_cmd = "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1"
                framework = "django"
            elif instance_lower.startswith("sympy"):
                base_cmd = "./bin/test -C --verbose"
                framework = "sympy"
            elif instance_lower.startswith("sphinx"):
                base_cmd = "tox --current-env -epy39 -v --"
                framework = "sphinx"
            else:
                base_cmd = "python -m pytest -xvs"
                framework = "pytest"

        results["framework"] = framework
        self.logger.info(f"Running {len(self.available_regression_tests)} regression tests ({phase} patch) with {framework}")

        for test_name in self.available_regression_tests:
            try:
                # Use the correct test command for this framework
                cmd = f"cd /testbed && {base_cmd} {test_name} 2>&1"
                returncode, stdout, stderr = self.docker_env.run_command(cmd, timeout=120)

                if returncode == 0:
                    results["passed"] += 1
                    status = "passed"
                else:
                    results["failed"] += 1
                    status = "failed"

                test_detail = {
                    "test": test_name,
                    "status": status,
                    "exit_code": returncode,
                    "output": stdout if stdout else "",
                    "command": f"{base_cmd} {test_name}"
                }
                results["details"].append(test_detail)

                # Log to trajectory
                self._log_trajectory_step(
                    action=f"regression_test:{phase}:{test_name}",
                    action_type="regression_test",
                    input_data={"test_name": test_name, "phase": phase, "command": cmd},
                    output_data=stdout if stdout else "",
                    metadata={"exit_code": returncode, "passed": status == "passed", "framework": framework}
                )

                # Save to shared context
                self.shared_context.add_regression_test_result(
                    phase, test_name, status, stdout if stdout else ""
                )

            except Exception as e:
                results["errors"] += 1
                results["details"].append({
                    "test": test_name,
                    "status": "error",
                    "error": str(e)
                })
                self.logger.error(f"Error running test {test_name}: {e}")

        self.logger.info(
            f"Regression tests ({phase}): {results['passed']} passed, "
            f"{results['failed']} failed, {results['errors']} errors"
        )

        return results

    # ==================== Main Run ====================

    def run(self) -> Dict[str, Any]:
        """Run the reproducer agent."""
        self.detailed_log.log_start({
            "max_steps": self.max_steps,
            "repo": str(self.repo_path),
            "instance_id": self.instance_id,
            "regression_tests_available": len(self.available_regression_tests)
        })

        # Update shared context
        self.shared_context.update_reproducer_status("in_progress")
        if self.available_regression_tests:
            self.shared_context.set_available_regression_tests(self.available_regression_tests)

        # Initialize Docker
        if self.shared_docker_id:
            self.docker_env = DockerEnvironment(self.instance_id, timeout=600)
            self.docker_env.container_id = self.shared_docker_id
            self.owns_docker = False
            self.logger.info(f"Using shared Docker container: {self.shared_docker_id[:12]}")
        else:
            self.docker_env = DockerEnvironment(self.instance_id, timeout=600)
            self.docker_env.__enter__()
            self.owns_docker = True

            if not self.docker_env.container_id:
                self.logger.error("Failed to start Docker container")
                return {
                    "reproducer_status": ["error"],
                    "reproducer_output": ["Docker container failed to start"],
                    "reproducer_script": None,
                    "done_count": 1,
                }
            self.logger.info(f"Docker container started: {self.docker_env.container_id[:12]}")

        try:
            return self._run_loop()
        finally:
            if self.owns_docker:
                self.docker_env.__exit__(None, None, None)
                self.logger.info("Docker container cleaned up")

    def _run_loop(self) -> Dict[str, Any]:
        """Internal run loop. Cost-only control.
        After confirming the bug, stays alive to validate patches from the editor.
        """
        reproduction_script = None
        reproduction_result = None

        step = 0
        while True:
            step += 1
            self.logger.info(f"Step {step}")

            # Auto-inject messages from other agents every step (N=1)
            self._inject_bus_messages()

            # Log sliding window stats if enabled
            if self.window_manager:
                window_stats = self.window_manager.get_token_usage()
                self.logger.debug(
                    f"Context window: {window_stats['total_tokens']}/{window_stats['max_tokens']} tokens "
                    f"({window_stats['utilization_pct']}%)"
                )

            # Get current messages (from window manager if enabled)
            current_messages = self.window_manager.get_messages() if self.window_manager else self.messages

            try:
                resp = self.model_with_tools.invoke(current_messages)

                # Log interaction (full content, no truncation)
                prompt_text = "\n".join([f"{m.type}: {m.content}" for m in current_messages[-5:]])
                response_text = resp.content if isinstance(resp.content, str) else str(resp.content)
                self.detailed_log.log_llm_call(prompt_text, response_text, {"step": step})

                # Log to trajectory (full content, no truncation)
                self._log_trajectory_step(
                    action=f"llm_call_step_{step}",
                    action_type="llm_call",
                    input_data={"messages_count": len(current_messages), "last_message": prompt_text},
                    output_data=response_text,
                    metadata={"step": step, "has_tool_calls": bool(getattr(resp, "tool_calls", None))}
                )

                # Check cost limit
                if self.detailed_log.should_stop():
                    self.logger.warning(f"Cost limit exceeded at step {step}, stopping early")
                    break

            except Exception as e:
                self.logger.error(f"LLM call failed: {e}")
                self.detailed_log.log_error(e, f"Step {step}")
                self._log_trajectory_step(
                    action=f"llm_error_step_{step}",
                    action_type="error",
                    input_data=None,
                    output_data=str(e),
                    metadata={"step": step}
                )
                break

            # Handle tool calls
            if getattr(resp, "tool_calls", None):
                tool_msgs = []
                for call in resp.tool_calls:
                    tool_fn = {
                        self.run_python.name: self.run_python,
                        self.run_test.name: self.run_test,
                        self.view_file.name: self.view_file,
                        self.run_command.name: self.run_command,
                        self.query_agents.name: self.query_agents,
                        self.analyze_issue.name: self.analyze_issue,
                        self.share_findings.name: self.share_findings,
                        self.check_findings.name: self.check_findings,
                    }.get(call["name"])

                    if tool_fn:
                        try:
                            out = tool_fn.invoke(call["args"])
                            self.detailed_log.log_tool_call(call["name"], call["args"], out)
                            self.logger.info(f"Tool {call['name']} called")
                            tool_msgs.append(ToolMessage(out, tool_call_id=call["id"]))

                            # REAL-TIME CONTEXT SHARING: Update shared context after relevant tool calls
                            self._share_tool_findings(call["name"], call["args"], out)
                        except Exception as e:
                            error_msg = f"Tool error: {str(e)}"
                            self.logger.error(error_msg)
                            self.detailed_log.log_error(e, f"Tool {call['name']}")
                            tool_msgs.append(ToolMessage(error_msg, tool_call_id=call["id"]))

                # Add messages to window manager or raw list
                if self.window_manager:
                    self.window_manager.add_message(resp, increment_turn=True)
                    for tm in tool_msgs:
                        self.window_manager.add_message(tm)
                else:
                    self.messages.append(resp)
                    self.messages.extend(tool_msgs)
                continue

            # Check for final output
            text = resp.content if isinstance(resp.content, str) else str(resp.content)

            if "REPRODUCTION_SCRIPT:" in text or "RESULT:" in text:
                # Extract reproduction script
                if "```python" in text:
                    script_start = text.find("```python") + 9
                    script_end = text.find("```", script_start)
                    if script_end > script_start:
                        reproduction_script = text[script_start:script_end].strip()

                # Extract result
                if "RESULT:" in text:
                    result_line = text.split("RESULT:")[1].split("\n")[0].strip()
                    if "REPRODUCED" in result_line.upper():
                        reproduction_result = "reproduced" if "NOT" not in result_line.upper() else "not_reproduced"
                    elif "ERROR" in result_line.upper():
                        reproduction_result = "error"
                    else:
                        reproduction_result = result_line.lower()

                # Share bug confirmation and test info with other agents
                if self.message_bus:
                    if reproduction_result == "reproduced":
                        self.message_bus.post("reproducer", "bug_confirmed", {
                            "status": "reproduced",
                            "script": reproduction_script[:1000] if reproduction_script else None,
                        })
                    if reproduction_script:
                        self.message_bus.post("reproducer", "test_info", {
                            "reproduction_script": reproduction_script[:1000],
                            "result": reproduction_result,
                            "regression_tests": self.available_regression_tests[:10],
                        })

                break

            # Add response to message history
            if self.window_manager:
                self.window_manager.add_message(resp, increment_turn=True)
            else:
                self.messages.append(resp)

        # ── Phase 2: Wait for patch and validate it ──
        patch_validation_result = None
        if self.message_bus and reproduction_script and self.docker_env:
            self.logger.info("[Reproducer] Phase 2: Waiting for patch from editor to validate...")
            got_patch = self.message_bus.wait_for_patch(timeout=300)
            if got_patch:
                patch_msg = self.message_bus.get_latest("patch_generated")
                if patch_msg:
                    patch_diff = patch_msg["data"]
                    self.logger.info(f"[Reproducer] Got patch from editor ({len(str(patch_diff))} chars), validating...")
                    patch_validation_result = self._validate_patch_with_tests(
                        patch_diff, reproduction_script
                    )
                    # Share test results back with editor
                    self.message_bus.post("reproducer", "test_results", patch_validation_result)
                    self.logger.info(f"[Reproducer] Patch validation result: {patch_validation_result.get('status', 'unknown')}")
            else:
                self.logger.info("[Reproducer] No patch received (timeout), finishing")

        # Save to shared context
        if reproduction_script:
            self.shared_context.set_reproduction_script(reproduction_script)
        if reproduction_result:
            self.shared_context.set_reproduction_result(reproduction_result)

        self.shared_context.update_reproducer_status("completed")

        result = {
            "reproducer_status": [reproduction_result or "unknown"],
            "reproducer_output": [response_text if 'response_text' in dir() else ""],
            "reproducer_script": reproduction_script,
            "reproducer_expected": None,
            "reproducer_actual": None,
            "regression_tests_available": len(self.available_regression_tests),
            "patch_validation": patch_validation_result,
            "done_count": 1,
        }

        # Log final result to trajectory
        self._log_trajectory_step(
            action="reproduction_complete",
            action_type="result",
            input_data=None,
            output_data=reproduction_script,
            metadata={
                "status": reproduction_result,
                "script_generated": bool(reproduction_script),
                "patch_validated": patch_validation_result is not None,
                "total_steps": len(self.trajectory)
            }
        )

        # Save trajectory to file
        try:
            traj_file = self._save_trajectory()
            result["reproducer_trajectory_file"] = traj_file
        except Exception as e:
            self.logger.warning(f"Failed to save trajectory: {e}")

        self._log_window_stats_on_exit()
        self.detailed_log.log_result(result)
        self.logger.info(f"Reproduction complete: {reproduction_result}")
        return result

    def _log_window_stats_on_exit(self):
        """Log sliding window statistics when agent finishes."""
        if self.window_manager:
            stats = self.window_manager.get_stats()
            self.logger.info(
                f"[SlidingWindow] Final stats: "
                f"turns={stats['current_turn']}, "
                f"tokens={stats['total_tokens']}/{stats['max_tokens']} ({stats['utilization_pct']}%), "
                f"summarizations={stats['summarizations_performed']}, "
                f"tokens_saved={stats['tokens_saved']}"
            )

    def run_with_regression_tests(self) -> Dict[str, Any]:
        """
        Run reproducer with full regression test suite.
        This is typically called during patch validation.
        """
        # First run reproduction
        result = self.run()

        # Then run regression tests if available
        if self.available_regression_tests and self.docker_env:
            self.logger.info("Running regression tests before patch...")
            before_results = self.run_regression_tests("before")
            result["regression_tests_before"] = before_results

        return result

    @staticmethod
    def _is_real_assertion_failure(output: str) -> bool:
        """
        Check if script failure is a real AssertionError (actual bug detection).
        Only AssertionError counts as genuine behavior validation.
        Any other error (SyntaxError, ImportError, RuntimeError, etc.) means
        the script is broken or testing the wrong thing.
        """
        return "AssertionError" in output

    def _validate_patch_with_tests(self, patch_diff: str, reproduction_script: str) -> Dict[str, Any]:
        """
        Validate a patch by:
        1. Reverting to buggy code → run script → must FAIL (proves script detects the bug)
        2. Re-applying patch → run script → must PASS (proves fix works)
        3. Running regression tests, dynamic test discovery, LLM validation

        Args:
            patch_diff: Unified diff from the patch editor
            reproduction_script: Python script that reproduces the bug

        Returns:
            Dict with status (PASSED/FAILED/ERROR), output
        """
        import base64

        result = {"status": "ERROR", "output": "", "reproduction": None, "regression": None}

        if not self.docker_env:
            result["output"] = "Docker environment not available"
            return result

        try:
            encoded_script = base64.b64encode(reproduction_script.encode()).decode()
            # Write script to temp file — avoids pipe swallowing the exit code
            write_cmd = f"echo '{encoded_script}' | base64 -d > /tmp/_repro_validate.py"
            self.docker_env.run_command(write_cmd, timeout=10)
            test_cmd = "cd /testbed && python3 /tmp/_repro_validate.py 2>&1"

            # ── Step 1: Revert to buggy code and verify script FAILS ──
            self.logger.info("[Reproducer] Step 1: Reverting patch to test on buggy code...")
            rc, stdout, stderr = self.docker_env.run_command(
                "cd /testbed && git checkout . 2>&1", timeout=30
            )
            if rc != 0:
                self.logger.warning(f"[Reproducer] git checkout failed: {stdout}")
            else:
                self.logger.info("[Reproducer] Reverted to buggy code, running reproduction script...")

            rc_before, stdout_before, stderr_before = self.docker_env.run_command(test_cmd, timeout=120)
            before_output = (stdout_before or "") + (stderr_before or "")
            result["reproduction_before"] = {"exit_code": rc_before, "output": before_output[-2000:]}

            # Re-apply helper (used in early-return paths)
            def _restore_patch():
                ed = base64.b64encode(patch_diff.encode()).decode()
                self.docker_env.run_command(
                    f"cd /testbed && echo '{ed}' | base64 -d | git apply 2>&1", timeout=30
                )

            if rc_before == 0:
                # Script passes on buggy code → script is too weak, doesn't detect the bug
                self.logger.warning(
                    f"[Reproducer] WEAK SCRIPT: reproduction script PASSED on buggy code (exit 0). "
                    f"Script does not detect the bug!"
                )
                result["status"] = "FAILED"
                result["output"] = (
                    "Reproduction script PASSED on BUGGY code (exit 0) — script is too weak "
                    "and does not actually detect the bug. The patch cannot be validated.\n"
                    f"Script output on buggy code:\n{before_output[-1000:]}"
                )
                _restore_patch()
                return result
            elif not self._is_real_assertion_failure(before_output):
                # Script failed but NOT with AssertionError — it crashed due to
                # setup issues (SyntaxError, ImportError, RuntimeError, etc.),
                # not because it detected the actual bug.
                self.logger.warning(
                    f"[Reproducer] BROKEN SCRIPT: reproduction script failed on buggy code (exit {rc_before}) "
                    f"but output has no AssertionError — script crashed, did not detect the bug."
                )
                result["status"] = "FAILED"
                result["output"] = (
                    f"Reproduction script failed on BUGGY code (exit {rc_before}) but NOT with "
                    "AssertionError — the script crashed (e.g. SyntaxError, ImportError, setup issue) "
                    "rather than detecting the actual bug. Script cannot validate the patch.\n"
                    f"Script output:\n{before_output[-1000:]}"
                )
                _restore_patch()
                return result
            else:
                self.logger.info(
                    f"[Reproducer] Good: reproduction script FAILS on buggy code (exit {rc_before}) "
                    f"with AssertionError (real bug detection)"
                )

            # ── Step 2: Re-apply patch and verify script PASSES ──
            self.logger.info("[Reproducer] Step 2: Re-applying patch...")
            encoded_diff = base64.b64encode(patch_diff.encode()).decode()
            apply_cmd = f"cd /testbed && echo '{encoded_diff}' | base64 -d | git apply 2>&1"
            rc, stdout, stderr = self.docker_env.run_command(apply_cmd, timeout=30)
            if rc != 0:
                result["output"] = f"Failed to re-apply patch: {stdout} {stderr}"
                self.logger.warning(f"[Reproducer] Patch re-apply failed: {(stdout or '')[:200]}")
                return result
            self.logger.info("[Reproducer] Patch re-applied, running reproduction script...")

            rc_after, stdout_after, stderr_after = self.docker_env.run_command(test_cmd, timeout=120)
            after_output = (stdout_after or "") + (stderr_after or "")
            result["reproduction"] = {"exit_code": rc_after, "output": after_output[-2000:]}

            if rc_after == 0:
                result["status"] = "PASSED"
                result["output"] = (
                    "Reproduction script FAILS on buggy code (good) and PASSES after patch (bug fixed)"
                )
                self.logger.info("[Reproducer] Reproduction script PASSED after patch")
            elif self._is_real_assertion_failure(after_output):
                # Script fails with AssertionError after patch → patch didn't fix the bug
                result["status"] = "FAILED"
                result["output"] = f"Reproduction script still fails after patch with AssertionError (exit {rc_after}):\n{after_output[-1000:]}"
                self.logger.info(f"[Reproducer] Reproduction script FAILED after patch with AssertionError (exit {rc_after})")
            else:
                # Script fails after patch but NOT with AssertionError — setup issue, not a real failure
                self.logger.warning(
                    f"[Reproducer] Reproduction script crashed after patch (exit {rc_after}) "
                    f"without AssertionError — setup issue, skipping script validation."
                )
                # Don't override status — fall through to regression tests which are reliable
                result["output"] = (
                    f"Reproduction script crashed after patch (exit {rc_after}) without AssertionError, "
                    f"skipping script validation. Relying on regression tests only.\n"
                    f"Script output:\n{after_output[-1000:]}"
                )

            # Run regression tests if available
            if self.available_regression_tests:
                self.logger.info("[Reproducer] Running regression tests after patch...")
                reg_results = self.run_regression_tests("after")
                result["regression"] = reg_results
                if reg_results.get("failed", 0) > 0 or reg_results.get("errors", 0) > 0:
                    result["status"] = "FAILED"
                    result["output"] += f"\nRegression tests failed: {reg_results.get('failed', 0)} failures, {reg_results.get('errors', 0)} errors"

            # Dynamic test discovery: find and run test files related to modified source files
            if result["status"] != "FAILED":
                try:
                    self.logger.info("[Reproducer] Running dynamic test discovery for modified files...")
                    rc, stdout, stderr = self.docker_env.run_command(
                        "cd /testbed && git diff --name-only 2>&1", timeout=15
                    )
                    if rc == 0 and stdout:
                        modified_files = [f.strip() for f in stdout.strip().split('\n') if f.strip() and f.strip().endswith('.py')]
                        test_modules = self._find_related_test_modules(modified_files)
                        if test_modules:
                            self.logger.info(f"[Reproducer] Found {len(test_modules)} related test modules: {test_modules}")
                            for module in test_modules:
                                test_cmd_str = f"cd /testbed && {self._get_test_cmd(module)} 2>&1"
                                rc_t, stdout_t, stderr_t = self.docker_env.run_command(test_cmd_str, timeout=300)
                                test_output = (stdout_t or "") + (stderr_t or "")
                                if rc_t != 0:
                                    result["status"] = "FAILED"
                                    result["output"] += f"\nRelated test FAILED ({module}, exit {rc_t}):\n{test_output[-2000:]}"
                                    self.logger.info(f"[Reproducer] Related test FAILED: {module} (exit {rc_t})")
                                    break  # Stop on first failure
                                else:
                                    self.logger.info(f"[Reproducer] Related test PASSED: {module}")
                        else:
                            self.logger.info("[Reproducer] No related test modules found")
                except Exception as e:
                    self.logger.warning(f"[Reproducer] Dynamic test discovery error (non-fatal): {e}")

            # LLM-generated validation test (advisory — does not override status)
            if result["status"] == "PASSED" and self.model:
                try:
                    self.logger.info("[Reproducer] Generating LLM validation test...")
                    validation_script = self._generate_llm_validation_test(patch_diff)
                    if validation_script:
                        encoded_val = base64.b64encode(validation_script.encode()).decode()
                        self.docker_env.run_command(
                            f"echo '{encoded_val}' | base64 -d > /tmp/_llm_validate.py", timeout=10
                        )
                        val_cmd = "cd /testbed && python3 /tmp/_llm_validate.py 2>&1"
                        rc_v, stdout_v, stderr_v = self.docker_env.run_command(val_cmd, timeout=120)
                        val_output = (stdout_v or "") + (stderr_v or "")
                        if rc_v != 0:
                            # Advisory only: log the failure but don't override status.
                            # The reproduction script (before/after) is the authoritative check.
                            result["output"] += f"\n[Advisory] LLM validation test FAILED (exit {rc_v}):\n{val_output[-2000:]}"
                            self.logger.warning(f"[Reproducer] LLM validation test FAILED (exit {rc_v}) — advisory only, not overriding status")
                        else:
                            self.logger.info("[Reproducer] LLM validation test PASSED")
                    else:
                        self.logger.info("[Reproducer] LLM validation test generation returned empty")
                except Exception as e:
                    self.logger.warning(f"[Reproducer] LLM validation test error (non-fatal): {e}")

        except Exception as e:
            result["output"] = f"Validation error: {str(e)}"
            self.logger.error(f"[Reproducer] Patch validation error: {e}")

        return result

    def _find_related_test_modules(self, modified_files: List[str]) -> List[str]:
        """
        Find test modules related to modified source files.
        Uses path heuristics and cross-references with available regression tests.
        """
        test_modules = []
        seen = set()

        for src_file in modified_files:
            # Skip test files themselves
            if '/test' in src_file or src_file.startswith('test'):
                continue

            parts = Path(src_file).parts  # e.g. ('django', 'forms', 'boundfield.py')
            if len(parts) < 2:
                continue

            # Heuristic 1: Cross-reference with regression tests from tests.json
            # If a regression test path contains the same package/module name, include it
            stem = Path(src_file).stem  # e.g. 'boundfield'
            for reg_test in self.available_regression_tests:
                if stem in reg_test and reg_test not in seen:
                    test_modules.append(reg_test)
                    seen.add(reg_test)

            # Heuristic 2: Framework-specific test path mapping
            instance_lower = self.instance_id.lower()
            if instance_lower.startswith("django"):
                # django/forms/boundfield.py -> tests/forms_tests or tests/model_forms
                pkg = parts[1] if len(parts) > 1 else ""  # e.g. 'forms'
                # Try common Django test directory patterns
                for pattern in [f"{pkg}_tests", f"model_{pkg}", pkg]:
                    candidate = f"tests/{pattern}/"
                    if candidate not in seen:
                        # Verify the directory exists in Docker
                        rc, stdout, _ = self.docker_env.run_command(
                            f"ls -d /testbed/{candidate} 2>/dev/null", timeout=10
                        )
                        if rc == 0 and stdout and stdout.strip():
                            test_modules.append(candidate.rstrip('/'))
                            seen.add(candidate)
                            break  # One match is enough per source file
            elif instance_lower.startswith("sympy"):
                # sympy/core/power.py -> sympy/core/tests/test_power.py
                parent = "/".join(parts[:-1])
                test_file = f"{parent}/tests/test_{stem}.py"
                if test_file not in seen:
                    rc, stdout, _ = self.docker_env.run_command(
                        f"ls /testbed/{test_file} 2>/dev/null", timeout=10
                    )
                    if rc == 0 and stdout and stdout.strip():
                        test_modules.append(test_file)
                        seen.add(test_file)
            else:
                # Generic: look for tests/test_<stem>.py or test_<stem>.py
                for candidate in [f"tests/test_{stem}.py", f"test_{stem}.py"]:
                    if candidate not in seen:
                        rc, stdout, _ = self.docker_env.run_command(
                            f"find /testbed -path '*/{candidate}' -type f 2>/dev/null | head -1", timeout=15
                        )
                        if rc == 0 and stdout and stdout.strip():
                            # Convert to relative path from /testbed
                            rel = stdout.strip().replace("/testbed/", "")
                            if rel not in seen:
                                test_modules.append(rel)
                                seen.add(rel)

        # Deduplicate against already-run regression tests (don't re-run them)
        already_run = set(self.available_regression_tests)
        test_modules = [m for m in test_modules if m not in already_run]

        return test_modules[:5]  # Limit to 5 modules to avoid timeout

    def _get_test_cmd(self, module: str) -> str:
        """Get the framework-specific test command for a module."""
        instance_lower = self.instance_id.lower()
        if instance_lower.startswith("django"):
            return f"./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1 {module}"
        elif instance_lower.startswith("sympy"):
            return f"python -m pytest -xvs {module}"
        elif instance_lower.startswith("sphinx"):
            return f"tox --current-env -epy39 -v -- {module}"
        else:
            return f"python -m pytest -xvs {module}"

    def _generate_llm_validation_test(self, patch_diff: str) -> Optional[str]:
        """
        Use LLM to generate a focused validation test based on the problem
        statement and the patch diff.
        """
        # Read 1-2 regression test files for pattern reference
        test_examples = ""
        if self.available_regression_tests:
            for test_name in self.available_regression_tests[:2]:
                try:
                    rc, stdout, _ = self.docker_env.run_command(
                        f"cd /testbed && head -100 $(find . -path '*{test_name}*' -type f 2>/dev/null | head -1) 2>/dev/null",
                        timeout=15
                    )
                    if rc == 0 and stdout and stdout.strip():
                        test_examples += f"\n--- Example test from {test_name} ---\n{stdout[:1500]}\n"
                except Exception:
                    pass

        prompt = (
            f"You are a test engineer. Write a Python validation script that tests whether "
            f"the following bug fix is correct.\n\n"
            f"BUG REPORT:\n{self.problem[:3000]}\n\n"
            f"PATCH DIFF:\n{patch_diff[:3000]}\n\n"
        )
        if test_examples:
            prompt += f"EXAMPLE TEST PATTERNS FROM THIS REPO:\n{test_examples}\n\n"

        prompt += (
            "Write a standalone Python script that:\n"
            "1. Imports the affected module(s)\n"
            "2. Tests the EXACT behavior described in the bug report\n"
            "3. Uses assert statements with clear error messages\n"
            "4. Exits with code 0 if the fix is correct, code 1 if the bug still exists\n"
            "5. Does NOT use unittest or pytest frameworks — just plain asserts and sys.exit\n\n"
            "Return ONLY the Python code, no markdown fences or explanation."
        )

        try:
            resp = self.model.invoke([
                SystemMessage(content="You write concise, focused Python test scripts. Return ONLY executable Python code."),
                HumanMessage(content=prompt),
            ])
            code = resp.content.strip()
            # Strip markdown fences if present
            if code.startswith("```python"):
                code = code[len("```python"):].strip()
            if code.startswith("```"):
                code = code[3:].strip()
            if code.endswith("```"):
                code = code[:-3].strip()
            if not code or len(code) < 20:
                return None
            return code
        except Exception as e:
            self.logger.warning(f"[Reproducer] LLM validation test generation failed: {e}")
            return None

    def validate_patch(self) -> Dict[str, Any]:
        """
        Validate a patch by running reproduction test and regression tests after patch.
        Should be called after patch has been applied.
        """
        results = {
            "reproduction_after_patch": None,
            "regression_tests_after": None,
            "validation_status": "unknown"
        }

        if not self.docker_env:
            self.logger.error("Docker environment not available for validation")
            return results

        # Run reproduction test (should now pass = exit 0)
        script = self.shared_context.get_reproducer_context().get("reproduction_script")
        if script:
            escaped_code = script.replace("'", "'\"'\"'")
            cmd = f"cd /testbed && python3 -c '{escaped_code}' 2>&1"
            returncode, stdout, stderr = self.docker_env.run_command(cmd, timeout=60)

            if returncode == 0:
                results["reproduction_after_patch"] = "fixed"
                self.logger.info("Reproduction test passed after patch (bug fixed)")
            else:
                results["reproduction_after_patch"] = "still_failing"
                self.logger.warning("Reproduction test still failing after patch")

        # Run regression tests after patch
        if self.available_regression_tests:
            self.logger.info("Running regression tests after patch...")
            after_results = self.run_regression_tests("after")
            results["regression_tests_after"] = after_results

            # Determine validation status
            if after_results["failed"] == 0 and after_results["errors"] == 0:
                if results["reproduction_after_patch"] == "fixed":
                    results["validation_status"] = "PASSED"
                else:
                    results["validation_status"] = "PARTIAL"  # Regression OK but reproduction failing
            else:
                results["validation_status"] = "FAILED"  # Regressions introduced
        else:
            # No regression tests, base only on reproduction
            if results["reproduction_after_patch"] == "fixed":
                results["validation_status"] = "PASSED"

        self.shared_context.add_trajectory_step(
            "reproducer", "validate_patch", json.dumps(results),
            {"validation_status": results["validation_status"]}
        )

        return results
