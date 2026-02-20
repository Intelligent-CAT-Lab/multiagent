# agents/localizer_agent.py
from __future__ import annotations
from pathlib import Path
import time
import fnmatch
import logging
from typing import Any, Dict, List, Optional
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from .logging_utils import DetailedLogger
from .docker_env import DockerEnvironment
from .context_sharing import SharedContextManager, AgentMessageBus
from .prompt_loader import get_localizer_prompt, get_analyze_issue_prompt
from .context_window import SlidingWindowManager, create_window_manager

class LocalizerAgent:
    def __init__(
        self,
        repo_path: str,
        commit: str,
        problem: str,
        repo_files: List[str],
        repo_structure: Dict[str, Any],
        max_steps=10,
        log_path="localizer_agent.log",
        log_dir: str = "logs",  # directory for detailed JSONL logs
        plan: Optional[str] = None,
        instance_id: str = "unknown",
        shared_docker_id: Optional[str] = None,  # shared container ID
        model_name: str = "anthropic:claude-sonnet-4-20250514",  # model to use
        max_cost: float = 2.0,  # maximum cost per instance in USD
        enable_sliding_window: bool = True,  # Enable sliding window context management
        enable_prompt_caching: bool = True,  # Enable Anthropic prompt caching
        message_bus: Optional[AgentMessageBus] = None,  # Real-time inter-agent communication
    ):
        self.repo_path = Path(repo_path)
        self.commit = commit
        self.problem = problem
        self.repo_files = repo_files
        self.repo_structure = repo_structure
        self.max_steps = max_steps
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(exist_ok=True, parents=True)
        self.instance_id = instance_id
        self.shared_docker_id = shared_docker_id  # Use shared container
        self.model_name = model_name
        self.message_bus = message_bus  # Real-time inter-agent communication
        self._last_bus_check_time = 0.0  # Track when we last checked for messages
        self.enable_sliding_window = enable_sliding_window
        self.enable_prompt_caching = enable_prompt_caching

        # Docker environment for file operations
        self.docker_env = None
        self.owns_docker = False  # Track if we own the docker env

        # Sliding window manager for context management
        self.window_manager: Optional[SlidingWindowManager] = None
        if enable_sliding_window:
            self.window_manager = create_window_manager(
                model_name=model_name,
                enable_prompt_caching=enable_prompt_caching,
                summarization_threshold=0.85,
                min_recent_turns=3,
            )

        # Initialize both simple and detailed logging
        with open(self.log_path, "w") as f:
            f.write(f"[LocalizerAgent] {time.ctime()}\n")

        self.detailed_log = DetailedLogger("localizer", instance_id, log_dir=log_dir, model_name=model_name, max_cost=max_cost)
        self.logger = logging.getLogger(f"LocalizerAgent.{instance_id}")

        # Shared context for inter-agent communication
        self.shared_context = SharedContextManager.get_instance(instance_id, log_dir)

        # Tools
        self.get_tree = self._make_get_tree()
        self.find_files = self._make_find_files()
        self.grep_content = self._make_grep_content()
        self.view_dir = self._make_view_dir()
        self.view_file = self._make_view_file()
        self.run_tests = self._make_run_tests()
        self.query_agents = self._make_query_agents()
        self.analyze_issue = self._make_analyze_issue()
        self.trace_call_chain = self._make_trace_call_chain()
        self.share_findings = self._make_share_findings()
        self.check_findings = self._make_check_findings()

        self.model = init_chat_model(model_name)
        all_tools = [self.get_tree, self.find_files, self.grep_content, self.view_dir, self.view_file, self.run_tests, self.query_agents, self.analyze_issue, self.trace_call_chain, self.share_findings, self.check_findings]
        self.model_with_tools = self.model.bind_tools(all_tools)

        # Build comprehensive system prompt with plan adherence enforcement
        system_prompt = get_localizer_prompt(
            "system_prompt",
            repo_path=self.repo_path,
            commit=self.commit,
            problem=self.problem
        )
        if not system_prompt:
            raise ValueError("Missing localizer.system_prompt in prompts.yaml")

        # Initialize messages with sliding window if enabled
        if self.window_manager:
            self.window_manager.set_system_message(system_prompt)

            if plan:
                plan_injection = get_localizer_prompt("plan_injection", plan=plan)
                if not plan_injection:
                    raise ValueError("Missing localizer.plan_injection in prompts.yaml")
                self.window_manager.set_plan_message(plan_injection)
            else:
                no_plan_msg = get_localizer_prompt("no_plan_message")
                if not no_plan_msg:
                    raise ValueError("Missing localizer.no_plan_message in prompts.yaml")
                self.window_manager.set_plan_message(no_plan_msg)

            # Messages property will be computed from window manager
            self.messages = self.window_manager.get_messages()
        else:
            # Original message list (no sliding window)
            self.messages = [
                SystemMessage(content=system_prompt),
            ]
            if plan:
                plan_injection = get_localizer_prompt("plan_injection", plan=plan)
                if not plan_injection:
                    raise ValueError("Missing localizer.plan_injection in prompts.yaml")
                self.messages.append(HumanMessage(plan_injection))
            else:
                no_plan_msg = get_localizer_prompt("no_plan_message")
                if not no_plan_msg:
                    raise ValueError("Missing localizer.no_plan_message in prompts.yaml")
                self.messages.append(HumanMessage(no_plan_msg))

    # ------------------- Tools -------------------
    def _make_get_tree(self):
        struct = self.repo_structure
        def walk(p):
            if p in ("", "."):
                return struct
            # Try direct key lookup first
            if p in struct:
                return struct[p]
            # Try path-based navigation
            node = struct
            for part in Path(p).parts:
                if isinstance(node, dict):
                    node = node.get(part)
                else:
                    return None
                if node is None:
                    return None
            return node

        @tool
        def get_tree(path="."):
            """Get the directory tree structure at the given path.

            Use paths relative to the repository root (e.g., 'django/db/models').
            To view file contents, use view_file with the same relative path.
            """
            node = walk(path)
            if node is None:
                return f"Path '{path}' not found. Use view_file('{path}') to read it as a source file."
            if isinstance(node, str):
                return node
            if isinstance(node, list):
                return "\n".join(str(item) for item in node[:50])
            if isinstance(node, dict):
                children = []
                for n, ch in sorted(node.items()):
                    children.append(n + ("/" if isinstance(ch, dict) else ""))
                return "\n".join(children)
            return str(node)

        return get_tree

    def _make_find_files(self):
        files = self.repo_files
        @tool
        def find_files(pattern: str):
            """Find files matching the given pattern (supports wildcards and substring search)."""
            hits = [f for f in files if fnmatch.fnmatch(f, pattern)]
            if not hits:
                pattern = pattern.lower()
                hits = [f for f in files if pattern in f.lower()]
            return "\n".join(hits) if hits else "[none]"
        return find_files

    def _make_grep_content(self):
        agent = self  # Reference to self for Docker access
        @tool
        def grep_content(pattern: str, file_pattern: str = "*.py"):
            """Search for a pattern in file CONTENTS using grep. Returns matching files and line numbers.

            Args:
                pattern: The text/regex pattern to search for (e.g., function name, class name, error message)
                file_pattern: File glob pattern to search in (default: *.py)

            Example: grep_content("def separability_matrix") to find where a function is defined.
            """
            if agent.docker_env is None:
                return f"[ERROR] Docker environment not initialized"

            # Use grep to search file contents in Docker
            # -r recursive, -n line numbers, -l list files only for initial search
            cmd = f"cd /testbed && grep -rn --include='{file_pattern}' '{pattern}' . 2>/dev/null | head -50"
            returncode, stdout, stderr = agent.docker_env.run_command(cmd, timeout=30)

            if returncode != 0 or not stdout.strip():
                return f"[No matches found for '{pattern}' in {file_pattern} files]"

            # Format output nicely
            lines = stdout.strip().split('\n')
            result = f"[Found {len(lines)} matches for '{pattern}']\n"
            result += "\n".join(lines[:50])  # Limit to 50 matches
            if len(lines) > 50:
                result += f"\n... and {len(lines) - 50} more matches"
            return result
        return grep_content

    def _make_view_dir(self):
        agent = self  # Reference to self for Docker access
        @tool
        def view_directory(path="."):
            """View the contents of a directory."""
            if agent.docker_env is None:
                return f"[ERROR] Docker environment not initialized"

            # Ensure path is relative to /testbed
            if path.startswith("/testbed"):
                full_path = path
            elif path.startswith("/"):
                full_path = f"/testbed{path}"
            else:
                full_path = f"/testbed/{path}"

            returncode, stdout, stderr = agent.docker_env.run_command(f"ls -la {full_path}")
            if returncode != 0:
                return f"[ERROR] {stderr or stdout}"
            return stdout
        return view_directory

    def _make_view_file(self):
        agent = self  # Reference to self for Docker access
        @tool
        def view_file(path: str, max_lines=200):
            """View the contents of a file (up to max_lines, capped at 800)."""
            if agent.docker_env is None:
                return f"[ERROR] Docker environment not initialized"

            # Cap max_lines to prevent excessive token usage
            max_lines = min(max_lines, 800)

            # Ensure path is relative to /testbed
            if path.startswith("/testbed"):
                full_path = path
            elif path.startswith("/"):
                full_path = f"/testbed{path}"
            else:
                full_path = f"/testbed/{path}"

            # Check if file exists and is a file (not directory)
            returncode, stdout, stderr = agent.docker_env.run_command(f"test -f {full_path} && echo 'file' || (test -d {full_path} && echo 'dir' || echo 'notfound')")
            check_result = stdout.strip()

            if check_result == "notfound":
                return f"[ERROR] File not found: {path}"
            if check_result == "dir":
                return f"[ERROR] {path} is a directory, not a file. Use get_tree or view_directory instead."

            # Read file with head to limit lines
            returncode, stdout, stderr = agent.docker_env.run_command(f"head -n {max_lines} {full_path}")
            if returncode != 0:
                return f"[ERROR] Cannot read {path}: {stderr}"

            # Get total line count
            _, count_stdout, _ = agent.docker_env.run_command(f"wc -l < {full_path}")
            total_lines = int(count_stdout.strip()) if count_stdout.strip().isdigit() else max_lines

            lines = stdout.splitlines()
            result = f"[{path}] (showing {len(lines)}/{total_lines} lines)\n" + stdout
            if total_lines > max_lines:
                result += f"\n... ({total_lines - max_lines} more lines)"
            return result
        return view_file

    def _make_run_tests(self):
        """Create tool for running regression tests."""
        agent = self
        @tool
        def run_tests(test_path: str):
            """Run regression tests for a specific test file or directory.

            Args:
                test_path: Path to test file or directory (e.g., 'tests/test_foo.py')

            Returns:
                Test output (last 80 lines, truncated to 3000 chars)
            """
            if agent.docker_env is None:
                return "[ERROR] Docker environment not initialized"
            iid = agent.instance_id.lower()
            if iid.startswith("django"):
                base = "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1"
            elif iid.startswith("sympy"):
                base = "./bin/test -C --verbose"
            elif iid.startswith("sphinx"):
                base = "tox --current-env -epy39 -v --"
            else:
                base = "python -m pytest -xvs"
            cmd = f"cd /testbed && {base} {test_path} 2>&1 | tail -80"
            agent.logger.info(f"[Localizer] Running tests: {cmd}")
            returncode, stdout, stderr = agent.docker_env.run_command(cmd, timeout=120)
            output = stdout or stderr or "(no output)"
            if len(output) > 3000:
                output = output[-3000:]
            status = "PASSED" if returncode == 0 else "FAILED"
            return f"[Tests {status} (exit code {returncode})]\n{output}"
        return run_tests

    def _make_query_agents(self):
        """Create tool for querying other agents' context."""
        agent = self
        @tool
        def query_agents(agent_name: str = "all"):
            """Query what other agents have found so far.

            Args:
                agent_name: Which agent to query - "reproducer", "patch_editor", or "all"

            Returns context from the specified agent(s) including:
            - Files they've examined
            - Issues they've found
            - Patches they've attempted

            Use this to coordinate your work and avoid duplicating effort.
            """
            context_parts = []

            if agent_name in ("all", "reproducer"):
                rep_ctx = agent.shared_context.get_reproducer_context()
                if rep_ctx.get("status") != "not_started":
                    context_parts.append(f"=== Reproducer Agent ({rep_ctx.get('status', 'unknown')}) ===")
                    if rep_ctx.get("reproduction_result"):
                        context_parts.append(f"Reproduction result: {rep_ctx['reproduction_result']}")
                    if rep_ctx.get("reproduction_script"):
                        context_parts.append(f"Script: {rep_ctx['reproduction_script'][:500]}...")
                    if rep_ctx.get("expected_behavior"):
                        context_parts.append(f"Expected: {rep_ctx['expected_behavior']}")
                    if rep_ctx.get("actual_behavior"):
                        context_parts.append(f"Actual: {rep_ctx['actual_behavior']}")
                else:
                    context_parts.append("=== Reproducer Agent: Not started yet ===")

            if agent_name in ("all", "patch_editor"):
                pe_ctx = agent.shared_context.get_patch_editor_context()
                if pe_ctx.get("status") != "not_started":
                    context_parts.append(f"\n=== Patch Editor Agent ({pe_ctx.get('status', 'unknown')}) ===")
                    if pe_ctx.get("modified_files"):
                        files = [m.get("file", "?") for m in pe_ctx["modified_files"]]
                        context_parts.append(f"Modified files: {', '.join(files)}")
                    if pe_ctx.get("attempts"):
                        context_parts.append(f"Edit attempts: {len(pe_ctx['attempts'])}")
                else:
                    context_parts.append("\n=== Patch Editor Agent: Not started yet ===")

            # Also show communication messages
            messages = agent.shared_context.get_messages_for("localizer")
            if messages:
                context_parts.append(f"\n=== Messages for Localizer ({len(messages)}) ===")
                for msg in messages[-5:]:  # Last 5 messages
                    context_parts.append(f"  [{msg.get('from', '?')}]: {msg.get('message', '')[:200]}")

            return "\n".join(context_parts) if context_parts else "No context available from other agents yet."
        return query_agents

    def _make_trace_call_chain(self):
        """Create tool for tracing call chains of a function."""
        agent = self
        @tool
        def trace_call_chain(function_name: str, file_path: str = "") -> str:
            """Trace call chain for a function — shows where it's defined, what it calls, and what calls it.

            Args:
                function_name: Name of the function to trace (e.g., 'as_sql', 'validate')
                file_path: Optional file path where the function is defined (speeds up search)

            Returns:
                Formatted call chain showing definition location, callees, callers, and callers-of-callers
            """
            import re as _re

            if agent.docker_env is None:
                return "[ERROR] Docker environment not initialized"

            results = [f"=== CALL CHAIN: {function_name} ==="]

            # Step 1: Find definition
            def_file = file_path
            if not def_file:
                returncode, stdout, _ = agent.docker_env.run_command(
                    f"cd /testbed && grep -rn --include='*.py' 'def {function_name}' . 2>/dev/null | grep -v test | head -10",
                    timeout=30
                )
                if returncode == 0 and stdout.strip():
                    lines = stdout.strip().split('\n')
                    results.append("Defined in:")
                    for line in lines[:5]:
                        results.append(f"  {line.lstrip('./')}")
                    def_file = lines[0].split(':')[0].lstrip('./')
                else:
                    results.append(f"Definition not found for '{function_name}'")
                    return "\n".join(results)
            else:
                results.append(f"Defined in: {def_file}")

            # Step 2: Extract callees
            if def_file:
                full_path = f"/testbed/{def_file}" if not def_file.startswith("/") else def_file
                returncode, stdout, _ = agent.docker_env.run_command(
                    f"grep -n 'def {function_name}' {full_path} 2>/dev/null | head -1",
                    timeout=10
                )
                if returncode == 0 and stdout.strip():
                    try:
                        line_num = int(stdout.split(':')[0])
                        returncode, body, _ = agent.docker_env.run_command(
                            f"sed -n '{line_num},{line_num + 80}p' {full_path}",
                            timeout=10
                        )
                        if returncode == 0 and body:
                            calls = set(_re.findall(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', body))
                            builtins_set = {'print', 'len', 'str', 'int', 'float', 'list', 'dict', 'set',
                                          'tuple', 'range', 'enumerate', 'isinstance', 'hasattr', 'getattr',
                                          'setattr', 'super', 'type', 'bool', 'any', 'all', 'zip', 'map',
                                          'filter', 'sorted', 'reversed', 'min', 'max', 'sum', 'abs',
                                          'format', 'repr', 'id', 'hash', 'callable', 'iter', 'next',
                                          'open', 'property', 'staticmethod', 'classmethod', 'def', 'if',
                                          'for', 'while', 'with', 'return', 'raise', 'import', 'from',
                                          'not', 'and', 'or', function_name}
                            calls = {c for c in calls if c not in builtins_set and len(c) > 2}
                            if calls:
                                results.append(f"Callees: -> {', '.join(sorted(calls)[:15])}")
                            else:
                                results.append("Callees: (none found)")
                    except (ValueError, IndexError):
                        pass

            # Step 3: Find callers
            returncode, stdout, _ = agent.docker_env.run_command(
                f"cd /testbed && grep -rn --include='*.py' '{function_name}(' . 2>/dev/null | grep -v 'def {function_name}' | grep -v test | head -20",
                timeout=30
            )
            callers = []
            caller_files = {}
            if returncode == 0 and stdout.strip():
                for line in stdout.strip().split('\n'):
                    parts = line.split(':')
                    if len(parts) >= 2:
                        cf = parts[0].lstrip('./')
                        line_no = parts[1] if parts[1].isdigit() else "0"
                        caller_files.setdefault(cf, []).append(line_no)

                for cf, line_nos in list(caller_files.items())[:5]:
                    full_cf = f"/testbed/{cf}" if not cf.startswith("/") else cf
                    for ln in line_nos[:2]:
                        returncode2, stdout2, _ = agent.docker_env.run_command(
                            f"head -n {ln} {full_cf} 2>/dev/null | grep -n 'def \\|class ' | tail -1",
                            timeout=10
                        )
                        if returncode2 == 0 and stdout2.strip():
                            match = _re.search(r'(?:def|class)\s+(\w+)', stdout2)
                            if match:
                                callers.append(f"{match.group(1)}() in {cf}")

            if callers:
                results.append(f"Callers: <- {', '.join(set(callers)[:10])}")
            else:
                results.append("Callers: (none found in non-test code)")

            # Step 4: Callers-of-callers
            if callers:
                coc_results = []
                for caller_str in list(set(callers))[:3]:
                    caller_func = caller_str.split('(')[0]
                    returncode, stdout, _ = agent.docker_env.run_command(
                        f"cd /testbed && grep -rn --include='*.py' '{caller_func}(' . 2>/dev/null | grep -v 'def {caller_func}' | grep -v test | head -5",
                        timeout=15
                    )
                    if returncode == 0 and stdout.strip():
                        coc_files = set()
                        for line in stdout.strip().split('\n'):
                            coc_files.add(line.split(':')[0].lstrip('./'))
                        if coc_files:
                            coc_results.append(f"  {caller_func}() called from: {', '.join(list(coc_files)[:3])}")
                if coc_results:
                    results.append("Callers-of-callers:")
                    results.extend(coc_results)

            return "\n".join(results)
        return trace_call_chain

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
                agent.logger.info(f"[Localizer] analyze_issue result: {_json.dumps(result)[:300]}")
                return _json.dumps(result, indent=2)
            except Exception as e:
                agent.logger.warning(f"[Localizer] analyze_issue failed: {e}")
                return _json.dumps({"error": str(e), "files": [], "functions": [], "classes": [], "modules": [], "entry_point": ""})
        return analyze_issue_description

    def _make_share_findings(self):
        """Create tool for sharing findings with other agents via message bus."""
        agent = self
        @tool
        def share_findings(finding_type: str, data: str) -> str:
            """Share your findings with other agents (localizer, reproducer, patch_editor) in real-time.

            Call this whenever you discover important information that other agents could use:
            - After finding buggy files: finding_type="localized_files", data="file1.py, file2.py"
            - After finding buggy functions: finding_type="localized_functions", data="func1, func2 in file.py"

            Args:
                finding_type: Type of finding (localized_files, localized_functions)
                data: Description of what you found

            Returns:
                Confirmation message
            """
            if agent.message_bus:
                agent.message_bus.post("localizer", finding_type, data)
                return f"[Shared with other agents] {finding_type}: {data[:200]}"
            return "[No message bus available - findings not shared]"
        return share_findings

    def _make_check_findings(self):
        """Create tool for checking findings from other agents."""
        agent = self
        @tool
        def check_findings() -> str:
            """Check what other agents (reproducer, patch_editor) have discovered so far.

            Call this periodically to see if other agents have found useful information,
            such as test files, reproduction results, or files being modified.

            Returns:
                Messages from other agents, or empty if none available
            """
            if agent.message_bus:
                msgs = agent.message_bus.read_formatted(exclude_from="localizer")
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
            exclude_from="localizer",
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
            self.logger.info(f"[Localizer] Injected bus messages into context")

    # ------------------- Run loop -------------------
    def run(self):
        self.detailed_log.log_start({"max_steps": self.max_steps, "repo": str(self.repo_path)})

        # Update shared context status
        self.shared_context.update_localizer_status("in_progress")

        # Use shared Docker container if available, otherwise create new one
        if self.shared_docker_id:
            # Reuse existing container
            self.docker_env = DockerEnvironment(self.instance_id, timeout=600)
            self.docker_env.container_id = self.shared_docker_id  # Use shared container
            self.owns_docker = False
            self.logger.info(f"Using shared Docker container: {self.shared_docker_id[:12]}")
        else:
            # Create new container
            self.docker_env = DockerEnvironment(self.instance_id, timeout=600)
            self.docker_env.__enter__()
            self.owns_docker = True

            if not self.docker_env.container_id:
                self.logger.error("Failed to start Docker container for localizer")
                return {
                    "localizer_file": ["(not found)"],
                    "localizer_rationale": ["Docker container failed to start"],
                    "done_count": 1,
                }
            self.logger.info(f"Docker container started: {self.docker_env.container_id[:12]}")

        try:
            return self._run_loop()
        finally:
            # Only clean up if we own the docker env
            if self.owns_docker:
                self.docker_env.__exit__(None, None, None)
                self.logger.info("Docker container cleaned up")

    def _run_loop(self):
        """Internal run loop after Docker is initialized. Cost-only control."""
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

            # Get LLM response
            try:
                resp = self.model_with_tools.invoke(current_messages)

                # Log the LLM interaction (full content, no truncation)
                prompt_text = "\n".join([f"{m.type}: {m.content}" for m in current_messages[-3:]])
                response_text = resp.content if isinstance(resp.content, str) else str(resp.content)
                self.detailed_log.log_llm_call(prompt_text, response_text, {"step": step, "has_tools": bool(getattr(resp, "tool_calls", None))})

                # Check cost limit
                if self.detailed_log.should_stop():
                    self.logger.warning(f"Cost limit exceeded at step {step}, stopping early")
                    self._log_window_stats_on_exit()
                    return {
                        "localizer_file": ["(cost_limit_exceeded)"],
                        "localizer_rationale": [f"Cost limit (${self.detailed_log.max_cost:.2f}) exceeded"],
                        "done_count": 1,
                    }

            except Exception as e:
                self.logger.error(f"LLM call failed: {e}")
                self.detailed_log.log_error(e, f"Step {step}")
                break

            if getattr(resp, "tool_calls", None):
                tool_msgs = []
                for call in resp.tool_calls:
                    tool = {
                        self.get_tree.name: self.get_tree,
                        self.find_files.name: self.find_files,
                        self.grep_content.name: self.grep_content,
                        self.view_dir.name: self.view_dir,
                        self.view_file.name: self.view_file,
                        self.run_tests.name: self.run_tests,
                        self.query_agents.name: self.query_agents,
                        self.analyze_issue.name: self.analyze_issue,
                        self.trace_call_chain.name: self.trace_call_chain,
                        self.share_findings.name: self.share_findings,
                        self.check_findings.name: self.check_findings,
                    }.get(call["name"])

                    if tool:
                        try:
                            out = tool.invoke(call["args"])
                            self.detailed_log.log_tool_call(call["name"], call["args"], out)
                            self.logger.info(f"Tool {call['name']} called with {call['args']}")
                            tool_msgs.append(ToolMessage(out, tool_call_id=call["id"]))

                            # REAL-TIME CONTEXT SHARING: Update shared context after relevant tool calls
                            self._share_tool_findings(call["name"], call["args"], out)
                        except Exception as e:
                            error_msg = f"Tool error: {str(e)}"
                            self.logger.error(error_msg)
                            self.detailed_log.log_error(e, f"Tool {call['name']}")
                            tool_msgs.append(ToolMessage(error_msg, tool_call_id=call["id"]))
                    else:
                        self.logger.warning(f"Unknown tool: {call['name']}")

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

            # Look for FINAL: format (new) or File: format (old)
            if "FINAL:" in text or "File:" in text:
                # Extract files and rationale
                files = []
                rationale = ""

                if "FINAL:" in text:
                    final_part = text.split("FINAL:")[1].split("\n")[0]
                    files = [f.strip() for f in final_part.split(",") if f.strip()]
                    if "RATIONALE:" in text:
                        rationale = text.split("RATIONALE:")[1].strip()
                elif "File:" in text:
                    files = [text]
                    rationale = ""

                # Save to shared context
                for f in files:
                    self.shared_context.add_localizer_candidate(
                        file=f,
                        function=None,
                        confidence=0.8,
                        rationale=rationale
                    )
                self.shared_context.set_localizer_findings(rationale or f"Found files: {', '.join(files)}")

                result = {
                    "localizer_file": files if files else ["(not found)"],
                    "localizer_rationale": [rationale] if rationale else [""],
                    "done_count": 1,
                }
                self._log_window_stats_on_exit()
                self.detailed_log.log_result(result)
                self.logger.info(f"Localization complete: {files}")
                return result

            # Add response to message history
            if self.window_manager:
                self.window_manager.add_message(resp, increment_turn=True)
            else:
                self.messages.append(resp)

        # Should not reach here (cost check exits the loop), but safety fallback
        result = {
            "localizer_file": ["(not found)"],
            "localizer_rationale": ["Loop ended without result"],
            "done_count": 1,
        }
        self._log_window_stats_on_exit()
        self.detailed_log.log_result(result)
        self.logger.warning(f"Run loop ended at step {step} without finding files")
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

    def _share_tool_findings(self, tool_name: str, args: dict, output: str):
        """
        Share tool findings with other agents in real-time.
        Called after each tool execution to enable inter-agent communication.
        """
        try:
            # Track explored files when view_file is called
            if tool_name == "view_file":
                file_path = args.get("path", "")
                if file_path:
                    # Add to explored files in shared context
                    ctx = self.shared_context._load_context()
                    if file_path not in ctx["localizer"].get("explored_files", []):
                        ctx["localizer"]["explored_files"].append(file_path)
                        self.shared_context._save_context(ctx)
                        self.logger.debug(f"[RealTimeShare] Shared explored file: {file_path}")

            # Share grep findings when matches are found
            elif tool_name == "grep_content":
                pattern = args.get("pattern", "")
                if output and "matches" in output.lower() and "0 matches" not in output.lower():
                    # Found something interesting - share it
                    finding = f"Grep '{pattern}': {output[:200]}"
                    self.shared_context.send_message(
                        "localizer", "all",
                        f"FINDING: {finding}"
                    )
                    self.logger.debug(f"[RealTimeShare] Shared grep finding")

            # Share when find_files locates relevant files
            elif tool_name == "find_files":
                pattern = args.get("pattern", "")
                if output and "Found" in output:
                    self.shared_context.send_message(
                        "localizer", "all",
                        f"FINDING: Found files matching '{pattern}': {output[:300]}"
                    )
                    self.logger.debug(f"[RealTimeShare] Shared find_files result")

        except Exception as e:
            self.logger.warning(f"Failed to share tool findings: {e}")
