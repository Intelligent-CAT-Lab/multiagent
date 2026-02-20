# agents/patch_editor_agent.py
from __future__ import annotations
from pathlib import Path
import time
import logging
from typing import Any, Dict, List, Optional
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from .logging_utils import DetailedLogger
from .docker_env import DockerEnvironment
from .context_sharing import SharedContextManager, AgentMessageBus
from .prompt_loader import get_patch_editor_prompt, get_analyze_issue_prompt
from .context_window import SlidingWindowManager, create_window_manager

class PatchEditorAgent:
    def __init__(
        self,
        repo_path: str,
        commit: str,
        problem: str,
        repo_files: List[str],
        repo_structure: Dict[str, Any],
        max_steps=20,
        log_path="patch_editor.log",
        log_dir: str = "logs",  # Directory for detailed JSONL logs
        plan: Optional[str] = None,
        instance_id: str = "unknown",
        shared_docker_id: Optional[str] = None,  # Shared container ID
        model_name: str = "anthropic:claude-sonnet-4-20250514",  # model to use
        max_cost: float = 2.0,  # maximum cost per instance in USD
        enable_sliding_window: bool = True,  # Enable sliding window context management
        enable_prompt_caching: bool = True,  # Enable Anthropic prompt caching
        message_bus: Optional[AgentMessageBus] = None,  # Real-time inter-agent communication
    ):
        self.repo_path = Path(repo_path)
        self.repo_files = repo_files
        self.repo_structure = repo_structure
        self.commit = commit
        self.problem = problem
        self.max_steps = max_steps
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
                min_recent_turns=4,  # Keep more turns for patch editor (needs edit context)
            )

        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(exist_ok=True, parents=True)
        with open(self.log_path, "w") as f:
            f.write(f"[PatchEditorAgent] {time.ctime()}\n")

        # Initialize detailed logging
        self.detailed_log = DetailedLogger("patch_editor", instance_id, log_dir=log_dir, model_name=model_name, max_cost=max_cost)
        self.logger = logging.getLogger(f"PatchEditorAgent.{instance_id}")

        # Shared context for inter-agent communication
        self.shared_context = SharedContextManager.get_instance(instance_id, log_dir)

        # tools
        self.get_tree = self._make_get_tree()
        self.view_file = self._make_view_file()
        self.edit_file = self._make_edit_file()
        self.view_function = self._make_view_function()
        self.search_in_file = self._make_search_in_file()
        self.run_tests = self._make_run_tests()
        self.query_agents = self._make_query_agents()
        self.analyze_issue = self._make_analyze_issue()
        self.trace_call_chain = self._make_trace_call_chain()
        self.share_findings = self._make_share_findings()
        self.check_findings = self._make_check_findings()

        self.model = init_chat_model(model_name)
        all_tools = [self.get_tree, self.view_file, self.edit_file, self.view_function, self.search_in_file, self.run_tests, self.query_agents, self.analyze_issue, self.trace_call_chain, self.share_findings, self.check_findings]
        self.model_with_tools = self.model.bind_tools(all_tools)

        # Build comprehensive system prompt with plan adherence enforcement
        system_prompt = get_patch_editor_prompt(
            "system_prompt",
            repo_path=self.repo_path,
            commit=self.commit,
            problem=self.problem
        )
        if not system_prompt:
            raise ValueError("Missing patch_editor.system_prompt in prompts.yaml")

        # Initialize messages with sliding window if enabled
        if self.window_manager:
            self.window_manager.set_system_message(system_prompt)

            if plan:
                plan_injection = get_patch_editor_prompt("plan_injection", plan=plan)
                if not plan_injection:
                    raise ValueError("Missing patch_editor.plan_injection in prompts.yaml")
                self.window_manager.set_plan_message(plan_injection)
            else:
                no_plan_msg = get_patch_editor_prompt("no_plan_message")
                if not no_plan_msg:
                    raise ValueError("Missing patch_editor.no_plan_message in prompts.yaml")
                self.window_manager.set_plan_message(no_plan_msg)

            # Messages property will be computed from window manager
            self.messages = self.window_manager.get_messages()
        else:
            # Original message list (no sliding window)
            self.messages = [
                SystemMessage(content=system_prompt),
            ]
            if plan:
                plan_injection = get_patch_editor_prompt("plan_injection", plan=plan)
                if not plan_injection:
                    raise ValueError("Missing patch_editor.plan_injection in prompts.yaml")
                self.messages.append(HumanMessage(plan_injection))
            else:
                no_plan_msg = get_patch_editor_prompt("no_plan_message")
                if not no_plan_msg:
                    raise ValueError("Missing patch_editor.no_plan_message in prompts.yaml")
                self.messages.append(HumanMessage(no_plan_msg))

    def _generate_unified_diff(self) -> str:
        """
        Generate a unified diff for all changes made in the repository.
        Returns the diff as a string in unified format.
        Uses Docker to run git diff inside the container.

        Three-level fallback:
        1. git diff --unified=3 (unstaged changes)
        2. git diff HEAD --unified=3 (staged changes)
        3. git status --porcelain + per-file diffs (diagnostic)
        """
        if self.docker_env is None:
            self.logger.error("Docker environment not initialized for git diff")
            return ""

        try:
            # Level 1: unstaged changes
            returncode, stdout, stderr = self.docker_env.run_command(
                "cd /testbed && git diff --unified=3",
                timeout=60
            )
            if returncode == 0 and stdout.strip():
                self.logger.info(f"Generated unified diff via git diff ({len(stdout)} bytes)")
                return stdout

            # Level 2: staged changes (in case edits were staged)
            self.logger.info("git diff empty, trying git diff HEAD...")
            returncode, stdout, stderr = self.docker_env.run_command(
                "cd /testbed && git diff HEAD --unified=3",
                timeout=60
            )
            if returncode == 0 and stdout.strip():
                self.logger.info(f"Generated unified diff via git diff HEAD ({len(stdout)} bytes)")
                return stdout

            # Level 3: diagnostic - check git status and diff individual files
            self.logger.warning("git diff and git diff HEAD both empty, trying per-file diagnostics...")
            returncode, status_out, _ = self.docker_env.run_command(
                "cd /testbed && git status --porcelain",
                timeout=30
            )
            if returncode == 0 and status_out.strip():
                self.logger.info(f"git status shows changes:\n{status_out.strip()}")
                # Try to diff each changed file individually
                diff_parts = []
                for line in status_out.strip().split('\n'):
                    line = line.strip()
                    if line and len(line) > 3:
                        filepath = line[2:].strip()
                        # Remove rename arrow if present
                        if ' -> ' in filepath:
                            filepath = filepath.split(' -> ')[-1]
                        rc, fdiff, _ = self.docker_env.run_command(
                            f"cd /testbed && git diff --unified=3 -- '{filepath}' 2>/dev/null || git diff HEAD --unified=3 -- '{filepath}' 2>/dev/null",
                            timeout=30
                        )
                        if rc == 0 and fdiff.strip():
                            diff_parts.append(fdiff)
                if diff_parts:
                    combined = "\n".join(diff_parts)
                    self.logger.info(f"Generated unified diff via per-file fallback ({len(combined)} bytes)")
                    return combined

            self.logger.warning("No changes detected by any diff strategy")
            return ""

        except Exception as e:
            self.logger.error(f"Failed to generate unified diff: {e}")
            return ""

    # ---------------- tools ----------------
    def _make_get_tree(self):
        struct = self.repo_structure
        @tool
        def get_tree(path="."):
            """Get the directory tree structure at the given path.

            Use paths relative to the repository root (e.g., 'django/db/models').
            The repo tree shows the project file layout.
            To view file contents, use view_file with the same relative path.
            """
            # Top-level: show curated analysis sections
            if path in ("", "."):
                sections = []
                # Show relevant files directly as a list
                rel_files = struct.get("relevant_files", [])
                if rel_files:
                    sections.append("=== RELEVANT FILES (use view_file to read these) ===")
                    for f in rel_files[:30]:
                        sections.append(f"  {f}")
                # Show repo tree if available
                repo_tree = struct.get("repo_tree", "")
                if repo_tree:
                    sections.append("")
                    sections.append(repo_tree)
                # Show function info
                funcs = struct.get("functions_in_files", {})
                if funcs:
                    sections.append("")
                    sections.append("=== FUNCTIONS IN FILES ===")
                    for filepath, func_list in list(funcs.items())[:15]:
                        if isinstance(func_list, list):
                            sections.append(f"  {filepath}: {', '.join(str(f) for f in func_list[:10])}")
                        elif isinstance(func_list, dict):
                            sections.append(f"  {filepath}: {', '.join(list(func_list.keys())[:10])}")
                        else:
                            sections.append(f"  {filepath}: {func_list}")
                # Show grep matches summary
                grep = struct.get("grep_matches", {})
                if grep:
                    sections.append("")
                    sections.append("=== GREP MATCHES ===")
                    for pattern, matches in list(grep.items())[:10]:
                        if isinstance(matches, list):
                            sections.append(f"  '{pattern}': {len(matches)} matches")
                        elif isinstance(matches, dict):
                            sections.append(f"  '{pattern}': {len(matches)} files")
                        else:
                            sections.append(f"  '{pattern}': {matches}")
                if not sections:
                    sections.append("No repository structure available. Use view_file with file paths to read source code.")
                sections.append("")
                sections.append("TIP: Use view_file('path/to/file.py') to read any source file.")
                return "\n".join(sections)

            # Navigate into a specific metadata section
            node = struct.get(path)
            if node is None:
                return f"Path '{path}' not found in repository structure. Use view_file('{path}') to read it as a source file."
            if isinstance(node, str):
                return node
            if isinstance(node, list):
                return "\n".join(str(item) for item in node[:50])
            if isinstance(node, dict):
                return "\n".join([k + ("/" if isinstance(v, dict) else "") for k, v in node.items()])
            return str(node)
        return get_tree

    def _make_view_file(self):
        agent = self  # Reference to self for Docker access
        @tool
        def view_file(path: str, max_lines=200):
            """View the contents of a file (up to max_lines, capped at 2000 for patch editing)."""
            if agent.docker_env is None:
                return f"[ERROR] Docker environment not initialized"

            # Cap max_lines to prevent excessive token usage
            # Patch editor gets higher cap (2000) since it needs more context for editing
            max_lines = min(max_lines, 2000)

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
                return f"[ERROR] {path} is a directory, not a file. Use get_tree to view directory contents."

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
                result += f"\n... ({total_lines - max_lines} more lines. Use larger max_lines or search for specific function)"
            return result
        return view_file

    def _make_edit_file(self):
        agent = self  # Reference to self for Docker access
        @tool
        def edit_file(path: str, before: str, after: str):
            """Edit a file by replacing 'before' text with 'after' text."""
            if agent.docker_env is None:
                return f"[ERROR] Docker environment not initialized"

            # Ensure path is relative to /testbed
            if path.startswith("/testbed"):
                full_path = path
            elif path.startswith("/"):
                full_path = f"/testbed{path}"
            else:
                full_path = f"/testbed/{path}"

            # Check if file exists
            returncode, stdout, stderr = agent.docker_env.run_command(f"test -f {full_path} && echo 'exists' || echo 'notfound'")
            if stdout.strip() == "notfound":
                return f"[ERROR] File not found: {path}"

            # Read file content
            returncode, file_content, stderr = agent.docker_env.run_command(f"cat {full_path}")
            if returncode != 0:
                return f"[ERROR] Cannot read {path}: {stderr}"

            # Count occurrences and replace
            count = file_content.count(before)
            if count == 0:
                # Provide helpful error message with context
                error_msg = f"[ERROR] Text to replace not found in {path}.\n"

                # Check for common issues
                before_lines = before.strip().split('\n')
                first_line = before_lines[0].strip() if before_lines else ""

                if first_line:
                    # Search for the first line to help debug
                    if first_line in file_content:
                        error_msg += f"HINT: The first line '{first_line[:60]}...' WAS found in the file.\n"
                        error_msg += "The issue may be:\n"
                        error_msg += "  - Extra/missing whitespace or indentation\n"
                        error_msg += "  - Line ending differences\n"
                        error_msg += "  - Missing or extra lines in your 'before' text\n"
                    else:
                        # Try to find similar content
                        key_words = [w for w in first_line.split() if len(w) > 3][:3]
                        for word in key_words:
                            if word in file_content:
                                # Find context around the word
                                idx = file_content.find(word)
                                start = max(0, idx - 50)
                                end = min(len(file_content), idx + 100)
                                context = file_content[start:end].replace('\n', '\\n')
                                error_msg += f"HINT: Found '{word}' in file. Context: ...{context}...\n"
                                break
                        else:
                            error_msg += "HINT: None of the key terms from your 'before' text were found.\n"
                            error_msg += "Make sure you're editing the correct file and the code hasn't changed.\n"

                return error_msg

            new_content = file_content.replace(before, after)

            # Write updated content back to file using base64 + stdin piping
            # (avoids heredoc corruption AND OS ARG_MAX 'Argument list too long' errors)
            import base64
            encoded = base64.b64encode(new_content.encode('utf-8')).decode('ascii')
            write_cmd = f"base64 -d > '{full_path}'"
            returncode, stdout, stderr = agent.docker_env.run_command_with_stdin(write_cmd, input_data=encoded)
            if returncode != 0:
                return f"[ERROR] Failed to write {path}: {stderr}"

            # Verify write: check that written file size matches expected
            expected_size = len(new_content.encode('utf-8'))
            returncode, size_stdout, _ = agent.docker_env.run_command(f"wc -c < '{full_path}'")
            if returncode == 0 and size_stdout.strip().isdigit():
                actual_size = int(size_stdout.strip())
                if actual_size != expected_size:
                    agent.logger.warning(
                        f"[edit_file] Write verification MISMATCH for {path}: "
                        f"expected {expected_size} bytes, got {actual_size} bytes"
                    )
                    return f"[WARNING] File write may be corrupted for {path} (expected {expected_size} bytes, got {actual_size}). Replaced {count} occurrences but verify the result."

            return f"Replaced {count} occurrences in {path}"
        return edit_file

    def _make_view_function(self):
        agent = self  # Reference to self for Docker access
        @tool
        def view_function(path: str, function_name: str):
            """Extract and view a specific function or class from a file.

            Args:
                path: Path to the file
                function_name: Name of the function or class to extract

            This is useful when you know the function name but the file is large.
            """
            if agent.docker_env is None:
                return f"[ERROR] Docker environment not initialized"

            # Ensure path is relative to /testbed
            if path.startswith("/testbed"):
                full_path = path
            elif path.startswith("/"):
                full_path = f"/testbed{path}"
            else:
                full_path = f"/testbed/{path}"

            # Check if file exists
            returncode, stdout, stderr = agent.docker_env.run_command(f"test -f {full_path} && echo 'exists' || echo 'notfound'")
            if stdout.strip() == "notfound":
                return f"[ERROR] File not found: {path}"

            # Use grep to find function/class definition with context
            # First find the line number of the definition
            cmd = f"grep -n 'def {function_name}\\|class {function_name}' {full_path} | head -1"
            returncode, stdout, stderr = agent.docker_env.run_command(cmd)

            if not stdout.strip():
                return f"[ERROR] Function/class '{function_name}' not found in {path}"

            # Extract line number
            try:
                line_num = int(stdout.split(':')[0])
            except (ValueError, IndexError):
                return f"[ERROR] Could not parse line number from: {stdout}"

            # Get context: 5 lines before and 100 lines after (typical function length)
            start_line = max(1, line_num - 5)
            end_line = line_num + 100

            cmd = f"sed -n '{start_line},{end_line}p' {full_path}"
            returncode, content, stderr = agent.docker_env.run_command(cmd)

            if returncode != 0:
                return f"[ERROR] Cannot read {path}: {stderr}"

            return f"[{path}] Function/class '{function_name}' (lines {start_line}-{end_line}):\n{content}"
        return view_function

    def _make_search_in_file(self):
        agent = self  # Reference to self for Docker access
        @tool
        def search_in_file(path: str, pattern: str):
            """Search for a pattern within a specific file and return matching lines with context.

            Args:
                path: Path to the file to search in
                pattern: Text or regex pattern to search for

            Returns matching lines with line numbers and surrounding context.
            """
            if agent.docker_env is None:
                return f"[ERROR] Docker environment not initialized"

            # Ensure path is relative to /testbed
            if path.startswith("/testbed"):
                full_path = path
            elif path.startswith("/"):
                full_path = f"/testbed{path}"
            else:
                full_path = f"/testbed/{path}"

            # Check if file exists
            returncode, stdout, stderr = agent.docker_env.run_command(f"test -f {full_path} && echo 'exists' || echo 'notfound'")
            if stdout.strip() == "notfound":
                return f"[ERROR] File not found: {path}"

            # Search with context (3 lines before and after)
            cmd = f"grep -n -C 3 '{pattern}' {full_path} 2>/dev/null | head -100"
            returncode, stdout, stderr = agent.docker_env.run_command(cmd)

            if returncode != 0 or not stdout.strip():
                return f"[No matches for '{pattern}' in {path}]"

            lines = stdout.strip().split('\n')
            result = f"[{path}] Found {len([l for l in lines if not l.startswith('--')])} matches for '{pattern}':\n"
            result += stdout
            return result
        return search_in_file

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
            agent.logger.info(f"[PatchEditor] Running tests: {cmd}")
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
                agent_name: Which agent to query - "localizer", "reproducer", or "all"

            Returns context from the specified agent(s) including:
            - Files they've identified as buggy (localizer)
            - Reproduction results (reproducer)
            - Call chains and rationale

            Use this to coordinate your work and focus on files identified by the localizer.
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
                    if loc_ctx.get("call_chains"):
                        context_parts.append(f"Call chains analyzed: {len(loc_ctx['call_chains'])}")
                else:
                    context_parts.append("=== Localizer Agent: Not started yet ===")

            if agent_name in ("all", "reproducer"):
                rep_ctx = agent.shared_context.get_reproducer_context()
                if rep_ctx.get("status") != "not_started":
                    context_parts.append(f"\n=== Reproducer Agent ({rep_ctx.get('status', 'unknown')}) ===")
                    if rep_ctx.get("reproduction_result"):
                        context_parts.append(f"Reproduction result: {rep_ctx['reproduction_result']}")
                    if rep_ctx.get("reproduction_script"):
                        context_parts.append(f"Script: {rep_ctx['reproduction_script'][:500]}...")
                    if rep_ctx.get("expected_behavior"):
                        context_parts.append(f"Expected: {rep_ctx['expected_behavior']}")
                    if rep_ctx.get("actual_behavior"):
                        context_parts.append(f"Actual: {rep_ctx['actual_behavior']}")
                else:
                    context_parts.append("\n=== Reproducer Agent: Not started yet ===")

            # Also show communication messages
            messages = agent.shared_context.get_messages_for("patch_editor")
            if messages:
                context_parts.append(f"\n=== Messages for PatchEditor ({len(messages)}) ===")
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
                agent.logger.info(f"[PatchEditor] analyze_issue result: {_json.dumps(result)[:300]}")
                return _json.dumps(result, indent=2)
            except Exception as e:
                agent.logger.warning(f"[PatchEditor] analyze_issue failed: {e}")
                return _json.dumps({"error": str(e), "files": [], "functions": [], "classes": [], "modules": [], "entry_point": ""})
        return analyze_issue_description

    def _make_share_findings(self):
        """Create tool for sharing findings with other agents via message bus."""
        agent = self
        @tool
        def share_findings(finding_type: str, data: str) -> str:
            """Share your findings with other agents (localizer, reproducer) in real-time.

            Call this when you have important information for other agents:
            - After generating a patch: finding_type="patch_generated", data="<unified diff>"
            - After identifying fix target: finding_type="fix_target", data="file.py:function_name"

            Args:
                finding_type: Type of finding (patch_generated, fix_target)
                data: Description or content of what you found

            Returns:
                Confirmation message
            """
            if agent.message_bus:
                agent.message_bus.post("patch_editor", finding_type, data)
                return f"[Shared with other agents] {finding_type}: {data[:200]}"
            return "[No message bus available - findings not shared]"
        return share_findings

    def _make_check_findings(self):
        """Create tool for checking findings from other agents."""
        agent = self
        @tool
        def check_findings() -> str:
            """Check what other agents (localizer, reproducer) have discovered so far.

            Call this to see if:
            - Localizer found specific buggy files/functions you should fix
            - Reproducer found test files and failure information
            - Reproducer tested your patch and has results

            Returns:
                Messages from other agents, or empty if none available
            """
            if agent.message_bus:
                msgs = agent.message_bus.read_formatted(exclude_from="patch_editor")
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
            exclude_from="patch_editor",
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
            self.logger.info(f"[PatchEditor] Injected bus messages into context")

    # ---------------- run ----------------
    def run(self):
        self.detailed_log.log_start({"max_steps": self.max_steps, "repo": str(self.repo_path)})

        # Update shared context status
        self.shared_context.update_patch_editor_status("in_progress")

        # Check context from other agents (localizer, reproducer)
        localizer_ctx = self.shared_context.get_localizer_context()
        if localizer_ctx.get("top_candidates"):
            self.logger.info(f"Using localizer context: {len(localizer_ctx['top_candidates'])} candidates")
            self.shared_context.send_message(
                "patch_editor", "localizer",
                f"Received {len(localizer_ctx['top_candidates'])} file candidates"
            )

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
                self.logger.error("Failed to start Docker container for patch editor")
                return {
                    "patch_editor_modified_file": ["(none)"],
                    "patch_editor_patch": ["Docker container failed to start"],
                    "patch_editor_unified_diff": [],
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
        modified_files = []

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
                        "patch_editor_modified_file": modified_files if modified_files else ["(cost_limit_exceeded)"],
                        "patch_editor_patch": [],
                        "patch_editor_unified_diff": [],
                        "done_count": 1,
                    }

            except Exception as e:
                self.logger.error(f"LLM call failed: {e}")
                self.detailed_log.log_error(e, f"Step {step}")
                break

            if getattr(resp, "tool_calls", None):
                msgs = []
                for c in resp.tool_calls:
                    fn = {
                        self.get_tree.name: self.get_tree,
                        self.view_file.name: self.view_file,
                        self.edit_file.name: self.edit_file,
                        self.view_function.name: self.view_function,
                        self.search_in_file.name: self.search_in_file,
                        self.run_tests.name: self.run_tests,
                        self.query_agents.name: self.query_agents,
                        self.analyze_issue.name: self.analyze_issue,
                        self.trace_call_chain.name: self.trace_call_chain,
                        self.share_findings.name: self.share_findings,
                        self.check_findings.name: self.check_findings,
                    }.get(c["name"])

                    if fn:
                        try:
                            out = fn.invoke(c["args"])
                            self.detailed_log.log_tool_call(c["name"], c["args"], out)
                            self.logger.info(f"Tool {c['name']} called with {c['args']}")

                            # Track modified files
                            if c["name"] == "edit_file" and "path" in c["args"]:
                                modified_files.append(c["args"]["path"])
                                # Update shared context
                                self.shared_context.add_modified_file(
                                    file=c["args"]["path"],
                                    function=None,
                                    lines=None,
                                    change_type="modified"
                                )
                                self.shared_context.add_patch_attempt(
                                    file=c["args"]["path"],
                                    before=c["args"].get("before", "")[:200],
                                    after=c["args"].get("after", "")[:200],
                                    success="error" not in out.lower()
                                )

                            # REAL-TIME CONTEXT SHARING: Update shared context after relevant tool calls
                            self._share_tool_findings(c["name"], c["args"], out)

                            msgs.append(ToolMessage(out, tool_call_id=c["id"]))
                        except Exception as e:
                            error_msg = f"Tool error: {str(e)}"
                            self.logger.error(error_msg)
                            self.detailed_log.log_error(e, f"Tool {c['name']}")
                            msgs.append(ToolMessage(error_msg, tool_call_id=c["id"]))
                    else:
                        self.logger.warning(f"Unknown tool: {c['name']}")

                # Add messages to window manager or raw list
                if self.window_manager:
                    self.window_manager.add_message(resp, increment_turn=True)
                    for tm in msgs:
                        self.window_manager.add_message(tm)
                else:
                    self.messages.append(resp)
                    self.messages.extend(msgs)
                continue

            # Check for final output
            txt = resp.content if isinstance(resp.content, str) else str(resp.content)

            # Look for DONE: format (new) or modified_target/patch format (old)
            if "DONE:" in txt or ("modified_target" in txt and "patch" in txt):
                # Extract done files and patch description
                done_files = modified_files.copy()  # Files we tracked
                patch_desc = txt

                if "DONE:" in txt:
                    done_part = txt.split("DONE:")[1].split("\n")[0]
                    done_files_from_text = [f.strip() for f in done_part.split(",") if f.strip()]
                    if done_files_from_text:
                        done_files = done_files_from_text
                    if "PATCH:" in txt:
                        patch_desc = txt.split("PATCH:")[1].strip()

                # Generate unified diff
                unified_diff = self._generate_unified_diff()

                # Warn about possible silent write failure
                if done_files and not unified_diff:
                    self.logger.warning(
                        f"[EmptyDiff] Modified files {done_files} but unified diff is EMPTY. "
                        f"Possible silent write failure (heredoc corruption, base64 issue, or file not in git tracking)."
                    )

                # Save unified diff to shared context
                if unified_diff:
                    self.shared_context.set_unified_diff(unified_diff)
                    # Share patch with other agents (reproducer will validate it)
                    if self.message_bus:
                        self.message_bus.post("patch_editor", "patch_generated", unified_diff)
                        self.logger.info("[PatchEditor] Shared patch with other agents via message bus")

                        # Wait for test results from reproducer (up to 120s)
                        self.logger.info("[PatchEditor] Waiting for test results from reproducer...")
                        got_results = self.message_bus.wait_for_test_results(timeout=120)
                        if got_results:
                            test_msg = self.message_bus.get_latest("test_results")
                            if test_msg:
                                test_data = test_msg["data"]
                                self.logger.info(f"[PatchEditor] Got test results: {str(test_data)[:200]}")
                                # If tests failed, try to refine the patch
                                if isinstance(test_data, dict) and test_data.get("status") == "FAILED":
                                    self.logger.info("[PatchEditor] Tests FAILED - attempting refinement")
                                    failure_info = test_data.get("output", "Tests failed")
                                    refine_msg = HumanMessage(
                                        content=(
                                            f"[TEST RESULTS FROM REPRODUCER]\n"
                                            f"Status: FAILED\n"
                                            f"Output:\n{failure_info[:2000]}\n\n"
                                            f"Your patch did NOT pass the tests. Please analyze the failure "
                                            f"and make a corrected edit. Then respond with DONE: again."
                                        )
                                    )
                                    if self.window_manager:
                                        self.window_manager.add_message(resp, increment_turn=True)
                                        self.window_manager.add_message(refine_msg)
                                    else:
                                        self.messages.append(resp)
                                        self.messages.append(refine_msg)
                                    continue  # Go back to loop for refinement
                        else:
                            self.logger.info("[PatchEditor] No test results received (timeout)")

                result = {
                    "patch_editor_modified_file": done_files if done_files else ["(none)"],
                    "patch_editor_patch": [patch_desc] if patch_desc else ["(none)"],
                    "patch_editor_unified_diff": [unified_diff] if unified_diff else [],
                    "done_count": 1,
                }
                self._log_window_stats_on_exit()
                self.detailed_log.log_result(result)
                self.logger.info(f"Patch editing complete: {done_files}")
                return result

            # Add response to message history
            if self.window_manager:
                self.window_manager.add_message(resp, increment_turn=True)
            else:
                self.messages.append(resp)

        # Safety fallback (cost check normally exits the loop)
        unified_diff = self._generate_unified_diff()

        if modified_files and not unified_diff:
            self.logger.warning(
                f"[EmptyDiff] Modified files {modified_files} but unified diff is EMPTY. "
                f"Possible silent write failure."
            )

        result = {
            "patch_editor_modified_file": modified_files if modified_files else ["(none)"],
            "patch_editor_patch": [f"Loop ended at step {step}"] if modified_files else ["(none)"],
            "patch_editor_unified_diff": [unified_diff] if unified_diff else [],
            "done_count": 1,
        }
        self._log_window_stats_on_exit()
        self.detailed_log.log_result(result)
        self.logger.warning(f"Run loop ended at step {step}. Modified files: {modified_files}")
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
            # Share when viewing files (other agents know what we're looking at)
            if tool_name == "view_file":
                file_path = args.get("path", "")
                if file_path:
                    self.shared_context.send_message(
                        "patch_editor", "all",
                        f"VIEWING: {file_path}"
                    )
                    self.logger.debug(f"[RealTimeShare] Shared viewed file: {file_path}")

            # Share when viewing specific functions
            elif tool_name == "view_function":
                file_path = args.get("path", "")
                func_name = args.get("function_name", "")
                if file_path and func_name:
                    self.shared_context.send_message(
                        "patch_editor", "all",
                        f"ANALYZING: {func_name} in {file_path}"
                    )
                    self.logger.debug(f"[RealTimeShare] Shared function analysis")

            # Share search findings
            elif tool_name == "search_in_file":
                file_path = args.get("path", "")
                pattern = args.get("pattern", "")
                if output and "Found" in output:
                    self.shared_context.send_message(
                        "patch_editor", "all",
                        f"SEARCH: Found '{pattern}' in {file_path}"
                    )
                    self.logger.debug(f"[RealTimeShare] Shared search finding")

            # Share successful edits
            elif tool_name == "edit_file":
                file_path = args.get("path", "")
                if "error" not in output.lower() and "not found" not in output.lower():
                    self.shared_context.send_message(
                        "patch_editor", "all",
                        f"EDITED: {file_path} - patch applied successfully"
                    )
                    self.logger.debug(f"[RealTimeShare] Shared successful edit")

        except Exception as e:
            self.logger.warning(f"Failed to share tool findings: {e}")
