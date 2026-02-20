# graph/graph_builder.py
from __future__ import annotations
import logging
import operator
from typing import Annotated, TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, START, END

# Import test runner utilities for framework detection
import sys
from pathlib import Path
_tool_lib = Path(__file__).parent.parent / "regression_tests_tool" / "lib"
if str(_tool_lib) not in sys.path:
    sys.path.insert(0, str(_tool_lib))

try:
    from test_runner import detect_framework, TEST_COMMANDS
    HAS_TEST_RUNNER = True
except ImportError:
    HAS_TEST_RUNNER = False
    TEST_COMMANDS = {
        "pytest": "python -m pytest -xvs",
        "django": "./tests/runtests.py --verbosity 2 --settings=test_sqlite --parallel 1",
        "sympy": "./bin/test -C --verbose",
        "sphinx": "tox --current-env -epy39 -v --",
    }

    def detect_framework(instance_id: str) -> str:
        """Fallback framework detection based on instance ID."""
        instance_lower = instance_id.lower()
        if instance_lower.startswith("django"):
            return "django"
        elif instance_lower.startswith("sympy"):
            return "sympy"
        elif instance_lower.startswith("sphinx"):
            return "sphinx"
        else:
            return "pytest"

from agent.repo_utility_agent import RepoUtilityAgent
from agent.localizer_agent import LocalizerAgent
from agent.patch_editor_agent import PatchEditorAgent
from agent.reproducer_agent import ReproducerAgent
from agent.feasibility_checker_agent import FeasibilityCheckerAgent
from agent.context_sharing import AgentContext, AgentCommunicationLogger, FileCoordinator, AgentMessageBus
from agent.logging_utils import DetailedLogger
from agent.optimization_utils import (
    FilePreFilter,
)
from agent.prompt_loader import (
    get_prompt,
    get_analyze_issue_prompt,
    get_unified_planner_prompt,
    get_plan_evaluation_prompt,
)

# Additional imports for agentic self-planning
import fnmatch
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain_core.tools import tool
from agent.docker_env import DockerEnvironment


class GraphState(TypedDict):
    """
    State schema for the parallel multi-agent graph.
    Uses Annotated types for fields that can be updated concurrently.
    """
    # Input fields (single value)
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    test_cmds: List[str]
    patch: Optional[str]
    test_patch: Optional[str]
    image_key: Optional[str]

    # Log directory for saving outputs
    log_dir: str

    # Docker configuration - always uses Docker containers for test execution

    # Repo context (single value)
    repo_path: str
    repo_files: List[str]
    repo_structure: Dict[str, Any]

    # Optimization context (single value)
    keywords: Dict[str, List[str]]  # Extracted keywords from problem
    filtered_files: List[str]  # Pre-filtered relevant files

    # Plans (single value)
    localizer_plan: str
    reproducer_plan: str
    patch_editor_plan: str

    # Feasibility check results (single value)
    feasibility_status: Optional[str]  # HIGH, MEDIUM, LOW
    feasibility_score: Optional[float]
    feasibility_details: Optional[Dict[str, Any]]

    # Agent coordination (NOTE: These are references to shared objects, not serialized)
    file_coordinator: Optional[Any]  # FileCoordinator instance for real-time file coordination
    message_bus: Optional[Any]  # AgentMessageBus instance for real-time inter-agent communication

    # Plan refinement tracking
    plan_refinement_count: int  # Track refinement iterations (max 1)

    # Results (can be updated concurrently by parallel agents)
    localizer_file: Annotated[List[str], operator.add]
    localizer_rationale: Annotated[List[str], operator.add]
    reproducer_status: Annotated[List[str], operator.add]
    reproducer_output: Annotated[List[str], operator.add]  # Test output from reproducer
    reproducer_script: Optional[str]  # LLM-generated reproduction script
    reproducer_expected: Optional[str]  # Expected behavior
    reproducer_actual: Optional[str]  # Actual behavior (bug)
    patch_editor_modified_file: Annotated[List[str], operator.add]
    patch_editor_patch: Annotated[List[str], operator.add]
    patch_editor_unified_diff: Annotated[List[str], operator.add]  # Unified diff format of the patch (list for concurrent update)
    done_count: Annotated[int, operator.add]

    # Model configuration
    model_name: str  # Model to use for all agents (e.g., "anthropic:claude-sonnet-4-20250514")

    # Shared Docker container ID for all agents
    shared_docker_id: Optional[str]  # Container ID shared by all agents


def repo_node(state: dict) -> dict:
    """
    First node: Extract repo structure directly from Docker container.
    No local cloning - uses swebench Docker images which have repo pre-cloned at /testbed.
    Extracts file structure and call chains for planning context.
    Also starts a shared Docker container that will be used by all agents.
    """
    from agent.docker_env import DockerEnvironment

    log = logging.getLogger("RepoNode")
    log.info(f"[RepoUtility] Starting for {state['instance_id']} (Docker-based)")

    instance_id = state["instance_id"]
    problem_statement = state.get("problem_statement", "")

    # Start shared Docker container for all agents
    log.info(f"[RepoUtility] Starting shared Docker container...")
    shared_docker = DockerEnvironment(instance_id, timeout=1800)  # 30 min timeout
    shared_docker.start()

    if not shared_docker.container_id:
        log.error("[RepoUtility] Failed to start shared Docker container")
        return {
            "repo_path": "/testbed",
            "repo_files": [],
            "repo_structure": {},
            "file_coordinator": FileCoordinator(),
            "message_bus": AgentMessageBus(),
            "shared_docker_id": None,
        }

    log.info(f"[RepoUtility] Shared Docker container started: {shared_docker.container_id[:12]}")

    # Extract repo structure using the shared container
    log.info(f"[RepoUtility] Extracting repo structure from Docker container...")
    model_name = state.get("model_name", "anthropic:claude-sonnet-4-20250514")
    repo_structure = extract_repo_structure_from_docker(instance_id, problem_statement, shared_docker, model_name)

    repo_files = repo_structure.get("relevant_files", [])
    log.info(f"[RepoUtility] Found {len(repo_files)} files in Docker container")

    # Initialize file coordinator for agent communication
    file_coordinator = FileCoordinator()
    log.info(f"[Coordination] Initialized FileCoordinator for real-time agent communication")

    # Initialize message bus for real-time inter-agent communication
    message_bus = AgentMessageBus()
    log.info(f"[Coordination] Initialized AgentMessageBus for real-time inter-agent communication")

    return {
        "repo_path": "/testbed",  # Standard path in swebench Docker images
        "repo_files": repo_files,
        "repo_structure": repo_structure,
        "file_coordinator": file_coordinator,
        "message_bus": message_bus,  # Pass to all agents
        "shared_docker_id": shared_docker.container_id,  # Pass container ID to agents
    }


class RolePlanner:
    """
    Role-specific planner that generates a single agent plan for one role.
    Each role (localizer, patch_editor, reproducer) gets its own planner
    with role-specific tools and prompts.
    """

    # Define which tools each role gets
    ROLE_TOOLS = {
        "localizer": [
            "find_files", "grep_content", "view_file", "view_dir", "get_tree",
            "run_tests", "trace_call_chain", "analyze_issue", "submit_plan",
        ],
        "patch_editor": [
            "get_tree", "view_file", "view_function", "search_in_file",
            "run_tests", "trace_call_chain", "analyze_issue", "submit_plan",
        ],
        "reproducer": [
            "view_file", "run_tests", "trace_call_chain", "analyze_issue", "submit_plan",
        ],
    }

    def __init__(
        self,
        role: str,
        repo_files: List[str],
        repo_structure: Dict[str, Any],
        problem_statement: str,
        instance_id: str,
        docker_env: Optional[DockerEnvironment],
        model_name: str = "anthropic:claude-sonnet-4-20250514",
        max_steps: int = 50,
        logger: Optional[logging.Logger] = None,
        log_dir: str = "logs",
    ):
        if role not in self.ROLE_TOOLS:
            raise ValueError(f"Invalid role: {role}. Must be one of {list(self.ROLE_TOOLS.keys())}")

        self.role = role
        self.repo_files = repo_files
        self.repo_structure = repo_structure
        self.problem_statement = problem_statement
        self.instance_id = instance_id
        self.docker_env = docker_env
        self.model_name = model_name
        self.max_steps = max_steps
        self.logger = logger or logging.getLogger(f"RolePlanner-{role}")
        self.log_dir = log_dir

        self.explored_files: List[str] = []
        self.plan_submitted = False
        self.final_plan: Optional[str] = None

        # Initialize tools and model
        self._init_tools()

        # Bind only the tools for this role
        role_tool_names = self.ROLE_TOOLS[role]
        bound_tools = [self.all_tools[name] for name in role_tool_names if name in self.all_tools]
        self.model = init_chat_model(model_name, temperature=0.3)
        self.model_with_tools = self.model.bind_tools(bound_tools)

    def _init_tools(self):
        """Initialize exploration + planning tools. Each role gets a subset."""
        planner = self
        files = self.repo_files
        struct = self.repo_structure

        @tool
        def find_files(pattern: str) -> str:
            """Find files matching a pattern (glob or substring).

            Args:
                pattern: Glob pattern or substring (e.g., '*validators*.py', 'auth')

            Returns:
                List of matching file paths
            """
            hits = [f for f in files if fnmatch.fnmatch(f, pattern)]
            if not hits:
                pattern_lower = pattern.lower()
                hits = [f for f in files if pattern_lower in f.lower()]
            if not hits:
                return f"[No files found matching '{pattern}']"
            result = f"[Found {len(hits)} files matching '{pattern}']\n"
            result += "\n".join(hits[:30])
            if len(hits) > 30:
                result += f"\n... and {len(hits) - 30} more files"
            return result

        @tool
        def grep_content(pattern: str, file_pattern: str = "*.py") -> str:
            """Search for a pattern in file contents using grep.

            Args:
                pattern: Text/regex to search for (e.g., 'UsernameValidator', 'def validate')
                file_pattern: File glob to search in (default: *.py)

            Returns:
                Matching files and line numbers
            """
            if planner.docker_env is None:
                return "[ERROR] Docker environment not initialized"
            cmd = f"cd /testbed && grep -rn --include='{file_pattern}' '{pattern}' . 2>/dev/null | head -30"
            returncode, stdout, stderr = planner.docker_env.run_command(cmd, timeout=30)
            if returncode != 0 or not stdout.strip():
                return f"[No matches found for '{pattern}' in {file_pattern}]"
            lines = stdout.strip().split('\n')
            result = f"[Found {len(lines)} matches for '{pattern}']\n" + "\n".join(lines)
            return result

        @tool
        def view_file(path: str, max_lines: int = 150) -> str:
            """View the contents of a file.

            Args:
                path: File path to read (relative to repo root)
                max_lines: Maximum lines to return (default: 150)

            Returns:
                File contents with line numbers
            """
            if planner.docker_env is None:
                return "[ERROR] Docker environment not initialized"
            max_lines = min(max_lines, 300)
            if path.startswith("/testbed"):
                full_path = path
            elif path.startswith("./"):
                full_path = f"/testbed/{path[2:]}"
            elif path.startswith("/"):
                full_path = f"/testbed{path}"
            else:
                full_path = f"/testbed/{path}"

            returncode, stdout, _ = planner.docker_env.run_command(
                f"test -f {full_path} && echo 'file' || echo 'notfound'"
            )
            if stdout.strip() == "notfound":
                return f"[ERROR] File not found: {path}"

            returncode, stdout, stderr = planner.docker_env.run_command(f"head -n {max_lines} {full_path}")
            if returncode != 0:
                return f"[ERROR] Cannot read {path}: {stderr}"

            _, count_stdout, _ = planner.docker_env.run_command(f"wc -l < {full_path}")
            total_lines = int(count_stdout.strip()) if count_stdout.strip().isdigit() else max_lines

            result = f"[{path}] (showing {min(max_lines, total_lines)}/{total_lines} lines)\n{stdout}"
            if total_lines > max_lines:
                result += f"\n... ({total_lines - max_lines} more lines)"

            if path not in planner.explored_files:
                planner.explored_files.append(path)
            return result

        @tool
        def view_dir(path: str = ".") -> str:
            """List directory contents at a path.

            Args:
                path: Directory path to list (relative to repo root, default: root)

            Returns:
                List of files and subdirectories
            """
            if planner.docker_env is None:
                return "[ERROR] Docker environment not initialized"
            if path.startswith("/testbed"):
                full_path = path
            elif path.startswith("./"):
                full_path = f"/testbed/{path[2:]}"
            elif path.startswith("/"):
                full_path = f"/testbed{path}"
            else:
                full_path = f"/testbed/{path}"

            returncode, stdout, stderr = planner.docker_env.run_command(
                f"ls -la {full_path} 2>/dev/null | head -50",
                timeout=10
            )
            if returncode != 0:
                return f"[ERROR] Cannot list directory: {path}"
            return f"[{path}]\n{stdout}" if stdout.strip() else f"[{path}] (empty directory)"

        @tool
        def get_tree(path: str = ".") -> str:
            """View directory structure at a path.

            Args:
                path: Directory path to explore (default: root)

            Returns:
                List of files and directories
            """
            def walk(p):
                if p in ("", "."):
                    return struct
                node = struct
                for part in Path(p).parts:
                    node = node.get(part) if isinstance(node, dict) else None
                    if node is None:
                        return None
                return node

            node = walk(path)
            if node is None:
                return f"[ERROR] Path not found: {path}"
            if not isinstance(node, dict):
                return f"[FILE] {path}"
            children = []
            for n, ch in sorted(node.items()):
                children.append(n + "/" if isinstance(ch, dict) else n)
            return "\n".join(children[:50]) if children else "[empty directory]"

        @tool
        def view_function(path: str, function_name: str) -> str:
            """Extract a specific function or class definition from a file.

            Args:
                path: File path (relative to repo root)
                function_name: Name of the function or class to extract

            Returns:
                The function/class source code
            """
            if planner.docker_env is None:
                return "[ERROR] Docker environment not initialized"
            if path.startswith("/testbed"):
                full_path = path
            elif path.startswith("./"):
                full_path = f"/testbed/{path[2:]}"
            elif path.startswith("/"):
                full_path = f"/testbed{path}"
            else:
                full_path = f"/testbed/{path}"

            # Find the function definition line
            returncode, stdout, _ = planner.docker_env.run_command(
                f"grep -n 'def {function_name}\\|class {function_name}' {full_path} 2>/dev/null | head -1",
                timeout=10
            )
            if returncode != 0 or not stdout.strip():
                return f"[ERROR] Function/class '{function_name}' not found in {path}"

            try:
                line_num = int(stdout.split(':')[0])
            except (ValueError, IndexError):
                return f"[ERROR] Could not parse line number for '{function_name}' in {path}"

            # Read ~100 lines from that point
            returncode, body, _ = planner.docker_env.run_command(
                f"sed -n '{line_num},{line_num + 100}p' {full_path}",
                timeout=10
            )
            if returncode != 0 or not body:
                return f"[ERROR] Could not read function body for '{function_name}' in {path}"

            if path not in planner.explored_files:
                planner.explored_files.append(path)
            return f"[{path}:{function_name} starting at line {line_num}]\n{body}"

        @tool
        def search_in_file(path: str, pattern: str) -> str:
            """Search for text within a specific file with context lines.

            Args:
                path: File path to search in (relative to repo root)
                pattern: Text/regex to search for

            Returns:
                Matching lines with context
            """
            if planner.docker_env is None:
                return "[ERROR] Docker environment not initialized"
            if path.startswith("/testbed"):
                full_path = path
            elif path.startswith("./"):
                full_path = f"/testbed/{path[2:]}"
            elif path.startswith("/"):
                full_path = f"/testbed{path}"
            else:
                full_path = f"/testbed/{path}"

            returncode, stdout, stderr = planner.docker_env.run_command(
                f"grep -n -C 3 '{pattern}' {full_path} 2>/dev/null | head -50",
                timeout=15
            )
            if returncode != 0 or not stdout.strip():
                return f"[No matches for '{pattern}' in {path}]"
            return f"[Matches for '{pattern}' in {path}]\n{stdout}"

        @tool
        def run_tests(test_path: str) -> str:
            """Run regression tests for a specific test file or directory.

            Args:
                test_path: Path to test file or directory (relative to repo root, e.g., 'tests/test_foo.py')

            Returns:
                Test output (truncated to 3000 chars)
            """
            if planner.docker_env is None:
                return "[ERROR] Docker environment not initialized"
            framework = detect_framework(planner.instance_id)
            base_cmd = TEST_COMMANDS.get(framework, "python -m pytest -xvs")
            cmd = f"cd /testbed && {base_cmd} {test_path} 2>&1 | tail -80"
            planner.logger.info(f"[RolePlanner-{planner.role}] Running tests: {cmd}")
            returncode, stdout, stderr = planner.docker_env.run_command(cmd, timeout=120)
            output = stdout or stderr or "(no output)"
            if len(output) > 3000:
                output = output[-3000:]
            status = "PASSED" if returncode == 0 else "FAILED"
            return f"[Tests {status} (exit code {returncode})]\n{output}"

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
                llm = init_chat_model(planner.model_name, temperature=0.0)
                resp = llm.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=f"Problem statement:\n\n{planner.problem_statement[:4000]}")
                ])

                txt = resp.content
                if isinstance(txt, list):
                    txt = " ".join(str(block) for block in txt if block)
                txt = str(txt).strip()

                # Handle markdown code blocks
                if "```" in txt:
                    match = _re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', txt)
                    if match:
                        txt = match.group(1).strip()

                # Try to parse JSON
                json_match = _re.search(r'\{.*\}', txt, _re.DOTALL)
                if json_match:
                    txt = json_match.group(0)

                result = _json.loads(txt)
                planner.logger.info(f"[RolePlanner-{planner.role}] analyze_issue result: {_json.dumps(result)[:300]}")
                return _json.dumps(result, indent=2)

            except Exception as e:
                planner.logger.warning(f"[RolePlanner-{planner.role}] analyze_issue failed: {e}")
                return _json.dumps({"error": str(e), "files": [], "functions": [], "classes": [], "modules": [], "entry_point": ""})

        @tool
        def submit_plan(plan: str) -> str:
            """Submit your final plan as a valid JSON string matching the plan schema.

            Args:
                plan: JSON string of the plan

            Returns:
                Confirmation or error message
            """
            import json as _json

            try:
                plan_obj = _json.loads(plan)
                if not isinstance(plan_obj, dict):
                    return f"[ERROR] Plan must be a JSON object, got {type(plan_obj).__name__}"
                if "steps" not in plan_obj:
                    return "[ERROR] Plan missing 'steps' field"
                if not isinstance(plan_obj["steps"], list):
                    return "[ERROR] Plan 'steps' must be a list"
            except _json.JSONDecodeError as e:
                return f"[ERROR] Plan is not valid JSON: {e}"

            planner.final_plan = plan
            planner.plan_submitted = True
            return f"PLAN_SUBMITTED: Your {planner.role} plan has been recorded."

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

            if planner.docker_env is None:
                return "[ERROR] Docker environment not initialized"

            results = []
            results.append(f"=== CALL CHAIN: {function_name} ===")

            # Step 1: Find definition
            def_file = file_path
            if not def_file:
                returncode, stdout, _ = planner.docker_env.run_command(
                    f"cd /testbed && grep -rn --include='*.py' 'def {function_name}' . 2>/dev/null | grep -v test | head -10",
                    timeout=30
                )
                if returncode == 0 and stdout.strip():
                    lines = stdout.strip().split('\n')
                    results.append(f"Defined in:")
                    for line in lines[:5]:
                        results.append(f"  {line.lstrip('./')}")
                    # Use first non-test match as primary file
                    first = lines[0].split(':')[0].lstrip('./')
                    def_file = first
                else:
                    results.append(f"Definition not found for '{function_name}'")
                    return "\n".join(results)
            else:
                results.append(f"Defined in: {def_file}")

            # Step 2: Extract callees — read ~80 lines of function body
            if def_file:
                # Find line number of definition
                full_path = f"/testbed/{def_file}" if not def_file.startswith("/") else def_file
                returncode, stdout, _ = planner.docker_env.run_command(
                    f"grep -n 'def {function_name}' {full_path} 2>/dev/null | head -1",
                    timeout=10
                )
                if returncode == 0 and stdout.strip():
                    try:
                        line_num = int(stdout.split(':')[0])
                        # Read ~80 lines of function body
                        returncode, body, _ = planner.docker_env.run_command(
                            f"sed -n '{line_num},{line_num + 80}p' {full_path}",
                            timeout=10
                        )
                        if returncode == 0 and body:
                            # Extract function calls from body
                            calls = set(_re.findall(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', body))
                            # Filter out builtins and common names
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
            returncode, stdout, _ = planner.docker_env.run_command(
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
                        # Look backwards for enclosing def/class
                        line_no = parts[1] if parts[1].isdigit() else "0"
                        caller_files.setdefault(cf, []).append(line_no)

                # For each caller file, find enclosing function
                for cf, line_nos in list(caller_files.items())[:5]:
                    full_cf = f"/testbed/{cf}" if not cf.startswith("/") else cf
                    for ln in line_nos[:2]:
                        returncode2, stdout2, _ = planner.docker_env.run_command(
                            f"head -n {ln} {full_cf} 2>/dev/null | grep -n 'def \\|class ' | tail -1",
                            timeout=10
                        )
                        if returncode2 == 0 and stdout2.strip():
                            match = _re.search(r'(?:def|class)\s+(\w+)', stdout2)
                            if match:
                                caller_name = match.group(1)
                                callers.append(f"{caller_name}() in {cf}")

            if callers:
                results.append(f"Callers: <- {', '.join(set(callers)[:10])}")
            else:
                results.append("Callers: (none found in non-test code)")

            # Step 4: Callers-of-callers (one more level up)
            if callers:
                coc_results = []
                for caller_str in list(set(callers))[:3]:
                    # Extract function name from "func_name() in file.py"
                    caller_func = caller_str.split('(')[0]
                    returncode, stdout, _ = planner.docker_env.run_command(
                        f"cd /testbed && grep -rn --include='*.py' '{caller_func}(' . 2>/dev/null | grep -v 'def {caller_func}' | grep -v test | head -5",
                        timeout=15
                    )
                    if returncode == 0 and stdout.strip():
                        coc_files = set()
                        for line in stdout.strip().split('\n'):
                            coc_file = line.split(':')[0].lstrip('./')
                            coc_files.add(coc_file)
                        if coc_files:
                            coc_results.append(f"  {caller_func}() called from: {', '.join(list(coc_files)[:3])}")

                if coc_results:
                    results.append("Callers-of-callers:")
                    results.extend(coc_results)

            return "\n".join(results)

        # Store all tools in a dict for role-based selection
        self.all_tools = {
            "find_files": find_files,
            "grep_content": grep_content,
            "view_file": view_file,
            "view_dir": view_dir,
            "get_tree": get_tree,
            "view_function": view_function,
            "search_in_file": search_in_file,
            "run_tests": run_tests,
            "analyze_issue": analyze_issue_description,
            "submit_plan": submit_plan,
            "trace_call_chain": trace_call_chain,
        }

    def run(self) -> Optional[str]:
        """Run the role-specific planning loop and return the plan as a JSON string."""
        self.logger.info(f"[RolePlanner-{self.role}] Starting planning")

        system_prompt = get_prompt(f"{self.role}_planner", "system_prompt", problem_statement=self.problem_statement)
        if not system_prompt:
            raise ValueError(f"Missing {self.role}_planner.system_prompt in prompts.yaml")

        initial_context = (
            f"Analyze the issue and create your {self.role} plan. "
            "Start by calling analyze_issue_description() to identify key entities, "
            "then explore the codebase to understand the bug. "
            f"When ready, call submit_plan() with your {self.role} plan JSON."
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=initial_context)
        ]

        # Build tool dispatch dict from role-specific tools
        role_tool_names = self.ROLE_TOOLS[self.role]
        tool_dispatch = {}
        for name in role_tool_names:
            if name in self.all_tools:
                t = self.all_tools[name]
                tool_dispatch[t.name] = t

        nudge_sent = False

        for step in range(1, self.max_steps + 1):
            if self.plan_submitted:
                self.logger.info(f"[RolePlanner-{self.role}] Plan submitted at step {step-1}")
                break

            self.logger.info(f"[RolePlanner-{self.role}] Step {step}/{self.max_steps}")

            # Gentle transition nudge after sufficient exploration (one-time)
            if step == 13 and not nudge_sent and not self.plan_submitted:
                messages.append(HumanMessage(
                    content=(
                        "You've done substantial exploration. When you feel confident, "
                        f"draft your {self.role} JSON plan and call submit_plan(). "
                        "Remember: submit_plan() is the ONLY way to complete your task."
                    )
                ))
                nudge_sent = True
                self.logger.info(f"[RolePlanner-{self.role}] Sent gentle transition nudge at step 13")

            try:
                resp = self.model_with_tools.invoke(messages)
            except Exception as e:
                self.logger.error(f"[RolePlanner-{self.role}] LLM call failed: {e}")
                break

            if getattr(resp, "tool_calls", None):
                tool_msgs = []
                for call in resp.tool_calls:
                    tool_fn = tool_dispatch.get(call["name"])
                    if tool_fn:
                        try:
                            out = tool_fn.invoke(call["args"])
                            self.logger.info(f"[RolePlanner-{self.role}] Tool {call['name']} called")
                            tool_msgs.append(ToolMessage(content=out, tool_call_id=call["id"]))
                        except Exception as e:
                            tool_msgs.append(ToolMessage(content=f"Error: {e}", tool_call_id=call["id"]))
                    else:
                        tool_msgs.append(ToolMessage(content=f"Unknown tool: {call['name']}", tool_call_id=call["id"]))

                messages.append(resp)
                messages.extend(tool_msgs)

                if self.plan_submitted:
                    break
            else:
                # LLM responded with text instead of a tool call
                messages.append(resp)
                messages.append(HumanMessage(
                    content=(
                        "Plans written as text are IGNORED. You MUST call the submit_plan() tool "
                        "with your JSON plan string. Use the tool — do not write plans in text."
                    )
                ))

        # Fallback: if no plan submitted, try to force submission
        if not self.plan_submitted:
            self.logger.warning(f"[RolePlanner-{self.role}] Max steps reached without plan submission, forcing")
            messages.append(HumanMessage(
                content=f"You MUST call submit_plan() NOW. Generate your {self.role} JSON plan based on what you've learned and submit it immediately."
            ))
            try:
                resp = self.model_with_tools.invoke(messages)
                if getattr(resp, "tool_calls", None):
                    for call in resp.tool_calls:
                        if call["name"] == "submit_plan":
                            try:
                                self.all_tools["submit_plan"].invoke(call["args"])
                            except Exception as e:
                                self.logger.error(f"[RolePlanner-{self.role}] Final submit failed: {e}")
            except Exception as e:
                self.logger.error(f"[RolePlanner-{self.role}] Final attempt failed: {e}")

        # If still no plan, try intelligent fallback with focused LLM call
        if not self.plan_submitted:
            self.logger.warning(f"[RolePlanner-{self.role}] Attempting intelligent fallback plan generation")
            import json as _json
            import re as _re

            try:
                explored_summary = f"Explored files: {', '.join(self.explored_files[:20])}" if self.explored_files else "No files explored"
                findings = []
                for msg in messages[-10:]:
                    if hasattr(msg, 'content') and isinstance(msg.content, str) and len(msg.content) > 20:
                        content = msg.content[:500]
                        if any(kw in content.lower() for kw in ['found', 'match', 'def ', 'class ', 'error', 'bug', 'issue']):
                            findings.append(content)

                findings_text = "\n".join(findings[:5]) if findings else "No specific findings recorded"

                fallback_prompt = (
                    f"You are generating an emergency fallback {self.role} plan for a bug-fixing system.\n\n"
                    f"PROBLEM STATEMENT:\n{self.problem_statement[:3000]}\n\n"
                    f"EXPLORATION CONTEXT:\n{explored_summary}\n\n"
                    f"KEY FINDINGS FROM EXPLORATION:\n{findings_text}\n\n"
                    f"Generate a {self.role} JSON plan based on this context.\n"
                    f"The plan must have: role, summary, entry_point, steps (list of {{action, target_file, target_function, rationale}}).\n"
                    f"Use real file paths from the explored files list above.\n\n"
                    f"Return ONLY a valid JSON object for the {self.role} plan."
                )

                fallback_llm = init_chat_model(self.model_name, temperature=0.3)
                fallback_resp = fallback_llm.invoke([
                    SystemMessage(content=f"You generate structured JSON plans for a bug-fixing system. Return ONLY valid JSON for a {self.role} plan."),
                    HumanMessage(content=fallback_prompt),
                ])

                fb_text = fallback_resp.content if isinstance(fallback_resp.content, str) else str(fallback_resp.content)
                if "```" in fb_text:
                    match = _re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', fb_text)
                    if match:
                        fb_text = match.group(1).strip()
                json_match = _re.search(r'\{.*\}', fb_text, _re.DOTALL)
                if json_match:
                    fb_text = json_match.group(0)

                fb_plan = _json.loads(fb_text)
                if isinstance(fb_plan, dict) and "steps" in fb_plan:
                    self.final_plan = _json.dumps(fb_plan)
                    self.plan_submitted = True
                    self.logger.info(f"[RolePlanner-{self.role}] Intelligent fallback generated plan successfully")

            except Exception as e:
                self.logger.error(f"[RolePlanner-{self.role}] Intelligent fallback failed: {e}")

        # Last resort: minimal fallback plan
        if not self.plan_submitted:
            self.logger.warning(f"[RolePlanner-{self.role}] Creating minimal fallback plan")
            import json as _json
            self.final_plan = _json.dumps({
                "role": self.role,
                "summary": f"Fallback {self.role} plan — explore and act based on problem statement",
                "entry_point": "",
                "steps": [{"action": "Search", "target_file": "", "target_function": "", "rationale": "Explore codebase"}]
            })

        return self.final_plan


def _setup_planner_docker(state: dict, role: str, log):
    """Helper to setup Docker environment for a planner node."""
    instance_id = state["instance_id"]
    shared_docker_id = state.get("shared_docker_id")
    docker_env = None
    owns_docker = False

    if shared_docker_id:
        docker_env = DockerEnvironment(instance_id, timeout=600)
        docker_env.container_id = shared_docker_id
        log.info(f"[{role}Planner] Using shared Docker: {shared_docker_id[:12]}")
    else:
        docker_env = DockerEnvironment(instance_id, timeout=600)
        docker_env.__enter__()
        owns_docker = True
        if docker_env.container_id:
            log.info(f"[{role}Planner] Docker started: {docker_env.container_id[:12]}")
        else:
            log.warning(f"[{role}Planner] Failed to start Docker")
            docker_env = None

    return docker_env, owns_docker


def _run_role_planner(state: dict, role: str) -> dict:
    """Run a role-specific planner and return the plan in the appropriate state key."""
    log = logging.getLogger(f"{role.title()}PlannerNode")
    detailed_log = DetailedLogger(f"{role}_planner", state["instance_id"], state.get("log_dir", "logs"), max_cost=state.get("max_cost", 2.0))

    log.info(f"[{role}Planner] Starting for {state['instance_id']}")
    detailed_log.log_start({"instance_id": state["instance_id"], "mode": f"{role}-planning"})

    repo_structure = state.get("repo_structure", {})
    repo_files = state.get("repo_files", repo_structure.get("relevant_files", []))
    problem_statement = state["problem_statement"]
    model_name = state.get("model_name", "anthropic:claude-sonnet-4-20250514")
    instance_id = state["instance_id"]
    log_dir = state.get("log_dir", "logs")

    docker_env, owns_docker = _setup_planner_docker(state, role, log)

    try:
        planner = RolePlanner(
            role=role,
            repo_files=repo_files,
            repo_structure=repo_structure,
            problem_statement=problem_statement,
            instance_id=instance_id,
            docker_env=docker_env,
            model_name=model_name,
            max_steps=50,
            logger=log,
            log_dir=log_dir,
        )
        plan = planner.run()
    finally:
        if owns_docker and docker_env:
            docker_env.__exit__(None, None, None)
            log.info(f"[{role}Planner] Docker cleaned up")

    log.info(f"[{role}Planner] Plan generated: {(plan or '')[:300]}...")
    detailed_log.log_plan(f"{role.title()} Plan:\n{plan or ''}")

    return {f"{role}_plan": plan or ""}


def localizer_planner_node(state: dict) -> dict:
    """Planner node: Generates localizer plan using role-specific RolePlanner."""
    return _run_role_planner(state, "localizer")


def patch_editor_planner_node(state: dict) -> dict:
    """Planner node: Generates patch editor plan using role-specific RolePlanner."""
    return _run_role_planner(state, "patch_editor")


def reproducer_planner_node(state: dict) -> dict:
    """Planner node: Generates reproducer plan using role-specific RolePlanner."""
    return _run_role_planner(state, "reproducer")


def plan_evaluation_node(state: dict) -> dict:
    """
    Evaluate plan quality and cross-plan alignment.

    Step 1: Entity existence checks via Docker
    Step 2: LLM call for per-plan quality scoring
    Step 3: LLM call for cross-plan alignment scoring
    Step 4: Combine into final result with feasibility status
    """
    import json
    import re

    log = logging.getLogger("PlanEvaluationNode")
    log.info(f"[PlanEvaluation] Starting for {state['instance_id']}")

    localizer_plan = state.get("localizer_plan", "")
    patch_editor_plan = state.get("patch_editor_plan", "")
    reproducer_plan = state.get("reproducer_plan", "")
    model_name = state.get("model_name", "anthropic:claude-sonnet-4-20250514")
    instance_id = state["instance_id"]
    shared_docker_id = state.get("shared_docker_id")

    # ── Step 1: Entity existence checks ──
    entity_existence = {"localizer": {}, "patch_editor": {}, "reproducer": {}}
    docker_env = None
    if shared_docker_id:
        docker_env = DockerEnvironment(instance_id, timeout=120)
        docker_env.container_id = shared_docker_id

    for role, plan_str in [("localizer", localizer_plan), ("patch_editor", patch_editor_plan), ("reproducer", reproducer_plan)]:
        try:
            plan_obj = json.loads(plan_str) if plan_str else {}
        except json.JSONDecodeError:
            plan_obj = {}

        # Collect all file/function references from plan
        files_to_check = set()
        functions_to_check = {}  # file -> [functions]

        for step in plan_obj.get("steps", []):
            tf = step.get("target_file", "")
            if tf:
                tf = tf.lstrip("./").replace("/testbed/", "")
                files_to_check.add(tf)
                func = step.get("target_function", "")
                if func:
                    functions_to_check.setdefault(tf, []).append(func)

        # Also check extra fields
        for field in ["files_to_inspect", "files_to_modify", "likely_buggy_files", "test_files"]:
            for f in plan_obj.get(field, []):
                if f:
                    files_to_check.add(f.lstrip("./").replace("/testbed/", ""))

        for field in ["functions_to_inspect", "functions_to_modify", "likely_buggy_functions", "focal_functions"]:
            for func in plan_obj.get(field, []):
                if func:
                    # Associate with first available file
                    for f in files_to_check:
                        functions_to_check.setdefault(f, []).append(func)
                        break

        file_results = {}
        func_results = {}

        if docker_env:
            for f in files_to_check:
                full_path = f"/testbed/{f}" if not f.startswith("/") else f
                rc, stdout, _ = docker_env.run_command(f"test -f {full_path} && echo 'exists' || echo 'missing'", timeout=5)
                file_results[f] = stdout.strip() == "exists"

            for f, funcs in functions_to_check.items():
                full_path = f"/testbed/{f}" if not f.startswith("/") else f
                for func in funcs:
                    # Strip class prefix for grep (e.g., "MyClass.my_method" -> "my_method")
                    func_name = func.split(".")[-1] if "." in func else func
                    rc, stdout, _ = docker_env.run_command(
                        f"grep -q 'def {func_name}\\|class {func_name}' {full_path} 2>/dev/null && echo 'exists' || echo 'missing'",
                        timeout=5
                    )
                    func_results[f"{f}:{func}"] = stdout.strip() == "exists"

        entity_existence[role] = {
            "files": file_results,
            "functions": func_results,
        }

    entity_report = json.dumps(entity_existence, indent=2)
    log.info(f"[PlanEvaluation] Entity existence check complete")

    # ── Step 2: LLM call for quality evaluation ──
    quality_scores = {"localizer": {}, "patch_editor": {}, "reproducer": {}}
    quality_prompt = get_plan_evaluation_prompt(
        "quality_prompt",
        localizer_plan=localizer_plan,
        patch_editor_plan=patch_editor_plan,
        reproducer_plan=reproducer_plan,
        entity_existence_results=entity_report,
    )

    if quality_prompt:
        try:
            llm = init_chat_model(model_name, temperature=0.0)
            resp = llm.invoke([
                SystemMessage(content="You evaluate bug-fixing plan quality. Return ONLY valid JSON."),
                HumanMessage(content=quality_prompt),
            ])
            txt = resp.content if isinstance(resp.content, str) else str(resp.content)
            if "```" in txt:
                match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', txt)
                if match:
                    txt = match.group(1).strip()
            json_match = re.search(r'\{.*\}', txt, re.DOTALL)
            if json_match:
                txt = json_match.group(0)
            quality_scores = json.loads(txt)
            log.info(f"[PlanEvaluation] Quality scores: {json.dumps(quality_scores)[:500]}")
        except Exception as e:
            log.warning(f"[PlanEvaluation] Quality evaluation failed: {e}")

    # ── Step 3: LLM call for alignment evaluation ──
    alignment_scores = {}
    alignment_prompt = get_plan_evaluation_prompt(
        "alignment_prompt",
        localizer_plan=localizer_plan,
        patch_editor_plan=patch_editor_plan,
        reproducer_plan=reproducer_plan,
    )

    if alignment_prompt:
        try:
            llm = init_chat_model(model_name, temperature=0.0)
            resp = llm.invoke([
                SystemMessage(content="You evaluate cross-plan alignment for bug-fixing plans. Return ONLY valid JSON."),
                HumanMessage(content=alignment_prompt),
            ])
            txt = resp.content if isinstance(resp.content, str) else str(resp.content)
            if "```" in txt:
                match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', txt)
                if match:
                    txt = match.group(1).strip()
            json_match = re.search(r'\{.*\}', txt, re.DOTALL)
            if json_match:
                txt = json_match.group(0)
            alignment_scores = json.loads(txt)
            log.info(f"[PlanEvaluation] Alignment scores: {json.dumps(alignment_scores)[:500]}")
        except Exception as e:
            log.warning(f"[PlanEvaluation] Alignment evaluation failed: {e}")

    # ── Step 4: Combine into final result ──
    # Compute overall quality score (average of per-plan overalls)
    plan_overalls = []
    for role_key in ["localizer", "patch_editor", "reproducer"]:
        role_scores = quality_scores.get(role_key, {})
        overall = role_scores.get("overall")
        if overall is not None:
            plan_overalls.append(float(overall))
        else:
            # Compute from individual metrics
            metrics = [v for k, v in role_scores.items() if isinstance(v, (int, float))]
            if metrics:
                plan_overalls.append(sum(metrics) / len(metrics))

    # Compute overall alignment score
    alignment_metrics = [
        alignment_scores.get("file_overlap", 0),
        alignment_scores.get("function_overlap", 0),
        alignment_scores.get("directional_check", 0),
        alignment_scores.get("reproducer_coverage", 0),
        alignment_scores.get("call_chain_coherency", 0),
    ]
    alignment_avg = sum(alignment_metrics) / len(alignment_metrics) if alignment_metrics else 0.0

    # Combined score: 60% quality, 40% alignment
    quality_avg = sum(plan_overalls) / len(plan_overalls) if plan_overalls else 0.0
    overall_score = 0.6 * quality_avg + 0.4 * alignment_avg

    # Determine feasibility status
    if overall_score >= 0.7:
        status = "HIGH"
    elif overall_score >= 0.4:
        status = "MEDIUM"
    else:
        status = "LOW"

    issues = alignment_scores.get("issues", [])
    suggestions = alignment_scores.get("suggestions", [])

    log.info(f"[PlanEvaluation] Overall: {status} ({overall_score:.3f}) — quality={quality_avg:.3f}, alignment={alignment_avg:.3f}")

    return {
        "feasibility_status": status,
        "feasibility_score": overall_score,
        "feasibility_details": {
            "plan_quality": quality_scores,
            "plan_alignment": alignment_scores,
            "entity_existence": entity_existence,
            "quality_avg": quality_avg,
            "alignment_avg": alignment_avg,
            "issues": issues,
            "suggestions": suggestions,
        },
    }


def plan_refinement_node(state: dict) -> dict:
    """
    Refine plans that scored LOW on evaluation.
    Makes a single LLM call with all 3 plans + evaluation feedback.
    Max 1 refinement iteration to avoid loops.
    """
    import json
    import re

    log = logging.getLogger("PlanRefinementNode")
    log.info(f"[PlanRefinement] Starting for {state['instance_id']}")

    localizer_plan = state.get("localizer_plan", "")
    patch_editor_plan = state.get("patch_editor_plan", "")
    reproducer_plan = state.get("reproducer_plan", "")
    model_name = state.get("model_name", "anthropic:claude-sonnet-4-20250514")
    feasibility_details = state.get("feasibility_details", {})

    quality_scores = json.dumps(feasibility_details.get("plan_quality", {}), indent=2)
    alignment_scores = json.dumps(feasibility_details.get("plan_alignment", {}), indent=2)
    issues = json.dumps(feasibility_details.get("issues", []), indent=2)
    suggestions = json.dumps(feasibility_details.get("suggestions", []), indent=2)

    refinement_prompt = get_plan_evaluation_prompt(
        "refinement_prompt",
        localizer_plan=localizer_plan,
        patch_editor_plan=patch_editor_plan,
        reproducer_plan=reproducer_plan,
        quality_scores=quality_scores,
        alignment_scores=alignment_scores,
        issues=issues,
        suggestions=suggestions,
    )

    if not refinement_prompt:
        log.warning("[PlanRefinement] Missing refinement_prompt in prompts.yaml, skipping")
        return {"plan_refinement_count": state.get("plan_refinement_count", 0) + 1}

    try:
        llm = init_chat_model(model_name, temperature=0.3)
        resp = llm.invoke([
            SystemMessage(content="You refine bug-fixing plans based on evaluation feedback. Return ONLY valid JSON with keys: localizer_plan, patch_editor_plan, reproducer_plan."),
            HumanMessage(content=refinement_prompt),
        ])

        txt = resp.content if isinstance(resp.content, str) else str(resp.content)
        if "```" in txt:
            match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', txt)
            if match:
                txt = match.group(1).strip()
        json_match = re.search(r'\{.*\}', txt, re.DOTALL)
        if json_match:
            txt = json_match.group(0)

        refined = json.loads(txt)

        result = {"plan_refinement_count": state.get("plan_refinement_count", 0) + 1}

        for role_key in ["localizer_plan", "patch_editor_plan", "reproducer_plan"]:
            plan = refined.get(role_key, {})
            if isinstance(plan, dict) and "steps" in plan:
                result[role_key] = json.dumps(plan)
                log.info(f"[PlanRefinement] Refined {role_key}: {json.dumps(plan)[:200]}...")
            else:
                log.warning(f"[PlanRefinement] {role_key} not refined (invalid or missing)")

        return result

    except Exception as e:
        log.error(f"[PlanRefinement] Refinement failed: {e}")
        return {"plan_refinement_count": state.get("plan_refinement_count", 0) + 1}


def route_after_evaluation(state: dict) -> str:
    """Route based on evaluation scores."""
    status = state.get("feasibility_status", "LOW")
    refinement_count = state.get("plan_refinement_count", 0)

    log = logging.getLogger("RouteAfterEvaluation")

    if status == "LOW" and refinement_count < 1:
        log.info(f"[Route] LOW feasibility, refinement_count={refinement_count} → plan_refinement")
        return "plan_refinement"
    elif status == "HIGH":
        log.info(f"[Route] HIGH feasibility → execute (localizer will skip)")
        return "execute"
    else:
        log.info(f"[Route] {status} feasibility → execute")
        return "execute"


def localizer_node(state: dict) -> dict:
    """
    Parallel node 1: Localize the bug in the codebase.
    Can leverage context from reproducer if available.
    Uses dynamic step allocation and filtered file list for efficiency.
    Runs after iterative refinement to localize the bug using the refined plans.

    SKIP LOGIC: When feasibility is HIGH, localizer is skipped because:
    1. Plans have high alignment (localizer and patch target same areas)
    2. Patch plan is already specific with concrete file/function mentions
    3. Running localizer would be redundant - patch editor already knows the target
    """
    log = logging.getLogger("LocalizerNode")
    comm_log = AgentCommunicationLogger("Localizer")

    log.info(f"[Localizer] Starting for {state['instance_id']}")

    # ==========================================================================
    # SKIP LOGIC: When feasibility is HIGH, skip localizer
    # ==========================================================================
    feasibility_status = state.get("feasibility_status", "")
    feasibility_score = state.get("feasibility_score", 0.0)
    feasibility_details = state.get("feasibility_details", {})

    if feasibility_status == "HIGH":
        # Extract files from patch_editor plan directly
        import json as _json
        patch_files = []
        patch_entities = []
        try:
            pe_plan = _json.loads(state.get("patch_editor_plan", "{}"))
            patch_files = pe_plan.get("files_to_modify", [])
            patch_entities = pe_plan.get("functions_to_modify", [])
            # Also extract from steps
            for step in pe_plan.get("steps", []):
                tf = step.get("target_file", "")
                if tf and tf not in patch_files:
                    patch_files.append(tf)
                tfn = step.get("target_function", "")
                if tfn and tfn not in patch_entities:
                    patch_entities.append(tfn)
        except _json.JSONDecodeError:
            pass

        # Get score breakdown for logging
        quality_avg = feasibility_details.get("quality_avg", 0)
        alignment_avg = feasibility_details.get("alignment_avg", 0)

        log.info(f"[Localizer] SKIPPING - feasibility is HIGH ({feasibility_score:.3f})")
        log.info(f"[Localizer] Reason: Plans already identify specific targets")
        log.info(f"[Localizer] Score breakdown: quality={quality_avg:.3f}, alignment={alignment_avg:.3f}")
        log.info(f"[Localizer] Returning patch plan files: {patch_files}")
        log.info(f"[Localizer] Returning patch plan entities: {patch_entities}")

        # Return files from patch plan as localizer result
        return {
            "localizer_file": patch_files if patch_files else ["(skipped - HIGH feasibility)"],
            "localizer_function": list(patch_entities) if patch_entities else [],
            "localizer_skipped": True,
            "localizer_skip_reason": f"Feasibility HIGH ({feasibility_score:.3f}) - plans already specific"
        }
    # ==========================================================================

    # Check for context from other agents
    problem_statement = state["problem_statement"]
    has_context = False
    if AgentContext.should_use_context(state, "localizer"):
        context = AgentContext.get_reproducer_context(state)
        if context:
            comm_log.log_context_received("Reproducer", context)
            problem_statement += context
            has_context = True
    else:
        comm_log.log_no_context()

    # Cost-only control — no step limit
    max_steps = 999

    # Use filtered files if available
    repo_files = state.get("filtered_files", state["repo_files"])
    log.info(f"[Localizer] Searching in {len(repo_files)} files")

    log_dir = state.get('log_dir', 'logs')
    model_name = state.get("model_name", "anthropic:claude-sonnet-4-20250514")
    max_cost = state.get("max_cost", 2.0)
    ag = LocalizerAgent(
        repo_path=state["repo_path"],
        commit=state["base_commit"],
        problem=problem_statement,
        repo_files=repo_files,
        repo_structure=state["repo_structure"],
        max_steps=max_steps,
        log_path=f"{log_dir}/{state['instance_id']}_localizer.log",
        log_dir=log_dir,  # Pass log_dir for JSONL detailed logs
        plan=state.get("localizer_plan", ""),
        instance_id=state["instance_id"],
        shared_docker_id=state.get("shared_docker_id"),  # Pass shared container
        model_name=model_name,
        max_cost=max_cost,
        message_bus=state.get("message_bus"),  # Real-time inter-agent communication
    )
    result = ag.run()

    log.info(f"[Localizer] Completed. Files: {result.get('localizer_file', [])}")
    comm_log.log_context_sent(str(result.get('localizer_file', [])))

    return result


def reproducer_node(state: dict) -> dict:
    """
    Parallel node 2: Intelligent reproducer agent that explores to reproduce the issue.
    Uses ReproducerAgent with tools to interactively analyze, run tests, and create reproduction scripts.
    """
    log = logging.getLogger("ReproducerNode")
    comm_log = AgentCommunicationLogger("Reproducer")

    log.info(f"[Reproducer] Starting intelligent reproduction for {state['instance_id']}")

    instance_id = state["instance_id"]
    problem_statement = state.get("problem_statement", "")
    # Note: reproducer_plan is generated but NOT passed to agent execution
    # The agent explores freely without being constrained by a plan
    log_dir = state.get('log_dir', 'logs')
    model_name = state.get("model_name", "anthropic:claude-sonnet-4-20250514")

    # Use shared Docker container
    shared_docker_id = state.get("shared_docker_id")
    if not shared_docker_id:
        log.error("[Reproducer] No shared Docker container available")
        return {
            "reproducer_status": ["error"],
            "reproducer_output": ["No shared Docker container available"],
            "done_count": 1,
        }

    # Create and run ReproducerAgent (similar to LocalizerAgent pattern)
    # Note: plan=None - reproducer explores freely without plan constraints
    ag = ReproducerAgent(
        repo_path=state["repo_path"],
        problem=problem_statement,
        instance_id=instance_id,
        max_steps=999,  # No step limit - cost limit will handle runaway
        log_path=f"{log_dir}/{instance_id}_reproducer.log",
        log_dir=log_dir,
        plan=None,  # Disabled - agent explores freely
        shared_docker_id=shared_docker_id,
        model_name=model_name,
        message_bus=state.get("message_bus"),  # Real-time inter-agent communication
    )
    result = ag.run()

    log.info(f"[Reproducer] Completed. Status: {result.get('reproducer_status', [])}")
    comm_log.log_context_sent(str(result.get('reproducer_output', [])[:500] if result.get('reproducer_output') else ""))

    return result


def patch_editor_node(state: dict) -> dict:
    """
    Parallel node 3: Directly attempt to create a patch.
    Leverages context from localizer and reproducer if available.
    This agent benefits most from context sharing as it can use
    localization and reproduction results to create better patches.
    Uses dynamic step allocation based on available context.
    """
    log = logging.getLogger("PatchEditorNode")
    comm_log = AgentCommunicationLogger("PatchEditor")

    log.info(f"[PatchEditor] Starting for {state['instance_id']}")

    # Get all available context from other agents
    problem_statement = state["problem_statement"]
    has_localizer_files = False
    localizer_files = state.get("localizer_file", [])

    # Check if localizer found files
    if localizer_files and localizer_files[0] != "(not found)":
        has_localizer_files = True
        # Inject priority files at the START of problem statement
        priority_section = "\n\n==============================================================================\n"
        priority_section += "PRIORITY FILES (Found by Localizer - START HERE!):\n"
        priority_section += "==============================================================================\n"
        for f in localizer_files:
            if f and f != "(not found)":
                priority_section += f"  - {f}\n"
        priority_section += "\nIMPORTANT: View these files FIRST before exploring elsewhere.\n"
        priority_section += "==============================================================================\n"
        problem_statement = problem_statement + priority_section
        log.info(f"[PatchEditor] Injected {len(localizer_files)} priority files from localizer")

    if AgentContext.should_use_context(state, "patch_editor"):
        all_context = AgentContext.get_all_context(state)
        if all_context:
            comm_log.log_context_received("All agents", all_context)
            problem_statement += "\n\n" + all_context
        else:
            comm_log.log_no_context()
    else:
        comm_log.log_no_context()

    # Cost-only control — no step limit
    max_steps = 999

    # Use filtered files if available
    repo_files = state.get("filtered_files", state["repo_files"])
    log.info(f"[PatchEditor] Searching in {len(repo_files)} files")

    log_dir = state.get('log_dir', 'logs')
    model_name = state.get("model_name", "anthropic:claude-sonnet-4-20250514")
    max_cost = state.get("max_cost", 2.0)
    ag = PatchEditorAgent(
        repo_path=state["repo_path"],
        commit=state["base_commit"],
        problem=problem_statement,
        repo_files=repo_files,
        repo_structure=state["repo_structure"],
        max_steps=max_steps,
        log_path=f"{log_dir}/{state['instance_id']}_patch_editor.log",
        log_dir=log_dir,  # Pass log_dir for JSONL detailed logs
        plan=state.get("patch_editor_plan", ""),
        instance_id=state["instance_id"],
        shared_docker_id=state.get("shared_docker_id"),  # Pass shared container
        model_name=model_name,
        max_cost=max_cost,
        message_bus=state.get("message_bus"),  # Real-time inter-agent communication
    )
    result = ag.run()

    log.info(f"[PatchEditor] Completed. Modified: {result.get('patch_editor_modified_file', [])}")
    comm_log.log_context_sent(str(result.get('patch_editor_modified_file', [])))

    return result


def collector_node(state: dict) -> dict:
    """
    Collector node: Aggregates results from all parallel agents.
    Logs summary of all agent results and file coordination.
    """
    log = logging.getLogger("CollectorNode")
    log.info(f"[Collector] Gathering results for {state['instance_id']}")

    # Log summary
    log.info(f"  Localizer files: {state.get('localizer_file', [])}")
    log.info(f"  Reproducer status: {state.get('reproducer_status', [])}")
    log.info(f"  Patch editor files: {state.get('patch_editor_modified_file', [])}")
    log.info(f"  Done count: {state.get('done_count', 0)}")

    # Log file coordination summary
    file_coordinator = state.get('file_coordinator')
    if file_coordinator:
        summary = file_coordinator.get_summary()
        log.info(f"\n{summary}")
    else:
        log.info("  No file coordinator available")

    return {}


def extract_repo_structure_from_docker(instance_id: str, problem_statement: str = "", docker_env=None, model_name: str = "anthropic:claude-sonnet-4-20250514") -> dict:
    """
    Extract project structure from Docker container using swebench image.
    Uses LLM to identify likely buggy functions, then traces their call chains.

    Args:
        instance_id: SWE-bench instance ID
        problem_statement: The problem description to analyze
        docker_env: Optional existing DockerEnvironment to reuse
        model_name: Model to use for function identification
    """
    import re
    from agent.docker_env import DockerEnvironment

    log = logging.getLogger("RepoStructureExtractor")

    result = {
        "relevant_files": [],
        "functions_in_files": {},
        "grep_matches": {},
        "call_chains": {},
        "repo_tree": "",  # Tree structure of the repository
    }

    # Use provided docker_env or create a new one
    owns_docker = docker_env is None
    if owns_docker:
        docker_env = DockerEnvironment(instance_id, timeout=120)
        docker_env.__enter__()

    try:
        if not docker_env.container_id:
            log.error("[RepoStructure] Failed to start Docker container")
            return result

        # Get list of Python files (excluding tests)
        returncode, stdout, _ = docker_env.run_command(
            "find . -name '*.py' -type f -not -path '*/test*' -not -path '*/.git/*' | head -500",
            timeout=30
        )
        if returncode == 0 and stdout.strip():
            result["relevant_files"] = [f.strip().lstrip('./') for f in stdout.strip().split('\n') if f.strip()]

        log.info(f"[RepoStructure] Found {len(result['relevant_files'])} Python files")

        # Extract tree structure of the repository (excluding .git, __pycache__, etc.)
        returncode, stdout, _ = docker_env.run_command(
            "find . -type d \\( -name '.git' -o -name '__pycache__' -o -name '.tox' -o -name '*.egg-info' -o -name 'build' -o -name 'dist' \\) -prune -o -type f -name '*.py' -print | head -300 | sort",
            timeout=30
        )
        if returncode == 0 and stdout.strip():
            # Build a simple tree structure from file paths
            files = [f.strip().lstrip('./') for f in stdout.strip().split('\n') if f.strip()]
            tree_lines = ["=== REPOSITORY STRUCTURE ==="]

            # Group by top-level directories
            dirs_seen = set()
            for f in files:
                parts = f.split('/')
                if len(parts) > 1:
                    top_dir = parts[0]
                    if top_dir not in dirs_seen:
                        dirs_seen.add(top_dir)
                        tree_lines.append(f"{top_dir}/")
                    # Show up to 2 levels deep
                    if len(parts) >= 2:
                        indent = "  "
                        subpath = '/'.join(parts[1:])
                        if len(parts) == 2:
                            tree_lines.append(f"{indent}├── {parts[1]}")
                        elif len(parts) >= 3 and '/'.join(parts[:2]) not in dirs_seen:
                            dirs_seen.add('/'.join(parts[:2]))
                            tree_lines.append(f"{indent}├── {parts[1]}/")
                else:
                    tree_lines.append(f"├── {f}")

            result["repo_tree"] = '\n'.join(tree_lines[:100])  # Limit to 100 lines
            log.info(f"[RepoStructure] Extracted repository tree structure")

        # --- Entity extraction + call chain analysis ---
        # Extract search terms from problem statement (regex-based)
        search_terms = []
        seen = set()

        # snake_case identifiers
        for match in re.findall(r'\b([a-z_][a-z0-9]*(?:_[a-z0-9]+)+)\b', problem_statement):
            if match.lower() not in seen and len(match) > 2:
                seen.add(match.lower())
                search_terms.append(match)

        # backtick-quoted identifiers
        for match in re.findall(r'`([A-Za-z_][A-Za-z0-9_]*)`', problem_statement):
            if match.lower() not in seen and len(match) > 2:
                seen.add(match.lower())
                search_terms.append(match)

        # function calls
        for match in re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*\(', problem_statement):
            if match.lower() not in seen and len(match) > 2:
                seen.add(match.lower())
                search_terms.append(match)

        # CamelCase
        for match in re.findall(r'\b([A-Z][a-z]+(?:[A-Z][a-z0-9]*)+)\b', problem_statement):
            if match.lower() not in seen:
                seen.add(match.lower())
                search_terms.append(match)

        # Also use LLM to identify likely buggy functions
        llm_functions = _identify_buggy_functions_with_llm(problem_statement, model_name, log)
        for func in llm_functions:
            if func.lower() not in seen:
                seen.add(func.lower())
                search_terms.append(func)

        log.info(f"[RepoStructure] Searching for terms: {search_terms}")

        # Search for function/class definitions
        for term in search_terms:
            returncode, stdout, _ = docker_env.run_command(
                f"grep -r -l --include='*.py' 'def {term}' . 2>/dev/null || true",
                timeout=30
            )
            if returncode == 0 and stdout.strip():
                files = [f.strip().lstrip('./') for f in stdout.strip().split('\n') if f.strip()]
                for f in files:
                    if f not in result["grep_matches"]:
                        result["grep_matches"][f] = []
                    result["grep_matches"][f].append(f"def {term}")

            if term[0].isupper():
                returncode, stdout, _ = docker_env.run_command(
                    f"grep -r -l --include='*.py' 'class {term}' . 2>/dev/null || true",
                    timeout=30
                )
                if returncode == 0 and stdout.strip():
                    files = [f.strip().lstrip('./') for f in stdout.strip().split('\n') if f.strip()]
                    for f in files:
                        if f not in result["grep_matches"]:
                            result["grep_matches"][f] = []
                        result["grep_matches"][f].append(f"class {term}")

        # Extract function names from grep-matched files
        for filepath in list(result["grep_matches"].keys()):
            returncode, stdout, _ = docker_env.run_command(
                f"grep -E '^\\s*(def|class)\\s+' '{filepath}' 2>/dev/null || true",
                timeout=10
            )
            if returncode == 0 and stdout.strip():
                functions = []
                for line in stdout.strip().split('\n'):
                    match = re.search(r'(?:def|class)\s+(\w+)', line)
                    if match:
                        func_name = match.group(1)
                        if len(func_name) > 2 and ('_' in func_name or re.match(r'^[a-z][a-z0-9]+$', func_name)):
                            functions.append(func_name)
                if functions:
                    result["functions_in_files"][filepath] = functions

        log.info(f"[RepoStructure] Found {len(result['grep_matches'])} files with matches")
        log.info(f"[RepoStructure] Extracted functions from {len(result['functions_in_files'])} files")

        # Trace call chains for the identified functions
        api_functions = [t for t in search_terms if not t.startswith('_') and len(t) > 2]
        log.info(f"[RepoStructure] Extracting call chains for: {api_functions}")

        call_chains = _trace_call_chains(api_functions, result["grep_matches"], docker_env, log)
        result["call_chains"] = call_chains
        log.info(f"[RepoStructure] Extracted call chains for {len(call_chains)} functions")

    except Exception as e:
        log.error(f"[RepoStructure] Error extracting repo structure: {e}")
    finally:
        # Only cleanup if we created the docker_env
        if owns_docker and docker_env:
            docker_env.__exit__(None, None, None)

    return result


def _identify_buggy_functions_with_llm(problem_statement: str, model_name: str, log) -> list:
    """
    Use LLM to identify likely buggy function/class names from the problem statement.
    Returns a list of function/class names that are likely involved in the bug.
    """
    from langchain.chat_models import init_chat_model
    from langchain_core.messages import HumanMessage, SystemMessage

    # Load system prompt from config (analyze_issue section)
    system_prompt = get_analyze_issue_prompt("system_prompt")
    if not system_prompt:
        raise ValueError("Missing analyze_issue.system_prompt in prompts.yaml")

    import json
    import re

    try:
        llm = init_chat_model(model_name, temperature=0.0)
        sys = SystemMessage(content=system_prompt)
        user = HumanMessage(content=f"Problem statement:\n\n{problem_statement[:4000]}")

        log.info("[RepoStructure] Asking LLM to identify buggy functions...")
        resp = llm.invoke([sys, user])

        # Handle different response content types
        if hasattr(resp, 'content'):
            txt = resp.content
            if isinstance(txt, list):
                # Some models return a list of content blocks
                txt = " ".join(str(block) for block in txt if block)
            txt = str(txt).strip()
        else:
            txt = str(resp).strip()

        if not txt:
            log.warning("[RepoStructure] LLM returned empty response")
            return []

        log.info(f"[RepoStructure] LLM response:\n{txt}")

        # Handle markdown code blocks
        if "```" in txt:
            match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', txt)
            if match:
                txt = match.group(1).strip()

        # Try to find JSON object or array in the response
        json_obj_match = re.search(r'\{.*\}', txt, re.DOTALL)
        json_arr_match = re.search(r'\[.*?\]', txt, re.DOTALL)

        if json_obj_match:
            txt = json_obj_match.group(0)
        elif json_arr_match:
            txt = json_arr_match.group(0)

        parsed = json.loads(txt)

        # New format: {"files":[], "functions":[], "classes":[], "modules":[], "entry_point":""}
        if isinstance(parsed, dict):
            names = []
            for f in parsed.get("functions", []):
                if isinstance(f, str) and re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', f):
                    names.append(f)
            for c in parsed.get("classes", []):
                if isinstance(c, str) and re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', c):
                    names.append(c)
            ep = parsed.get("entry_point", "")
            if ep and isinstance(ep, str) and re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', ep) and ep not in names:
                names.insert(0, ep)
            return names[:10]
        # Legacy format: flat array
        elif isinstance(parsed, list):
            valid = [f for f in parsed if isinstance(f, str) and re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', f)]
            return valid[:10]
        return []

    except json.JSONDecodeError as e:
        log.warning(f"[RepoStructure] Failed to parse LLM response as JSON: {e}")
        log.warning(f"[RepoStructure] Response was: {txt if 'txt' in dir() else 'N/A'}")
        return []
    except Exception as e:
        log.warning(f"[RepoStructure] Failed to identify functions with LLM: {e}")
        return []


def _trace_call_chains(buggy_functions: list, grep_matches: dict, docker_env, log) -> dict:
    """
    Trace call chains for the identified buggy functions.
    Builds a graph of function->callees and traces paths.
    """
    import re

    call_chains = {}
    function_callees = {}  # func_name -> list of callees
    function_files = {}    # func_name -> file where defined

    # First, find all function definitions and their callees
    for func_name in buggy_functions[:15]:
        # Find where this function is defined
        func_file = None
        for filepath, matches in grep_matches.items():
            if f"def {func_name}" in matches:
                func_file = filepath
                break

        if func_file:
            function_files[func_name] = func_file
            # Get callees from this file
            returncode, stdout, _ = docker_env.run_command(
                f"grep -oE '\\b[a-z_][a-z0-9_]*\\s*\\(' '{func_file}' 2>/dev/null | sort -u || true",
                timeout=15
            )
            if returncode == 0 and stdout.strip():
                callees = []
                for line in stdout.strip().split('\n'):
                    callee = line.strip().rstrip('(').strip()
                    if callee and len(callee) > 2 and callee != func_name:
                        callees.append(callee)
                function_callees[func_name] = callees

    # Also search for internal functions (starting with _) in the matched files
    internal_funcs = set()
    for filepath in list(grep_matches.keys())[:20]:
        returncode, stdout, _ = docker_env.run_command(
            f"grep -oE 'def _[a-z_][a-z0-9_]*' '{filepath}' 2>/dev/null | sort -u || true",
            timeout=10
        )
        if returncode == 0 and stdout.strip():
            for line in stdout.strip().split('\n'):
                match = re.search(r'def (_[a-z_][a-z0-9_]*)', line)
                if match:
                    internal_funcs.add(match.group(1))

    # For each internal function, find its callees too
    for ifunc in list(internal_funcs)[:30]:
        # Find file where this internal function is defined
        returncode, stdout, _ = docker_env.run_command(
            f"grep -r -l --include='*.py' 'def {ifunc}' . 2>/dev/null | head -3 || true",
            timeout=10
        )
        if returncode == 0 and stdout.strip():
            ifunc_file = stdout.strip().split('\n')[0].strip().lstrip('./')
            function_files[ifunc] = ifunc_file
            # Get its callees
            returncode, stdout, _ = docker_env.run_command(
                f"grep -oE '\\b[a-z_][a-z0-9_]*\\s*\\(' '{ifunc_file}' 2>/dev/null | sort -u || true",
                timeout=10
            )
            if returncode == 0 and stdout.strip():
                callees = []
                for line in stdout.strip().split('\n'):
                    callee = line.strip().rstrip('(').strip()
                    if callee and len(callee) > 2 and callee != ifunc:
                        callees.append(callee)
                function_callees[ifunc] = callees

    # Now trace full call chain paths for each buggy function
    for func_name in buggy_functions[:10]:
        call_chain = {
            "file": function_files.get(func_name),
            "callees": function_callees.get(func_name, []),
            "callers": [],
            "deep_callees": [],      # Internal functions called directly
            "full_call_paths": [],   # Full paths like a->b->c->d
        }

        if not call_chain["file"]:
            continue

        # Find callers
        returncode, stdout, _ = docker_env.run_command(
            f"grep -r -l --include='*.py' '{func_name}(' . 2>/dev/null | head -10 || true",
            timeout=15
        )
        if returncode == 0 and stdout.strip():
            caller_files = [f.strip().lstrip('./') for f in stdout.strip().split('\n') if f.strip()]
            for cf in caller_files:
                if cf != call_chain["file"] and 'test' not in cf.lower():
                    returncode2, stdout2, _ = docker_env.run_command(
                        f"grep -B5 '{func_name}(' '{cf}' 2>/dev/null | grep -E 'def\\s+\\w+' || true",
                        timeout=10
                    )
                    if returncode2 == 0 and stdout2.strip():
                        for line in stdout2.strip().split('\n'):
                            match = re.search(r'def\s+(\w+)', line)
                            if match:
                                caller = match.group(1)
                                if caller not in call_chain["callers"]:
                                    call_chain["callers"].append(caller)

        # Trace full call paths using BFS
        def trace_paths(start_func, max_depth=5):
            """Trace all call paths from start_func up to max_depth."""
            paths = []
            queue = [(start_func, [start_func])]
            visited_paths = set()

            while queue:
                current, path = queue.pop(0)
                if len(path) > max_depth:
                    continue

                path_str = " -> ".join(path)
                if path_str in visited_paths:
                    continue
                visited_paths.add(path_str)

                # Get callees of current function
                callees = function_callees.get(current, [])
                found_next = False

                for callee in callees:
                    # Focus on internal functions or known functions
                    if callee.startswith('_') or callee in function_callees:
                        if callee not in path:  # Avoid cycles
                            new_path = path + [callee]
                            queue.append((callee, new_path))
                            found_next = True

                # Save path if it ends at an internal function or has no more callees
                if not found_next and len(path) > 1:
                    # Only save paths that reach internal functions
                    if any(p.startswith('_') for p in path[1:]):
                        paths.append(path_str)

            return paths

        full_paths = trace_paths(func_name)
        call_chain["full_call_paths"] = sorted(set(full_paths), key=len, reverse=True)[:10]

        # Extract direct internal callees
        for callee in call_chain["callees"]:
            if callee.startswith('_'):
                call_chain["deep_callees"].append(callee)

        if call_chain["file"] or call_chain["callees"] or call_chain["full_call_paths"]:
            call_chains[func_name] = call_chain
            log.info(f"[RepoStructure] Call chain for {func_name}: file={call_chain['file']}, "
                    f"callees={len(call_chain['callees'])}, paths={len(call_chain['full_call_paths'])}")
            if call_chain["full_call_paths"]:
                for p in call_chain["full_call_paths"][:3]:
                    log.info(f"[RepoStructure]   Path: {p}")

    return call_chains


def _execution_entry_node(state: dict) -> dict:
    """Pass-through node to enable fan-out to all execution agents after plan evaluation."""
    log = logging.getLogger("ExecutionEntry")
    log.info(f"[ExecutionEntry] Starting execution phase. Feasibility: {state.get('feasibility_status', 'N/A')} ({state.get('feasibility_score', 0):.3f})")
    return {}


def compile_graph():
    """
    Compile the parallel multi-agent graph with 3 parallel role planners.

    Graph structure:
      START → repo → [localizer_planner, patch_editor_planner, reproducer_planner]
        → plan_evaluation → (conditional: plan_refinement OR execution_entry)
        → [localizer, reproducer, patch_editor] → collector → END

    Each role planner generates its own plan with role-specific prompts and tools.
    Plan evaluation checks quality and alignment, with optional refinement.
    The localizer_node internally skips when feasibility is HIGH.
    All agents run in Docker containers for proper environment isolation.
    """
    g = StateGraph(GraphState)

    # Add all nodes
    g.add_node("repo", repo_node)
    g.add_node("localizer_planner", localizer_planner_node)
    g.add_node("patch_editor_planner", patch_editor_planner_node)
    g.add_node("reproducer_planner", reproducer_planner_node)
    g.add_node("plan_evaluation", plan_evaluation_node)
    g.add_node("plan_refinement", plan_refinement_node)
    g.add_node("execution_entry", _execution_entry_node)
    g.add_node("localizer", localizer_node)
    g.add_node("reproducer", reproducer_node)
    g.add_node("patch_editor", patch_editor_node)
    g.add_node("collector", collector_node)

    # Sequential: START -> repo
    g.add_edge(START, "repo")

    # Parallel planning: repo -> 3 planners
    g.add_edge("repo", "localizer_planner")
    g.add_edge("repo", "patch_editor_planner")
    g.add_edge("repo", "reproducer_planner")

    # All 3 planners -> plan_evaluation (fan-in)
    g.add_edge("localizer_planner", "plan_evaluation")
    g.add_edge("patch_editor_planner", "plan_evaluation")
    g.add_edge("reproducer_planner", "plan_evaluation")

    # Conditional routing after evaluation:
    # - LOW + no prior refinement -> refine plans
    # - Otherwise -> proceed to execution
    g.add_conditional_edges("plan_evaluation", route_after_evaluation, {
        "plan_refinement": "plan_refinement",
        "execute": "execution_entry",
    })

    # Refinement -> re-evaluate
    g.add_edge("plan_refinement", "plan_evaluation")

    # Execution fan-out: execution_entry -> all 3 agents in parallel
    # (localizer_node internally skips when feasibility is HIGH)
    g.add_edge("execution_entry", "localizer")
    g.add_edge("execution_entry", "reproducer")
    g.add_edge("execution_entry", "patch_editor")

    # All execution agents -> collector -> END
    g.add_edge("localizer", "collector")
    g.add_edge("reproducer", "collector")
    g.add_edge("patch_editor", "collector")
    g.add_edge("collector", END)

    log = logging.getLogger("GraphCompiler")
    log.info("Graph compiled: repo -> [3 planners] -> plan_evaluation -> [localizer, reproducer, patch_editor] -> collector -> END")

    return g.compile()
