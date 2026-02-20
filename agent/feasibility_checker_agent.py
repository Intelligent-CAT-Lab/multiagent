# agents/feasibility_checker_agent.py
from __future__ import annotations
import ast
import json
import logging
import os
import re
from typing import Dict, List, Set, Tuple, Optional
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from .logging_utils import DetailedLogger


class CallGraphAnalyzer:
    """
    Analyzes Python codebase to build a function call graph.
    Used to verify if plan-mentioned functions are actually connected.
    """

    def __init__(self, repo_path: str):
        self.repo_path = repo_path
        self.call_graph: Dict[str, Set[str]] = {}  # function -> set of called functions
        self.function_to_file: Dict[str, str] = {}  # function -> file path
        self.class_methods: Dict[str, Set[str]] = {}  # class -> set of methods
        self.log = logging.getLogger("CallGraphAnalyzer")

    def _extract_function_calls(self, node: ast.AST) -> Set[str]:
        """Extract all function/method calls from an AST node."""
        calls = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    calls.add(child.func.id)
                elif isinstance(child.func, ast.Attribute):
                    calls.add(child.func.attr)
        return calls

    def _parse_file(self, file_path: str) -> None:
        """Parse a Python file and extract function definitions and calls."""
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                source = f.read()
            tree = ast.parse(source)
        except (SyntaxError, UnicodeDecodeError) as e:
            return

        rel_path = os.path.relpath(file_path, self.repo_path)

        for node in ast.walk(tree):
            # Handle top-level functions
            if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
                func_name = node.name
                self.function_to_file[func_name] = rel_path
                calls = self._extract_function_calls(node)
                self.call_graph[func_name] = calls

            # Handle class methods
            elif isinstance(node, ast.ClassDef):
                class_name = node.name
                self.class_methods[class_name] = set()
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        method_name = item.name
                        full_name = f"{class_name}.{method_name}"
                        self.class_methods[class_name].add(method_name)
                        self.function_to_file[full_name] = rel_path
                        self.function_to_file[method_name] = rel_path  # Also index by method name alone
                        calls = self._extract_function_calls(item)
                        self.call_graph[full_name] = calls
                        self.call_graph[method_name] = calls  # Also index by method name alone

    def build_graph(self, target_files: Optional[Set[str]] = None) -> None:
        """
        Build call graph from repository.

        Args:
            target_files: If provided, only analyze these files (for efficiency)
        """
        if target_files:
            # Only analyze specified files
            for file_pattern in target_files:
                # Handle both exact paths and patterns
                for root, dirs, files in os.walk(self.repo_path):
                    for fname in files:
                        if fname.endswith('.py'):
                            full_path = os.path.join(root, fname)
                            rel_path = os.path.relpath(full_path, self.repo_path)
                            if file_pattern in rel_path or rel_path.endswith(file_pattern):
                                self._parse_file(full_path)
        else:
            # Analyze all Python files (slower)
            for root, dirs, files in os.walk(self.repo_path):
                # Skip common non-source directories
                dirs[:] = [d for d in dirs if d not in ['.git', '__pycache__', 'node_modules', '.tox', 'venv', 'env']]
                for fname in files:
                    if fname.endswith('.py'):
                        self._parse_file(os.path.join(root, fname))

        self.log.debug(f"[CallGraph] Built graph with {len(self.call_graph)} functions from {len(set(self.function_to_file.values()))} files")

    def are_connected(self, func1: str, func2: str, max_depth: int = 3) -> Tuple[bool, List[str]]:
        """
        Check if two functions are connected in the call graph.

        Returns:
            (is_connected, path): Whether connected and the call path if found
        """
        # Normalize function names (handle Class.method format)
        func1_variants = {func1, func1.split('.')[-1] if '.' in func1 else func1}
        func2_variants = {func2, func2.split('.')[-1] if '.' in func2 else func2}

        # BFS to find connection
        for start in func1_variants:
            if start not in self.call_graph:
                continue

            visited = {start}
            queue = [(start, [start])]

            while queue:
                current, path = queue.pop(0)

                if len(path) > max_depth:
                    continue

                # Check if current function calls func2
                if current in self.call_graph:
                    for called in self.call_graph[current]:
                        if called in func2_variants:
                            return True, path + [called]
                        if called not in visited and called in self.call_graph:
                            visited.add(called)
                            queue.append((called, path + [called]))

        # Try reverse direction
        for start in func2_variants:
            if start not in self.call_graph:
                continue

            visited = {start}
            queue = [(start, [start])]

            while queue:
                current, path = queue.pop(0)

                if len(path) > max_depth:
                    continue

                if current in self.call_graph:
                    for called in self.call_graph[current]:
                        if called in func1_variants:
                            return True, list(reversed(path + [called]))
                        if called not in visited and called in self.call_graph:
                            visited.add(called)
                            queue.append((called, path + [called]))

        return False, []

    def get_connected_components(self, functions: Set[str]) -> Tuple[float, Dict]:
        """
        Calculate what fraction of mentioned functions are connected.

        Returns:
            (coherence_score, details): Score 0-1 and analysis details
        """
        if len(functions) < 2:
            return 1.0, {"reason": "Less than 2 functions to compare", "connections": []}

        functions_list = list(functions)
        connections_found = []
        total_pairs = 0
        connected_pairs = 0

        for i in range(len(functions_list)):
            for j in range(i + 1, len(functions_list)):
                func1, func2 = functions_list[i], functions_list[j]
                total_pairs += 1
                is_connected, path = self.are_connected(func1, func2)
                if is_connected:
                    connected_pairs += 1
                    connections_found.append({
                        "from": func1,
                        "to": func2,
                        "path": path
                    })

        coherence_score = connected_pairs / total_pairs if total_pairs > 0 else 0.0

        return coherence_score, {
            "total_pairs": total_pairs,
            "connected_pairs": connected_pairs,
            "connections": connections_found
        }


class FeasibilityCheckerAgent:
    """
    Analyzes generated plans to check feasibility before execution.

    ==========================================================================
    FEASIBILITY SCORING FRAMEWORK (v2)
    ==========================================================================

    This framework assesses plan quality through FOUR dimensions:

    1. LOCALIZATION-EDIT CONSISTENCY (30% weight)
       -----------------------------------------
       Measures whether localizer and patch editor plans target the same
       files and functions/classes.

       Why it matters: If localizer finds bug in function A but patch editor
       plans to modify function B, the agents will not coordinate effectively.

    2. REPRODUCER CONSISTENCY (25% weight)
       -----------------------------------
       Measures whether reproducer plan tests the same functions/areas
       that localizer identifies and patch editor modifies.

       Why it matters: The reproduction test must validate what gets fixed.
       A reproducer testing unrelated functionality provides no validation.

    3. CALL CHAIN COHERENCE (25% weight)
       ---------------------------------
       Verifies if mentioned functions are actually connected in the codebase
       call graph (function A calls B, B calls C, etc.)

       Why it matters: If plan mentions functions that have no relationship
       in the code, it indicates misunderstanding of the codebase structure.

    4. STEP CLARITY (20% weight)
       -------------------------
       Assesses whether plans have clear, actionable steps with specific
       targets (file names, function names, line numbers).

       Why it matters: Vague plans lead to exploratory behavior and wasted
       computation. Clear directives enable focused execution.

    ==========================================================================
    FORMULA
    ==========================================================================

    F = 0.30 * LocEditConsistency
      + 0.25 * ReproducerConsistency
      + 0.25 * CallChainCoherence
      + 0.20 * StepClarity

    ==========================================================================
    THRESHOLDS
    ==========================================================================

    - HIGH (≥0.7): Plans are coherent, consistent, and actionable.
    - MEDIUM (≥0.4): Plans have some issues but may succeed.
    - LOW (<0.4): Plans need refinement before execution.

    ==========================================================================
    """

    def __init__(self, model_name: str = "anthropic:claude-sonnet-4-20250514", temperature: float = 0.0):
        self.model = init_chat_model(model_name, temperature=temperature)
        self.log = logging.getLogger("FeasibilityCheckerAgent")
        self.call_graph_analyzer: Optional[CallGraphAnalyzer] = None

    def set_repo_path(self, repo_path: str):
        """Set repository path for call chain analysis."""
        self.call_graph_analyzer = CallGraphAnalyzer(repo_path)

    def extract_file_mentions(self, plan_text: str) -> Set[str]:
        """
        Extract potential file paths from plan text.
        Handles both free-form text and structured JSON plans.
        Looks for patterns like:
        - path/to/file.py
        - module_name.py
        - file mentions in brackets or quotes
        - JSON "target_file" fields from structured plans
        """
        files = set()

        # JSON extraction: parse target_file fields from structured plans
        try:
            plan_obj = json.loads(plan_text)
            if isinstance(plan_obj, dict):
                for step in plan_obj.get("steps", []):
                    tf = step.get("target_file")
                    if tf:
                        files.add(tf)
        except (json.JSONDecodeError, TypeError):
            pass  # Not JSON, fall through to regex extraction

        # Pattern 1: Path-like patterns (e.g., astropy/modeling/separable.py)
        path_pattern = r'\b[\w/]+\.py\b'
        files.update(re.findall(path_pattern, plan_text, re.IGNORECASE))

        # Pattern 2: Quoted files
        quoted_pattern = r'["\']([^"\']+\.py)["\']'
        files.update(re.findall(quoted_pattern, plan_text))

        # Pattern 3: Common file indicators
        file_indicators = [
            r'file[s]?\s*[:\-]?\s*([\w/]+\.py)',
            r'modify\s+([\w/]+\.py)',
            r'inspect\s+([\w/]+\.py)',
            r'in\s+([\w/]+\.py)',
        ]
        for pattern in file_indicators:
            files.update(re.findall(pattern, plan_text, re.IGNORECASE))

        return files

    def extract_function_class_mentions(self, plan_text: str) -> Set[str]:
        """
        Extract function and class names from plan text.
        Handles both free-form text and structured JSON plans.
        Looks for:
        - CamelCase class names
        - snake_case function names
        - Explicit mentions with keywords
        - JSON "target_function" fields from structured plans
        """
        entities = set()

        # JSON extraction: parse target_function fields from structured plans
        try:
            plan_obj = json.loads(plan_text)
            if isinstance(plan_obj, dict):
                ep = plan_obj.get("entry_point")
                if ep:
                    entities.add(ep)
                for step in plan_obj.get("steps", []):
                    tfn = step.get("target_function")
                    if tfn:
                        entities.add(tfn)
        except (json.JSONDecodeError, TypeError):
            pass  # Not JSON, fall through to regex extraction

        # Pattern 1: Explicit function/class mentions
        explicit_patterns = [
            r'function[s]?\s*[:\-]?\s*`?(\w+)`?',
            r'class[es]*\s*[:\-]?\s*`?(\w+)`?',
            r'method[s]?\s*[:\-]?\s*`?(\w+)`?',
            r'def\s+(\w+)',
            r'class\s+(\w+)',
        ]
        for pattern in explicit_patterns:
            entities.update(re.findall(pattern, plan_text, re.IGNORECASE))

        # Pattern 2: Code-like identifiers in backticks
        backtick_pattern = r'`(\w+)`'
        entities.update(re.findall(backtick_pattern, plan_text))

        # Pattern 3: CamelCase (likely classes)
        camel_case_pattern = r'\b([A-Z][a-z]+[A-Z]\w*)\b'
        entities.update(re.findall(camel_case_pattern, plan_text))

        # Pattern 4: snake_case functions (at least one underscore, not all caps)
        snake_case_pattern = r'\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b'
        for match in re.findall(snake_case_pattern, plan_text):
            # Filter out common non-function patterns
            if match not in ['__init__', '__main__', 'if_else', 'for_loop']:
                entities.add(match)

        # Filter out common words that aren't code entities
        common_words = {'the', 'and', 'for', 'this', 'that', 'with', 'from', 'into',
                       'step', 'file', 'code', 'test', 'plan', 'bug', 'fix', 'error',
                       'function', 'class', 'method', 'module', 'import'}
        entities = {e for e in entities if e.lower() not in common_words and len(e) > 2}

        return entities

    def calculate_loc_edit_consistency(
        self,
        localizer_files: Set[str],
        localizer_entities: Set[str],
        patch_files: Set[str],
        patch_entities: Set[str]
    ) -> Tuple[float, Dict]:
        """
        Calculate consistency between localization and edit plans.

        Criterion 1: Do localizer and patch editor target the same files/functions?

        Returns:
            (consistency_score, details)
        """
        # File consistency (Jaccard similarity)
        file_intersection = localizer_files & patch_files
        file_union = localizer_files | patch_files
        file_consistency = len(file_intersection) / len(file_union) if file_union else 0.0

        # Entity consistency (Jaccard similarity)
        entity_intersection = localizer_entities & patch_entities
        entity_union = localizer_entities | patch_entities
        entity_consistency = len(entity_intersection) / len(entity_union) if entity_union else 0.0

        # Combined score - files weighted more heavily
        consistency_score = 0.6 * file_consistency + 0.4 * entity_consistency

        details = {
            "file_consistency": round(file_consistency, 3),
            "entity_consistency": round(entity_consistency, 3),
            "common_files": list(file_intersection),
            "common_entities": list(entity_intersection),
            "localizer_only_files": list(localizer_files - patch_files),
            "patch_only_files": list(patch_files - localizer_files),
            "localizer_only_entities": list(localizer_entities - patch_entities),
            "patch_only_entities": list(patch_entities - localizer_entities),
        }

        return consistency_score, details

    def calculate_reproducer_consistency(
        self,
        reproducer_files: Set[str],
        reproducer_entities: Set[str],
        localizer_files: Set[str],
        localizer_entities: Set[str],
        patch_files: Set[str],
        patch_entities: Set[str]
    ) -> Tuple[float, Dict]:
        """
        Calculate consistency between reproducer and localizer/patch plans.

        Criterion 2: Does reproducer test what localizer finds and patch modifies?

        Returns:
            (consistency_score, details)
        """
        # Combine localizer and patch targets
        target_files = localizer_files | patch_files
        target_entities = localizer_entities | patch_entities

        if not target_files and not target_entities:
            return 0.5, {"reason": "No targets identified in localizer/patch plans"}

        # Calculate coverage: what fraction of targets does reproducer mention?
        file_coverage = 0.0
        entity_coverage = 0.0

        if target_files:
            covered_files = reproducer_files & target_files
            file_coverage = len(covered_files) / len(target_files)

        if target_entities:
            covered_entities = reproducer_entities & target_entities
            entity_coverage = len(covered_entities) / len(target_entities)

        # Also check if reproducer has ANY overlap (important even if partial)
        has_file_overlap = len(reproducer_files & target_files) > 0
        has_entity_overlap = len(reproducer_entities & target_entities) > 0

        # Score calculation
        # Base coverage weighted by file (0.5) and entity (0.5)
        coverage_score = 0.5 * file_coverage + 0.5 * entity_coverage

        # Bonus for having any overlap at all
        if has_file_overlap or has_entity_overlap:
            coverage_score = max(coverage_score, 0.3)  # Minimum 0.3 if any overlap

        details = {
            "file_coverage": round(file_coverage, 3),
            "entity_coverage": round(entity_coverage, 3),
            "reproducer_files": list(reproducer_files),
            "reproducer_entities": list(reproducer_entities),
            "target_files_covered": list(reproducer_files & target_files),
            "target_entities_covered": list(reproducer_entities & target_entities),
        }

        return coverage_score, details

    def calculate_call_chain_coherence(
        self,
        all_entities: Set[str],
        target_files: Set[str]
    ) -> Tuple[float, Dict]:
        """
        Calculate call chain coherence for mentioned functions.

        Criterion 3: Are mentioned functions connected in the codebase?

        Returns:
            (coherence_score, details)
        """
        if self.call_graph_analyzer is None:
            return 0.5, {"reason": "No repository path set for call chain analysis"}

        if len(all_entities) < 2:
            return 1.0, {"reason": "Less than 2 entities to analyze for call chain"}

        # Build call graph for relevant files
        try:
            self.call_graph_analyzer.build_graph(target_files)
        except Exception as e:
            self.log.warning(f"[FeasibilityChecker] Failed to build call graph: {e}")
            return 0.5, {"reason": f"Call graph build failed: {str(e)}"}

        # Check connectivity
        coherence_score, details = self.call_graph_analyzer.get_connected_components(all_entities)

        # If no functions found in graph, give neutral score
        if details.get("total_pairs", 0) == 0:
            return 0.5, {"reason": "No function pairs found in call graph", "entities_checked": list(all_entities)}

        return coherence_score, details

    def calculate_step_clarity(self, plan_text: str) -> Tuple[float, Dict]:
        """
        Assess clarity and specificity of plan steps.

        Criterion 4: Are steps clear, numbered, and actionable?

        Returns:
            (clarity_score, details)
        """
        score = 0.0
        details = {
            "has_numbered_steps": False,
            "action_verbs_count": 0,
            "specific_targets_count": 0,
            "vague_language_count": 0,
        }

        # Check for numbered steps (1. 2. 3. or Step 1, Step 2, etc.)
        numbered_pattern = r'(?:^|\n)\s*(?:\d+\.|Step\s+\d+)'
        numbered_matches = re.findall(numbered_pattern, plan_text, re.IGNORECASE)
        has_numbered_steps = len(numbered_matches) >= 2
        details["has_numbered_steps"] = has_numbered_steps
        if has_numbered_steps:
            score += 0.25

        # Check for action verbs (directive language)
        action_verbs = [
            'modify', 'change', 'update', 'add', 'remove', 'delete', 'replace',
            'fix', 'implement', 'create', 'insert', 'edit', 'refactor',
            'search', 'find', 'locate', 'inspect', 'examine', 'read', 'view',
            'run', 'execute', 'test', 'verify', 'validate', 'check', 'confirm'
        ]
        action_count = sum(1 for verb in action_verbs if re.search(rf'\b{verb}\b', plan_text, re.IGNORECASE))
        details["action_verbs_count"] = action_count
        if action_count >= 5:
            score += 0.25
        elif action_count >= 3:
            score += 0.15
        elif action_count >= 1:
            score += 0.10

        # Check for specific targets (file:line, function names, class names)
        # Line number mentions
        line_mentions = len(re.findall(r'line\s*\d+|:\d+', plan_text, re.IGNORECASE))
        # Backtick code references
        code_refs = len(re.findall(r'`[^`]+`', plan_text))
        # File paths
        file_refs = len(re.findall(r'\b[\w/]+\.py\b', plan_text))

        specific_targets = line_mentions + code_refs + file_refs
        details["specific_targets_count"] = specific_targets
        if specific_targets >= 10:
            score += 0.30
        elif specific_targets >= 5:
            score += 0.20
        elif specific_targets >= 2:
            score += 0.10

        # Penalize vague language
        vague_phrases = [
            'might be', 'could be', 'possibly', 'maybe', 'probably',
            'somewhere', 'somehow', 'something', 'look around',
            'explore', 'investigate generally', 'check things'
        ]
        vague_count = sum(1 for phrase in vague_phrases if phrase in plan_text.lower())
        details["vague_language_count"] = vague_count
        if vague_count == 0:
            score += 0.20
        elif vague_count <= 2:
            score += 0.10

        return min(score, 1.0), details

    def generate_refinement_suggestions(
        self,
        loc_edit_consistency: float,
        reproducer_consistency: float,
        call_chain_coherence: float,
        step_clarity: float,
        loc_edit_details: Dict,
        reproducer_details: Dict,
        clarity_details: Dict
    ) -> List[str]:
        """
        Generate specific suggestions for improving plans based on the 4 criteria.

        Returns:
            List of actionable suggestions for plan refinement
        """
        suggestions = []

        # Criterion 1: Localization-Edit Consistency
        if loc_edit_consistency < 0.3:
            suggestions.append(
                "CRITICAL: Localizer and patch editor plans target different areas. "
                "Ensure both plans mention the same files and functions from the problem statement."
            )
            if loc_edit_details.get("localizer_only_files"):
                suggestions.append(
                    f"Files in localizer but not in patch plan: {', '.join(loc_edit_details['localizer_only_files'][:3])}"
                )
            if loc_edit_details.get("patch_only_files"):
                suggestions.append(
                    f"Files in patch plan but not in localizer: {', '.join(loc_edit_details['patch_only_files'][:3])}"
                )
        elif loc_edit_consistency < 0.5:
            suggestions.append(
                "Localizer and patch editor have partial overlap. Review to ensure they target the same bug location."
            )

        # Criterion 2: Reproducer Consistency
        if reproducer_consistency < 0.3:
            suggestions.append(
                "CRITICAL: Reproducer plan does not test what localizer/patch editor target. "
                "Reproducer should validate the specific functions being modified."
            )
        elif reproducer_consistency < 0.5:
            suggestions.append(
                "Reproducer has weak coverage of patch targets. Add tests for the specific functions being fixed."
            )

        # Criterion 3: Call Chain Coherence
        if call_chain_coherence < 0.3:
            suggestions.append(
                "Mentioned functions may not be connected in the codebase. "
                "Verify that the identified functions are actually related through call relationships."
            )

        # Criterion 4: Step Clarity
        if step_clarity < 0.4:
            issues = []
            if not clarity_details.get("has_numbered_steps"):
                issues.append("add numbered steps")
            if clarity_details.get("action_verbs_count", 0) < 3:
                issues.append("use more action verbs (modify, search, test)")
            if clarity_details.get("specific_targets_count", 0) < 3:
                issues.append("include specific file/function/line references")
            if clarity_details.get("vague_language_count", 0) > 2:
                issues.append("reduce vague language (might be, somewhere, etc.)")

            if issues:
                suggestions.append(f"Plan clarity issues: {', '.join(issues)}")

        return suggestions

    def run(self, plans: Dict[str, str], instance: dict, log_dir: str = "logs", repo_path: str = None) -> Dict[str, any]:
        """
        Analyze plans for feasibility using the 4-criteria framework.

        Args:
            plans: Dictionary with keys: localizer_plan, patch_editor_plan, reproducer_plan
            instance: Instance data (for logging)
            log_dir: Directory for detailed JSONL logs
            repo_path: Path to repository for call chain analysis

        Returns:
            Dictionary with feasibility analysis results
        """
        inst_id = instance.get("instance_id", "")
        detailed_log = DetailedLogger("feasibility_checker", inst_id, log_dir=log_dir)

        self.log.info(f"[FeasibilityChecker] Starting 4-criteria analysis for {inst_id}")

        # Set repo path for call chain analysis
        if repo_path:
            self.set_repo_path(repo_path)

        localizer_plan = plans.get("localizer_plan", "")
        patch_plan = plans.get("patch_editor_plan", "")
        reproducer_plan = plans.get("reproducer_plan", "")

        # Extract mentions from all plans
        localizer_files = self.extract_file_mentions(localizer_plan)
        localizer_entities = self.extract_function_class_mentions(localizer_plan)

        patch_files = self.extract_file_mentions(patch_plan)
        patch_entities = self.extract_function_class_mentions(patch_plan)

        reproducer_files = self.extract_file_mentions(reproducer_plan)
        reproducer_entities = self.extract_function_class_mentions(reproducer_plan)

        self.log.info(f"[FeasibilityChecker] Extracted mentions:")
        self.log.info(f"  - Localizer: {len(localizer_files)} files, {len(localizer_entities)} entities")
        self.log.info(f"  - Patch: {len(patch_files)} files, {len(patch_entities)} entities")
        self.log.info(f"  - Reproducer: {len(reproducer_files)} files, {len(reproducer_entities)} entities")

        # ======================================================================
        # CRITERION 1: Localization-Edit Consistency (30%)
        # ======================================================================
        loc_edit_consistency, loc_edit_details = self.calculate_loc_edit_consistency(
            localizer_files, localizer_entities,
            patch_files, patch_entities
        )
        self.log.info(f"[FeasibilityChecker] Criterion 1 (Loc-Edit Consistency): {loc_edit_consistency:.3f}")

        # ======================================================================
        # CRITERION 2: Reproducer Consistency (25%)
        # ======================================================================
        reproducer_consistency, reproducer_details = self.calculate_reproducer_consistency(
            reproducer_files, reproducer_entities,
            localizer_files, localizer_entities,
            patch_files, patch_entities
        )
        self.log.info(f"[FeasibilityChecker] Criterion 2 (Reproducer Consistency): {reproducer_consistency:.3f}")

        # ======================================================================
        # CRITERION 3: Call Chain Coherence (25%)
        # ======================================================================
        all_entities = localizer_entities | patch_entities | reproducer_entities
        all_files = localizer_files | patch_files | reproducer_files
        call_chain_coherence, call_chain_details = self.calculate_call_chain_coherence(
            all_entities, all_files
        )
        self.log.info(f"[FeasibilityChecker] Criterion 3 (Call Chain Coherence): {call_chain_coherence:.3f}")

        # ======================================================================
        # CRITERION 4: Step Clarity (20%)
        # ======================================================================
        # Analyze clarity of all three plans, weight by importance
        localizer_clarity, loc_clarity_details = self.calculate_step_clarity(localizer_plan)
        patch_clarity, patch_clarity_details = self.calculate_step_clarity(patch_plan)
        reproducer_clarity, repro_clarity_details = self.calculate_step_clarity(reproducer_plan)

        # Combined clarity: patch (50%), localizer (30%), reproducer (20%)
        step_clarity = 0.50 * patch_clarity + 0.30 * localizer_clarity + 0.20 * reproducer_clarity
        clarity_details = {
            "localizer_clarity": round(localizer_clarity, 3),
            "patch_clarity": round(patch_clarity, 3),
            "reproducer_clarity": round(reproducer_clarity, 3),
            "combined_clarity": round(step_clarity, 3),
            "patch_details": patch_clarity_details,
        }
        self.log.info(f"[FeasibilityChecker] Criterion 4 (Step Clarity): {step_clarity:.3f}")

        # ======================================================================
        # FINAL FEASIBILITY SCORE
        # ======================================================================
        # F = 0.30*LocEditConsistency + 0.25*ReproducerConsistency
        #   + 0.25*CallChainCoherence + 0.20*StepClarity
        # ======================================================================

        feasibility_score = (
            0.30 * loc_edit_consistency +
            0.25 * reproducer_consistency +
            0.25 * call_chain_coherence +
            0.20 * step_clarity
        )

        # Generate refinement suggestions
        suggestions = self.generate_refinement_suggestions(
            loc_edit_consistency, reproducer_consistency,
            call_chain_coherence, step_clarity,
            loc_edit_details, reproducer_details, clarity_details
        )

        # Determine feasibility status
        if feasibility_score >= 0.7:
            status = "HIGH"
            recommendation = "Plans are consistent, coherent, and clear. Proceed with execution."
        elif feasibility_score >= 0.4:
            status = "MEDIUM"
            recommendation = "Plans have some issues but may succeed. Monitor execution."
            if suggestions:
                recommendation += f" Issue: {suggestions[0]}"
        else:
            status = "LOW"
            recommendation = "Plans lack consistency or clarity. REFINEMENT RECOMMENDED."
            if suggestions:
                recommendation += f" Key issues: {'; '.join(suggestions[:2])}"

        result = {
            "feasibility_status": status,
            "feasibility_score": round(feasibility_score, 3),
            # New 4-criteria breakdown
            "score_breakdown": {
                "loc_edit_consistency": round(loc_edit_consistency, 3),
                "loc_edit_consistency_weight": 0.30,
                "reproducer_consistency": round(reproducer_consistency, 3),
                "reproducer_consistency_weight": 0.25,
                "call_chain_coherence": round(call_chain_coherence, 3),
                "call_chain_coherence_weight": 0.25,
                "step_clarity": round(step_clarity, 3),
                "step_clarity_weight": 0.20,
            },
            "criterion_details": {
                "loc_edit": loc_edit_details,
                "reproducer": reproducer_details,
                "call_chain": call_chain_details,
                "clarity": clarity_details,
            },
            "recommendation": recommendation,
            "refinement_suggestions": suggestions,
            "analysis": {
                "localizer_files": list(localizer_files),
                "localizer_entities": list(localizer_entities),
                "patch_files": list(patch_files),
                "patch_entities": list(patch_entities),
                "reproducer_files": list(reproducer_files),
                "reproducer_entities": list(reproducer_entities),
            }
        }

        # Log results with detailed breakdown
        self.log.info(f"[FeasibilityChecker] === FEASIBILITY RESULT ===")
        self.log.info(f"[FeasibilityChecker] Status: {status}, Score: {feasibility_score:.3f}")
        self.log.info(f"[FeasibilityChecker] Score breakdown:")
        self.log.info(f"  1. Loc-Edit Consistency (30%): {loc_edit_consistency:.3f}")
        self.log.info(f"  2. Reproducer Consistency (25%): {reproducer_consistency:.3f}")
        self.log.info(f"  3. Call Chain Coherence (25%): {call_chain_coherence:.3f}")
        self.log.info(f"  4. Step Clarity (20%): {step_clarity:.3f}")
        self.log.info(f"[FeasibilityChecker] Common files: {loc_edit_details.get('common_files', [])}")
        self.log.info(f"[FeasibilityChecker] Common entities: {loc_edit_details.get('common_entities', [])}")
        if suggestions:
            self.log.info(f"[FeasibilityChecker] Refinement suggestions: {len(suggestions)} issues")
            for i, suggestion in enumerate(suggestions, 1):
                self.log.info(f"  {i}. {suggestion}")

        detailed_log.log_result(result)

        return result
