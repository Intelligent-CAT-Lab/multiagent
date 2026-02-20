# agent/optimization_utils.py
"""
Optimization utilities for improving agent efficiency through:
- Keyword extraction from problem statements (using LLM)
- File pre-filtering based on relevance
- Progress monitoring to detect stuck agents
- Dynamic step allocation based on context
"""
import json
import logging
from typing import List, Dict, Any, Set
from pathlib import Path

logger = logging.getLogger(__name__)


class KeywordExtractor:
    """Extract relevant keywords from problem statements using LLM."""

    @staticmethod
    def extract_all_keywords(problem_statement: str, model_name: str = "anthropic:claude-sonnet-4-20250514") -> Dict[str, List[str]]:
        """
        Use LLM to extract all types of keywords from problem statement.
        Returns dict with 'files', 'functions', and 'modules'.
        """
        from langchain.chat_models import init_chat_model
        from langchain_core.messages import SystemMessage, HumanMessage

        # Default empty result in case of failure
        default_result = {
            "files": [],
            "functions": [],
            "modules": [],
        }

        if not problem_statement or len(problem_statement.strip()) < 10:
            return default_result

        system_prompt = """You are an expert at analyzing software bug reports and extracting relevant code identifiers.

Given a problem statement, extract:
1. **files**: File paths or file names mentioned (e.g., "astropy/modeling/separable.py", "utils.py")
2. **functions**: Function names, method names, or class names that are relevant to the bug (e.g., "separability_matrix", "CompoundModel", "__init__")
3. **modules**: Module or package paths (e.g., "astropy.modeling", "django.db.models")

Focus on identifiers that would help locate the buggy code. Include:
- Explicitly mentioned files/functions/classes
- Functions mentioned in stack traces
- Classes or methods that exhibit the bug
- Internal functions (starting with _) if mentioned

Return ONLY valid JSON with this exact format:
{
  "files": ["file1.py", "path/to/file2.py"],
  "functions": ["function_name", "ClassName", "method_name"],
  "modules": ["module.submodule"]
}

Do not include explanations, just the JSON."""

        try:
            llm = init_chat_model(model_name, temperature=0.0)

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Extract keywords from this problem statement:\n\n{problem_statement[:4000]}")
            ]

            response = llm.invoke(messages)
            content = response.content.strip()

            # Parse JSON from response
            # Handle potential markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            result = json.loads(content)

            # Validate and clean the result
            cleaned = {
                "files": list(set(result.get("files", [])))[:20],
                "functions": list(set(result.get("functions", [])))[:30],
                "modules": list(set(result.get("modules", [])))[:10],
            }

            logger.info(f"[KeywordExtractor] LLM extracted: {len(cleaned['files'])} files, "
                       f"{len(cleaned['functions'])} functions, {len(cleaned['modules'])} modules")

            return cleaned

        except Exception as e:
            logger.warning(f"[KeywordExtractor] LLM extraction failed: {e}, using empty result")
            return default_result

    @staticmethod
    def extract_file_hints(problem_statement: str, model_name: str = "anthropic:claude-sonnet-4-20250514") -> List[str]:
        """Extract file names - delegates to extract_all_keywords."""
        return KeywordExtractor.extract_all_keywords(problem_statement, model_name).get("files", [])

    @staticmethod
    def extract_function_hints(problem_statement: str, model_name: str = "anthropic:claude-sonnet-4-20250514") -> List[str]:
        """Extract function names - delegates to extract_all_keywords."""
        return KeywordExtractor.extract_all_keywords(problem_statement, model_name).get("functions", [])

    @staticmethod
    def extract_module_hints(problem_statement: str, model_name: str = "anthropic:claude-sonnet-4-20250514") -> List[str]:
        """Extract module names - delegates to extract_all_keywords."""
        return KeywordExtractor.extract_all_keywords(problem_statement, model_name).get("modules", [])


class FilePreFilter:
    """Pre-filter repository files based on problem keywords to narrow search space."""

    @staticmethod
    def filter_relevant_files(
        all_files: List[str],
        keywords: Dict[str, List[str]],
        max_results: int = 50
    ) -> List[str]:
        """
        Filter files based on keyword relevance.
        Returns most relevant files (up to max_results).
        """
        scored_files = []

        for file_path in all_files:
            score = FilePreFilter._score_file_relevance(file_path, keywords)
            if score > 0:
                scored_files.append((file_path, score))

        # Sort by score (descending) and return top results
        scored_files.sort(key=lambda x: x[1], reverse=True)
        return [f[0] for f in scored_files[:max_results]]

    @staticmethod
    def _score_file_relevance(file_path: str, keywords: Dict[str, List[str]]) -> int:
        """
        Score a file's relevance based on keyword matches.
        Higher score = more relevant.
        """
        score = 0
        file_lower = file_path.lower()
        file_name = Path(file_path).name

        # Exact file name matches (highest priority)
        for file_hint in keywords.get("files", []):
            if file_hint.lower() in file_lower:
                score += 100
            if file_hint.lower() == file_name.lower():
                score += 200

        # Function/class name matches in file path
        for func_hint in keywords.get("functions", []):
            if func_hint.lower() in file_lower:
                score += 50
            # Bonus for matching file stem
            if func_hint.lower() in Path(file_path).stem.lower():
                score += 75

        # Module matches
        for module_hint in keywords.get("modules", []):
            module_parts = module_hint.split('.')
            if all(part in file_path for part in module_parts):
                score += 30 * len(module_parts)

        # Penalty for test files (unless explicitly mentioned)
        if '/test' in file_path or file_path.startswith('test_'):
            if not any('test' in f.lower() for f in keywords.get("files", [])):
                score -= 50

        return max(0, score)


class ProgressMonitor:
    """Monitor agent progress to detect if they're stuck or making progress."""

    def __init__(self, window_size: int = 3):
        self.window_size = window_size
        self.tool_history: List[str] = []
        self.response_history: List[str] = []

    def add_tool_call(self, tool_name: str, args: Dict[str, Any]):
        """Record a tool call."""
        tool_sig = f"{tool_name}({args})"
        self.tool_history.append(tool_sig)

    def add_response(self, response: str):
        """Record an LLM response."""
        self.response_history.append(response)  # First 100 chars

    def is_stuck(self) -> bool:
        """
        Detect if agent is stuck in a loop.
        Returns True if the last N tool calls are repetitive.
        """
        if len(self.tool_history) < self.window_size:
            return False

        recent_tools = self.tool_history[-self.window_size:]

        # Check for exact repetition
        if len(set(recent_tools)) == 1:
            return True

        # Check for alternating pattern (A, B, A, B, A, B)
        if len(set(recent_tools)) == 2:
            pattern1 = recent_tools[0::2]  # Every other starting from 0
            pattern2 = recent_tools[1::2]  # Every other starting from 1
            if len(set(pattern1)) == 1 and len(set(pattern2)) == 1:
                return True

        return False

    def get_progress_summary(self) -> str:
        """Get a summary of agent progress."""
        total_calls = len(self.tool_history)
        unique_tools = len(set([t.split('(')[0] for t in self.tool_history]))

        return f"Total tool calls: {total_calls}, Unique tools: {unique_tools}, Stuck: {self.is_stuck()}"


    # DynamicStepAllocator removed — cost-only control now used
