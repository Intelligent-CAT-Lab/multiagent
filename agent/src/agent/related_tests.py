"""Find existing tests related to the suspected buggy code, at the base commit.

Uses only the repository as checked out for the agent (never the benchmark's
golden tests): a test file is "related" when its name mirrors a suspected buggy
file, or its content references a suspected buggy module/function.
"""
from __future__ import annotations

import logging
import os
import re
import shlex
from typing import Dict, Iterable, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

_TEST_FILE_RE = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs|testing)/"   # test directories
    r"|(^|/)test_[^/]+\.py$|_test\.py$"              # python
    r"|_test\.go$"                                    # go
    r"|\.(test|spec)\.[cm]?[jt]sx?$"                  # js / ts
)
_SOURCE_EXTS = (".py", ".go", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
# Stems too generic to identify a module by name
_GENERIC_STEMS = {"__init__", "index", "main", "utils", "util", "helpers", "types", "constants", "common"}
_MIN_SYMBOL_LEN = 4
_PLACEHOLDER_PREFIX = "("  # e.g. "(not found)", "(skipped - HIGH feasibility)"


def is_test_file(path: str) -> bool:
    return path.endswith(_SOURCE_EXTS) and bool(_TEST_FILE_RE.search(path))


def _stem(path: str) -> str:
    base = os.path.basename(path)
    for ext in (".test", ".spec"):
        base = base.replace(ext + ".", ".")
    return base.split(".", 1)[0]


def _module_stem(path: str) -> str:
    """Stem used for name matching; falls back to the directory for index/__init__ files."""
    stem = _stem(path)
    if stem in ("__init__", "index"):
        return os.path.basename(os.path.dirname(path))
    return stem


def _name_matches(test_path: str, source_stem: str) -> bool:
    t = _stem(test_path)
    return t in (f"test_{source_stem}", f"{source_stem}_test", source_stem)


def resolve_source_files(candidates: Iterable[str], tracked: List[str]) -> List[str]:
    """Map suspected paths (possibly partial) onto tracked non-test source files."""
    tracked_set = set(tracked)
    out: List[str] = []
    for c in candidates:
        c = (c or "").strip().lstrip("./")
        if not c or c.startswith(_PLACEHOLDER_PREFIX):
            continue
        if c in tracked_set:
            match = [c]
        else:
            match = [p for p in tracked if p.endswith("/" + c)][:3]
        out.extend(m for m in match if m not in out and not is_test_file(m))
    return out


def reference_symbols(source_files: List[str], functions: Iterable[str]) -> List[str]:
    """Identifiers a related test would mention: dotted python modules and function names."""
    syms: List[str] = []
    for f in source_files:
        if f.endswith(".py"):
            parts = f[:-3].split("/")
            if parts[-1] == "__init__":
                parts = parts[:-1]
            # Import path as written from the repo root, and from under a lib/ or src/
            # package root (lib/ansible/x.py is imported as ansible.x)
            roots = [i for i, p in enumerate(parts) if p in ("lib", "src")]
            for mod_parts in (parts, parts[roots[-1] + 1:] if roots else parts):
                if len(mod_parts) >= 2:
                    syms.append(".".join(mod_parts))
    for fn in functions or []:
        name = re.split(r"[.:#]", (fn or "").strip().rstrip("()"))[-1]
        if len(name) >= _MIN_SYMBOL_LEN and re.fullmatch(r"[A-Za-z_$][\w$]*", name):
            syms.append(name)
    return list(dict.fromkeys(syms))


def rank_related_tests(
    tracked: List[str],
    source_files: List[str],
    grep_hits: Dict[str, Set[str]],
    limit: int = 10,
) -> List[Tuple[str, str]]:
    """Return [(test_path, reason)], strongest evidence first.

    Order: name mirrors a source file > references the most symbols > Go test in
    the same package directory.
    """
    tests = [p for p in tracked if is_test_file(p)]
    reasons: Dict[str, List[str]] = {}
    score: Dict[str, Tuple[int, int, int]] = {}

    for src in source_files:
        stem = _module_stem(src)
        if stem in _GENERIC_STEMS:
            continue
        for t in tests:
            if _name_matches(t, stem):
                reasons.setdefault(t, []).append(f"named after {src}")
                score[t] = (1, 0, 0)

    for t, syms in grep_hits.items():
        if t not in tests:
            continue
        reasons.setdefault(t, []).append("references " + ", ".join(sorted(syms)))
        s = score.get(t, (0, 0, 0))
        score[t] = (s[0], len(syms), s[2])

    for src in source_files:
        if src.endswith(".go"):
            d = os.path.dirname(src)
            for t in tests:
                if t.endswith("_test.go") and os.path.dirname(t) == d and t not in score:
                    reasons.setdefault(t, []).append(f"same Go package as {src}")
                    score[t] = (0, 0, 1)

    ranked = sorted(score, key=lambda t: (score[t], -len(t)), reverse=True)
    return [(t, "; ".join(reasons[t])) for t in ranked[:limit]]


def list_tracked(docker_env, repo_path: str, base_commit: str) -> List[str]:
    """Paths in the base commit's tree (never the index or working tree)."""
    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", base_commit or ""):
        logger.warning(f"[RelatedTests] Invalid base commit {base_commit!r}; skipping")
        return []
    rc, out, err = docker_env.run_command(
        f"cd {shlex.quote(repo_path)} && git cat-file -e {base_commit}^{{commit}} && git ls-tree -r --name-only {base_commit}",
        timeout=120)
    if rc != 0:
        logger.warning(f"[RelatedTests] Cannot list files at base commit {base_commit[:12]}: {(err or out)[:200]}")
        return []
    return [l for l in out.splitlines() if l]


def discover_related_tests(
    docker_env,
    repo_path: str,
    candidate_files: Iterable[str],
    functions: Iterable[str],
    base_commit: str,
    limit: int = 10,
    tracked: Optional[List[str]] = None,
) -> List[Tuple[str, str]]:
    """Run the discovery inside the agent's container (read-only git commands).

    Both the file list and the content search read the base commit's tree object,
    never the index or working tree, so nothing from later commits (or files the
    image/setup added on top of the checkout) can leak in.
    """
    cd = f"cd {shlex.quote(repo_path)} && "
    if tracked is None:
        tracked = list_tracked(docker_env, repo_path, base_commit)
    if not tracked:
        return []

    sources = resolve_source_files(candidate_files, tracked)
    symbols = reference_symbols(sources, functions)
    grep_hits: Dict[str, Set[str]] = {}
    if symbols:
        # One exec: print "<symbol>\t<commit>:<file>" for every file at the base commit
        # mentioning a symbol
        loop = "; ".join(
            f"git grep -l -w -F -e {shlex.quote(s)} {base_commit} | sed 's|^|{s}\t|'" for s in symbols
        )
        rc, out, _ = docker_env.run_command(cd + f"{{ {loop}; }}", timeout=120)
        prefix = f"{base_commit}:"
        for line in out.splitlines():
            sym, _, path = line.partition("\t")
            path = path[len(prefix):] if path.startswith(prefix) else ""
            if path and is_test_file(path):
                grep_hits.setdefault(path, set()).add(sym)

    related = rank_related_tests(tracked, sources, grep_hits, limit=limit)
    logger.info(f"[RelatedTests] sources={sources} symbols={symbols} -> {len(related)} related test file(s)")
    return related


def format_related_tests(related: List[Tuple[str, str]]) -> str:
    if not related:
        return ""
    lines = [
        "",
        "==============================================================================",
        "RELATED EXISTING TESTS (found in the repository at the base commit):",
        "==============================================================================",
    ]
    lines += [f"  - {path}  ({reason})" for path, reason in related]
    lines += [
        "",
        "These tests exercise the suspected buggy code. They may not cover this bug;",
        "use them to learn how tests are written and run here, and as regression checks.",
        "==============================================================================",
    ]
    return "\n".join(lines) + "\n"
