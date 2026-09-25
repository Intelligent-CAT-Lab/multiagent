"""Requirement symbols: what the issue's Requirements / Interface sections name,
where each symbol lives at the base commit, how the repo's existing tests reach
that module, and whether a patched tree still exposes every named symbol.

Everything here is derived from the task description (which every system gets)
and the repository at the base commit -- never from gold patches or tests.
"""
from __future__ import annotations

import json
import logging
import os
import re
import shlex
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

_KIND_WORDS = {
    "function": "function", "func": "function", "helper": "function", "hook": "function",
    "component": "function", "util": "function", "utility": "function",
    "method": "method", "class": "class", "struct": "struct", "type": "type",
    "interface": "interface", "enum": "type",
}
_CLASS_KINDS = {"class", "struct", "type", "interface", "enum"}
_SKIP_NAMES = {"None", "True", "False", "self", "cls", "dict", "list", "str", "int", "bool",
               "float", "tuple", "set", "nil", "error", "string", "any", "void", "null",
               "undefined", "true", "false"}
_IDENT = r"[A-Za-z_$][\w$]*"
_MAX_SYMBOLS = 12


@dataclass
class SpecSymbol:
    name: str
    qualifier: str = ""          # class / receiver for methods (InPlaylist.ToSql -> InPlaylist)
    kind: str = "unknown"        # function | method | class | struct | type | interface | unknown
    path: str = ""               # file named by the Interface, or resolved at the base commit
    declared: bool = False       # listed in the Interface section => must exist after the patch
    existing: bool = False       # requirements call it "existing"
    signature: str = ""          # "(key: str, name: str) -> Author", as stated in the issue
    evidence: str = ""           # snippet of the requirement that names it
    base_scope: Optional[str] = None   # None = not found; "" = module level; "func:X" | "class:X"
    base_sig: str = ""
    dual: bool = False           # described as a function in one place and a method in another
    base_export: str = ""        # JS/TS only: "default", "named", "default+named" or "" at the base commit

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def display(self) -> str:
        return f"{self.qualifier}.{self.name}" if self.qualifier else self.name


# --- extraction -------------------------------------------------------------------------

def _split_sections(problem_statement: str) -> Tuple[str, str]:
    """Pull '## Requirements' and '## Interface' out of a combined problem statement."""
    def section(title):
        m = re.search(rf"^#+\s*{title}\b[^\n]*\n(.*?)(?=^#+\s|\Z)", problem_statement, re.M | re.S | re.I)
        return m.group(1) if m else ""
    return section("Requirements"), section("Interface")


def _first_paren_group(text: str) -> str:
    """Contents of the first balanced (...) group, or "" if none."""
    start = text.find("(")
    if start < 0:
        return ""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
    return text[start + 1:]


def _param_names(sig: str) -> List[str]:
    text = sig.strip()
    if text.startswith("func"):  # Go: drop `func` and a receiver group
        text = re.sub(r"^func\s*(\([^)]*\)\s*)?\w*\s*", "", text, count=1) if re.match(r"^func\s*\(", text) else text[4:]
    inner = _first_paren_group(text.split("->")[0]) if "(" in text else text
    names = []
    for part in re.split(r",(?![^\[\(]*[\]\)])", inner):
        part = part.strip().lstrip("*")
        m = re.match(rf"({_IDENT})", part)
        if m and m.group(1) not in ("self", "cls"):
            names.append(m.group(1))
    return names


def _add(symbols: Dict[str, SpecSymbol], sym: SpecSymbol) -> SpecSymbol:
    """Merge into the table keyed by display name; stronger information wins."""
    key = sym.display
    cur = symbols.get(key)
    if cur is None:
        symbols[key] = sym
        return sym
    if cur.kind == "unknown" and sym.kind != "unknown":
        cur.kind = sym.kind
    elif {cur.kind, sym.kind} == {"function", "method"}:
        cur.dual = True  # e.g. Interface "Type: Function" but Requirements "the method `x`"
        cur.qualifier = cur.qualifier or sym.qualifier
    cur.declared = cur.declared or sym.declared
    cur.existing = cur.existing or sym.existing
    cur.path = cur.path or sym.path
    cur.signature = cur.signature or sym.signature
    cur.evidence = cur.evidence or sym.evidence
    return cur


def _split_qualified(token: str) -> Optional[Tuple[str, str]]:
    token = token.strip().rstrip("()")
    token = re.sub(r"\(.*$", "", token)
    parts = [p for p in token.split(".") if p]
    if not parts or len(parts) > 2 or any(not re.fullmatch(_IDENT, p) for p in parts):
        return None
    if parts[-1] in _SKIP_NAMES or len(parts[-1]) < 2:
        return None
    return (parts[0] if len(parts) == 2 else "", parts[-1])


_FIELD_RE = re.compile(r"\**\s*(Name|Path|Input|Output|Description|Receiver)s?\**\s*:", re.I)


def _fields(block: str) -> Dict[str, str]:
    """Slice a structured Interface entry into its labelled fields."""
    marks = list(_FIELD_RE.finditer(block))
    out: Dict[str, str] = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(block)
        val = block[m.end():end].strip()
        val = re.sub(r"(^[-*]\s*)|(\s*[-*]\s*$)", "", val).strip()
        out.setdefault(m.group(1).lower(), val)
    return out


def _parse_interface(interface: str, symbols: Dict[str, SpecSymbol]) -> None:
    text = interface or ""
    if not text.strip() or re.search(r"no new interface", text, re.I):
        return

    # Structured entries: "Type: Method  Name: `InPlaylist.ToSql`  Path: `model/criteria/operators.go`
    # Input: ...  Output: ..." (numbered, markdown headers, or run together on one line)
    blocks = re.split(r"(?=(?:^|\n|\s)\**\s*(?:\d+\.\s*)?(?:#+\s*)?\**Type\**\s*:)", text)
    for block in blocks:
        m_type = re.search(r"Type\**\s*:\s*\**\s*([A-Za-z]+)", block)
        m_name = re.search(r"Name\**\s*:\s*\**\s*`?([\w.]+(?:\([^`\n]*\))?)`?", block)
        if not (m_type and m_name):
            continue
        q = _split_qualified(m_name.group(1))
        if not q:
            continue
        kind = _KIND_WORDS.get(m_type.group(1).lower(), "unknown")
        qualifier, name = q
        if kind == "method" and not qualifier:
            m_recv = re.search(r"(?:Receiver|On|Class)\**\s*:\s*`?\(?\s*\w*\s*\*?(\w+)", block)
            qualifier = m_recv.group(1) if m_recv else ""
        fields = _fields(block)
        m_path = re.search(r"`?([\w./-]+\.\w+)`?", fields.get("path", ""))
        params = [(n, ty) for n, ty in re.findall(rf"`?({_IDENT})`?\s*(?:\(\s*`?\*?(\w*)|:\s*`?\*?(\w*))", fields.get("input", ""))
                  for ty in [None]] if False else \
                 [(m.group(1), m.group(2) or m.group(3) or "") for m in
                  re.finditer(rf"`?({_IDENT})`?\s*(?:\(\s*`?\*?(\w*)|:\s*`?\*?(\w*))", fields.get("input", ""))
                  if m.group(1).lower() not in ("input", "none", "type")]
        if kind == "method" and params and (params[0][1] == qualifier or params[0][0] in ("self", "receiver", "recv")):
            params = params[1:]  # Go-style receiver listed as the first input
        sig = ""
        if "input" in fields:
            sig = "(" + ", ".join(p[0] for p in params) + ")"
            out = " ".join(fields.get("output", "").split())
            if out and out.lower() not in ("none", "-", "nothing"):
                sig += " -> " + out[:60]
        _add(symbols, SpecSymbol(name=name, qualifier=qualifier, kind=kind,
                                 path=m_path.group(1) if m_path else "", declared=True,
                                 signature=sig, evidence="Interface"))

    # Code-style headers: `func (c *Cache) Add(key, value interface{}) bool`, `type LRU struct`
    for m in re.finditer(r"`\s*func\s+(?:\(\s*\w+\s+\*?(\w+)\s*\)\s*)?(\w+)\s*\(([^`]*?)\)([^`]*)`", text):
        _add(symbols, SpecSymbol(name=m.group(2), qualifier=m.group(1) or "",
                                 kind="method" if m.group(1) else "function", declared=True,
                                 signature=f"({m.group(3).strip()}){(' -> ' + m.group(4).strip()) if m.group(4).strip() else ''}",
                                 evidence="Interface"))
    for m in re.finditer(r"`\s*type\s+(\w+)(?:\s+(struct|interface|func))?[^`]*`", text):
        kind = {"struct": "struct", "interface": "interface"}.get(m.group(2) or "", "type")
        _add(symbols, SpecSymbol(name=m.group(1), kind=kind, declared=True, evidence="Interface"))
    # Python-style signatures in prose: `def make_author(key: str, name: str) -> Author`
    for m in re.finditer(r"`\s*(?:async\s+)?def\s+(\w+)\s*(\([^`]*)`", text):
        _add(symbols, SpecSymbol(name=m.group(1), kind="function", declared=True,
                                 signature=m.group(2).strip(), evidence="Interface"))


def _parse_requirements(requirements: str, symbols: Dict[str, SpecSymbol]) -> None:
    text = requirements or ""
    # Sentences with an explicit kind word: "the existing function `make_author`", "method `X.y`",
    # "class named `Foo`"; also "`make_author` function"
    pat_before = re.compile(
        rf"(existing\s+|new\s+)?(?:(function|method|class|struct|type|interface|helper|hook|component|util|utility)s?)\s+"
        rf"(?:named\s+|called\s+)?`([\w.]+(?:\([^`]*\))?)`", re.I)
    pat_after = re.compile(rf"`([\w.]+(?:\([^`]*\))?)`\s+(function|method|class|struct|type|interface|helper|hook|component|util|utility)\b", re.I)
    for m in pat_before.finditer(text):
        q = _split_qualified(m.group(3))
        if not q:
            continue
        kind = _KIND_WORDS[m.group(2).lower()]
        if q[0] and kind == "function":
            kind = "method"
        sig = ""
        m_sig = re.search(r"\(([^`]*)\)", m.group(3))
        if m_sig:
            sig = "(" + m_sig.group(1) + ")"
        snippet = text[max(0, m.start() - 60):m.end() + 100].replace("\n", " ")
        _add(symbols, SpecSymbol(name=q[1], qualifier=q[0], kind=kind, signature=sig,
                                 existing=bool(m.group(1) and m.group(1).strip().lower() == "existing"),
                                 evidence=snippet.strip()))
    for m in pat_after.finditer(text):
        q = _split_qualified(m.group(1))
        if not q:
            continue
        kind = _KIND_WORDS[m.group(2).lower()]
        if q[0] and kind == "function":
            kind = "method"
        snippet = text[max(0, m.start() - 60):m.end() + 100].replace("\n", " ")
        _add(symbols, SpecSymbol(name=q[1], qualifier=q[0], kind=kind, evidence=snippet.strip()))

    # Signature statements: "`make_author` should ... declare `key` and `name` as strings and the
    # return type as `Author`"  ->  we only record "-> Author" when we can attribute it.
    for sym in list(symbols.values()):
        for m in re.finditer(rf"`{re.escape(sym.name)}(?:\([^`]*\))?`[^.\n]*?return(?:s| type)?\s+(?:as\s+|is\s+|the\s+|type\s+as\s+)?`([\w.\[\], ]+)`", text):
            if not sym.signature or "->" not in sym.signature:
                sym.signature = (sym.signature + " " if sym.signature else "") + "-> " + m.group(1)
            break
        m = re.search(rf"`{re.escape(sym.name)}(?:\([^`]*\))?`[^.\n]*?(?:declare|accept|take)s?\s+((?:`\w+`(?:\s*(?:,|and)\s*)?)+)\s+as\s+", text)
        if m and not sym.signature.startswith("("):
            params = re.findall(r"`(\w+)`", m.group(1))
            ret = sym.signature.split("->")[1].strip() if "->" in sym.signature else ""
            sym.signature = "(" + ", ".join(params) + ")" + (f" -> {ret}" if ret else "")

    # Bare backticked identifiers with a function-call shape or qualified form. Unknown kind;
    # they are kept only if they resolve to a definition in the repository.
    for m in re.finditer(rf"`({_IDENT}(?:\.{_IDENT})?)(\([^`]*\))?`", text):
        q = _split_qualified(m.group(1))
        if not q or m.group(1) in _SKIP_NAMES:
            continue
        if q[0] and not q[0][0].isupper():
            continue  # module/instance attribute in prose (time.Now, media_file.id), not a repo symbol
        if q[1].isupper() and len(q[1]) <= 4:
            continue  # SQL keywords and the like
        if q[1][0].isupper() or m.group(2) is not None or q[0] or "_" in q[1] or re.search(r"[a-z][A-Z]", q[1]):
            snippet = text[max(0, m.start() - 60):m.end() + 100].replace("\n", " ")
            _add(symbols, SpecSymbol(name=q[1], qualifier=q[0], evidence=snippet.strip()))


def extract_spec_symbols(requirements: str = "", interface: str = "",
                         problem_statement: str = "") -> List[SpecSymbol]:
    """Symbols the issue names, from explicit Requirements/Interface text or, failing that,
    from the matching sections of the combined problem statement."""
    if not (requirements or interface) and problem_statement:
        requirements, interface = _split_sections(problem_statement)
    # dataset strings often carry literal "\n" sequences
    requirements = (requirements or "").replace("\\n", "\n")
    interface = (interface or "").replace("\\n", "\n")
    symbols: Dict[str, SpecSymbol] = {}
    _parse_interface(interface, symbols)
    _parse_requirements(requirements, symbols)
    # explicit kinds and Interface entries first, then by first mention
    order = {"function": 0, "method": 0, "class": 0, "struct": 0, "type": 0, "interface": 0, "unknown": 1}
    ranked = sorted(symbols.values(), key=lambda s: (not s.declared, order[s.kind]))
    return ranked[:_MAX_SYMBOLS]


# --- symbol tables --------------------------------------------------------------------------

_PY_TABLE_SCRIPT = r'''
import ast, json, sys, subprocess
rev, path = sys.argv[1], sys.argv[2]
src = subprocess.check_output(["git", "show", rev + ":" + path]).decode("utf-8", "replace") if rev else open(path, encoding="utf-8", errors="replace").read()
try:
    tree = ast.parse(src)
except SyntaxError as e:
    print(json.dumps({"error": "SyntaxError: %s" % e})); sys.exit(0)
out = []
def sig(n):
    a = n.args
    parts = [x.arg for x in a.posonlyargs] + [x.arg for x in a.args]
    if a.vararg: parts.append("*" + a.vararg.arg)
    parts += [x.arg for x in a.kwonlyargs]
    if a.kwarg: parts.append("**" + a.kwarg.arg)
    ret = ""
    if n.returns is not None:
        try: ret = " -> " + ast.unparse(n.returns)
        except Exception: ret = ""
    return "(" + ", ".join(parts) + ")" + ret
def walk(node, scope):
    for ch in ast.iter_child_nodes(node):
        if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append({"name": ch.name, "kind": "function" if not scope.startswith("class:") else "method", "scope": scope, "sig": sig(ch), "line": ch.lineno})
            walk(ch, "func:" + ch.name)
        elif isinstance(ch, ast.ClassDef):
            out.append({"name": ch.name, "kind": "class", "scope": scope, "sig": "", "line": ch.lineno})
            walk(ch, "class:" + ch.name)
        else:
            walk(ch, scope)
walk(tree, "")
print(json.dumps(out))
'''


_JS_EXTS = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx")


def js_export_kind(source: str, name: str) -> str:
    """How a JS/TS module exports `name`: "default", "named", "default+named" or ""."""
    n = re.escape(name)
    default = bool(re.search(
        rf"export\s+default\s+(?:async\s+)?(?:function\s*\*?|class)\s+{n}\b"
        rf"|export\s+default\s+{n}\s*[;\n]"
        rf"|export\s*\{{[^}}]*\b{n}\s+as\s+default\b[^}}]*\}}"
        rf"|module\.exports\s*=\s*{n}\s*[;\n]", source))
    named = bool(re.search(
        rf"export\s+(?:declare\s+)?(?:const|let|var|async\s+function|function\s*\*?|class|type|interface|enum|abstract\s+class)\s+{n}\b"
        rf"|export\s*\{{[^}}]*(?<![\w$]){n}(?:\s*,|\s*\}})"
        rf"|export\s*\{{[^}}]*\bas\s+{n}\s*[,}}]"
        rf"|(?:module\.)?exports\.{n}\s*=", source))
    return "+".join(k for k, v in (("default", default), ("named", named)) if v)


def symbol_table(docker_env, repo_path: str, path: str, revision: Optional[str] = None) -> Optional[List[dict]]:
    """[{name, kind, scope, sig, line}] for one file, at `revision` or in the working tree.
    Python is parsed in the container (ast); other languages via tree-sitter on the host."""
    cd = f"cd {shlex.quote(repo_path)} && "
    if path.endswith(".py"):
        cmd = cd + f"python3 -c {shlex.quote(_PY_TABLE_SCRIPT)} {shlex.quote(revision or '')} {shlex.quote(path)}"
        rc, out, err = docker_env.run_command(cmd, timeout=60)
        if rc != 0:
            logger.warning(f"[Spec] symbol table failed for {path}: {(err or out)[:200]}")
            return None
        try:
            data = json.loads(out.strip().splitlines()[-1])
        except Exception:
            return None
        if isinstance(data, dict) and "error" in data:
            return None
        return data

    from agent.treesitter_outline import get_language_for_file, treesitter_outline
    lang = get_language_for_file(path)
    if not lang:
        return None
    src_cmd = f"git show {shlex.quote(revision)}:{shlex.quote(path)}" if revision else f"cat {shlex.quote(path)}"
    rc, out, _ = docker_env.run_command(cd + src_cmd, timeout=60)
    if rc != 0:
        return None
    try:
        outline = treesitter_outline(out, lang)
    except Exception as e:
        logger.warning(f"[Spec] tree-sitter failed for {path}: {e}")
        return None
    table = []
    is_js = path.endswith(_JS_EXTS)
    for e in outline:
        kind = e.get("kind", "")
        name = e.get("name", "")
        if is_js and kind in ("function", "variable", "class") or (is_js and kind in _CLASS_KINDS):
            e = {**e, "export": js_export_kind(out, name)}
        if kind == "function":
            recv = e.get("receiver")  # Go method on a non-struct type
            if recv:
                table.append({"name": name, "kind": "method", "scope": f"class:{recv}", "sig": e.get("sig", ""), "line": e.get("start")})
            else:
                table.append({"name": name, "kind": "function", "scope": "", "sig": e.get("sig", ""), "line": e.get("start"), "export": e.get("export", "")})
        elif kind == "variable":  # Go type alias / JS const; module-level, callable or not
            table.append({"name": name, "kind": "variable", "scope": "", "sig": e.get("sig", ""), "line": e.get("start"), "export": e.get("export", "")})
        elif kind in _CLASS_KINDS or kind == "struct":
            table.append({"name": name, "kind": "class", "scope": "", "sig": "", "line": e.get("start"), "export": e.get("export", "")})
            for m_ in e.get("methods", []) or []:
                if m_.get("kind") == "field":
                    continue
                table.append({"name": m_.get("name", ""), "kind": "method", "scope": f"class:{name}", "sig": m_.get("sig", ""), "line": m_.get("start")})
    return table


# --- resolution at the base commit -----------------------------------------------------------

_DEF_PATTERNS = {
    ".py": r"^\s*(async\s+def|def|class)\s+{n}\b",
    ".go": r"^(func\s+(\([^)]*\)\s*)?{n}\s*\(|type\s+{n}\b)",
    ".js": r"(function\s+{n}\b|class\s+{n}\b|\b{n}\s*[:=]\s*(async\s*)?(\(|function)|^\s*(export\s+)?(async\s+)?{n}\s*\()",
}
_DEF_PATTERNS.update({".jsx": _DEF_PATTERNS[".js"], ".mjs": _DEF_PATTERNS[".js"], ".cjs": _DEF_PATTERNS[".js"],
                      ".ts": _DEF_PATTERNS[".js"], ".tsx": _DEF_PATTERNS[".js"]})


_MAX_DEF_FILES = 8  # a name defined in more files than this is too generic to locate from text alone


def resolve_spec_symbols(docker_env, repo_path: str, base_commit: str, symbols: List[SpecSymbol],
                         tracked: List[str], preferred_files: Iterable[str] = (),
                         problem_statement: str = "") -> List[SpecSymbol]:
    """Find each symbol's defining file and scope at the base commit. Symbols that neither
    resolve nor are declared in the Interface are dropped (external calls, prose noise)."""
    from agent.related_tests import is_test_file

    if not re.fullmatch(r"[0-9a-fA-F]{7,40}", base_commit or "") or not symbols:
        return [s for s in symbols if s.declared]
    tracked_set = set(tracked)
    preferred = set(preferred_files)
    cd = f"cd {shlex.quote(repo_path)} && "

    # One git grep per symbol over the base tree, all in a single exec
    cmds = []
    for i, s in enumerate(symbols):
        pats = sorted({p.format(n=re.escape(s.name)) for p in _DEF_PATTERNS.values()})
        pat = "|".join(f"({p})" for p in pats)
        cmds.append(f"git grep -l -E -e {shlex.quote(pat)} {base_commit} -- '*.py' '*.go' '*.js' '*.jsx' '*.mjs' '*.cjs' '*.ts' '*.tsx' | sed 's|^|{i}\t|'")
    rc, out, _ = docker_env.run_command(cd + "{ " + "; ".join(cmds) + "; }", timeout=180)
    hits: Dict[int, List[str]] = {}
    for line in out.splitlines():
        idx, _, path = line.partition("\t")
        path = path.split(":", 1)[1] if ":" in path else path
        if idx.isdigit() and path and not is_test_file(path) and not re.match(r"(vendor|node_modules|third_party|dist|build)/", path):
            hits.setdefault(int(idx), []).append(path)

    # Symbols named together tend to live together: prefer the files that define the most of them
    colocation: Dict[str, int] = {}
    for paths in hits.values():
        for p in set(paths):
            colocation[p] = colocation.get(p, 0) + 1
    for s in symbols:
        if s.path:
            colocation[s.path] = colocation.get(s.path, 0) + 1

    resolved: List[SpecSymbol] = []
    tables: Dict[str, Optional[List[dict]]] = {}
    for i, s in enumerate(symbols):
        candidates = []
        if s.path and s.path in tracked_set:
            candidates.append(s.path)
        for p in hits.get(i, []):
            if p not in candidates:
                candidates.append(p)
        candidates.sort(key=lambda p: (p != s.path, p not in preferred, -colocation.get(p, 0), len(p)))
        if len(candidates) > _MAX_DEF_FILES and not any(p in preferred or p == s.path for p in candidates):
            logger.info(f"[Spec] `{s.display}` is defined in {len(candidates)} files; too generic to locate")
            candidates = []
        found = False
        for p in candidates[:4]:
            if p not in tables:
                tables[p] = symbol_table(docker_env, repo_path, p, revision=base_commit)
            entry = _lookup(tables[p] or [], s)
            if entry and s.kind == "unknown" and not s.qualifier and not s.name[0].isupper() and entry.get("kind") != "function":
                continue  # a prop/param/field name from prose (matches a const or an interface member), not a symbol tests call
            if entry:
                s.path, s.base_scope, s.base_sig = p, entry["scope"], " ".join((entry.get("sig") or "").split())
                s.base_export = entry.get("export", "") if p.endswith(_JS_EXTS) else ""
                if s.kind == "unknown":
                    s.kind = entry["kind"] if entry["kind"] != "method" else "method"
                    if entry["kind"] == "method":
                        s.qualifier = s.qualifier or entry["scope"].split(":", 1)[1]
                found = True
                break
        if found or s.declared:
            resolved.append(s)

    # A method whose class the text never names: pick the class the issue body mentions that is
    # defined in the symbol's file (e.g. "the method `get_isbn_or_asin`" + issue talks about Edition)
    mentioned = set(re.findall(r"\b([A-Z][A-Za-z0-9]+)\b", problem_statement or ""))
    for s in resolved:
        if s.qualifier or not s.path or not (s.dual or s.kind == "method"):
            continue
        if s.path not in tables:
            tables[s.path] = symbol_table(docker_env, repo_path, s.path, revision=base_commit)
        classes = [e["name"] for e in (tables[s.path] or []) if e.get("kind") == "class" and e.get("scope") == ""]
        named = [c for c in classes if c in mentioned]
        if len(named) == 1:
            s.qualifier = named[0]
        elif len(named) > 1:
            # prefer the class the issue mentions most often
            s.qualifier = max(named, key=lambda c: len(re.findall(rf"\b{c}\b", problem_statement)))
    return resolved


def _lookup(table: List[dict], s: SpecSymbol) -> Optional[dict]:
    matches = [e for e in table if e.get("name") == s.name]
    if not matches:
        return None
    if s.qualifier:
        for e in matches:
            if e.get("scope") == f"class:{s.qualifier}":
                return e
    # prefer module level, then methods, then nested
    matches.sort(key=lambda e: (0 if e.get("scope") == "" else 1 if e.get("scope", "").startswith("class:") else 2))
    return matches[0]


# --- access convention -----------------------------------------------------------------------

def detect_access_convention(docker_env, repo_path: str, base_commit: str, test_paths: List[str],
                             module_files: List[str]) -> str:
    """How the repo's own tests reach the modules that hold the requirement symbols, quoted from
    the test files at the base commit. E.g. "from .. import addbook" + calls "addbook.<name>(...)"."""
    stems, tops = [], set()
    for f in module_files:
        stem = os.path.basename(f).rsplit(".", 1)[0]
        if stem in ("__init__", "index"):
            stem = os.path.basename(os.path.dirname(f))
        if stem and stem not in stems:
            stems.append(stem)
        tops.add(f.split("/", 1)[0])  # the repo's own top-level package(s)
    if not stems or not test_paths:
        return ""
    # an import counts only if it is relative or rooted in the repo's own package, so
    # `from requests.models import Response` does not pass for `models`
    own = r"(?:\.+\S*|(?:" + "|".join(re.escape(t) for t in tops) + r")(?:\.\S*)?)"
    cd = f"cd {shlex.quote(repo_path)} && "
    lines_out: List[str] = []
    for t in test_paths[:3]:
        rc, src, _ = docker_env.run_command(cd + f"git show {base_commit}:{shlex.quote(t)}", timeout=60)
        if rc != 0:
            continue
        imports = [l.strip() for l in src.splitlines()
                   if any(re.search(rf"^\s*from\s+{own}\s+import\s+.*\b{re.escape(st)}\b|^\s*from\s+{own}{re.escape(st)}\s+import\b"
                                    rf"|^\s*import\s+\S*\b{re.escape(st)}\b|require\(['\"][^'\"]*\b{re.escape(st)}\b|^\s*import\s*\{{.*\}}\s*from\s*['\"][^'\"]*\b{re.escape(st)}\b", l)
                          for st in stems)]
        attr_calls = {st: len(re.findall(rf"\b{re.escape(st)}\.\w+\(", src)) for st in stems}
        attr_calls = {st: n for st, n in attr_calls.items() if n}
        direct = [st for st in stems if re.search(rf"^\s*from\s+{own}{re.escape(st)}\s+import\s+\(?\s*\w", src, re.M)]
        if not imports and not attr_calls and not direct:
            continue
        desc = f"{t}: " + "; ".join(imports[:3]) if imports else f"{t}:"
        for st, n in attr_calls.items():
            desc += f"  then calls {st}.<name>(...) ({n}x)"
        if direct:
            desc += f"  imports names directly from {', '.join(direct)}"
        lines_out.append(desc)
    return "\n".join(lines_out)


# --- conformance -----------------------------------------------------------------------------

def check_spec_conformance(docker_env, repo_path: str, symbols: List[dict]) -> List[dict]:
    """Check the working tree (the editor's container) against the requirement symbols.
    Returns findings: {severity: 'error'|'warning', symbol, path, message}."""
    findings: List[dict] = []
    tables: Dict[str, Optional[List[dict]]] = {}
    for d in symbols:
        s = SpecSymbol(**{k: v for k, v in d.items() if k in SpecSymbol.__dataclass_fields__})
        if not s.path:
            continue
        if s.path not in tables:
            tables[s.path] = symbol_table(docker_env, repo_path, s.path, revision=None)
        table = tables[s.path]
        if table is None:
            findings.append(dict(severity="error", symbol=s.display, path=s.path,
                                 message=f"{s.path} is missing or does not parse; `{s.display}` must be defined there."))
            continue
        matches = [e for e in table if e.get("name") == s.name]
        module_level = [e for e in matches if e.get("scope") == ""]
        methods = [e for e in matches if e.get("scope", "").startswith("class:")]
        nested = [e for e in matches if e.get("scope", "").startswith("func:")]
        existed = s.base_scope is not None
        must_exist = s.declared or existed
        if s.dual:
            miss = []
            if not module_level:
                miss.append(f"a module-level function `{s.name}` in {s.path}")
            ok_m = [e for e in methods if not s.qualifier or e["scope"] == f"class:{s.qualifier}"]
            if not ok_m:
                miss.append(f"a method `{s.name}` on class `{s.qualifier or '<the class the issue is about>'}`")
            if miss:
                findings.append(dict(severity="warning", symbol=s.display, path=s.path,
                                     message=(f"`{s.name}` is described as a function (Interface) AND as a method (Requirements); "
                                              f"tests may reach it either way. Missing: {' and '.join(miss)}. Define it once and expose it "
                                              f"both ways (e.g. module-level def + `{s.name} = staticmethod({s.name})` in the class).")))
            continue
        want_method = s.kind == "method" or (s.kind == "unknown" and (s.base_scope or "").startswith("class:"))
        want_class = s.kind in _CLASS_KINDS or (s.kind == "unknown" and existed and s.base_scope == "" and s.base_sig == "")

        if want_method:
            ok = [e for e in methods if not s.qualifier or e["scope"] == f"class:{s.qualifier}"]
            if not ok:
                sev = "error" if must_exist else "warning"
                where = f"class `{s.qualifier}`" if s.qualifier else "a class"
                findings.append(dict(severity=sev, symbol=s.display, path=s.path,
                                     message=f"Requirement-named method `{s.display}` is not defined on {where} in {s.path}."))
                continue
            entry = ok[0]
        elif want_class:
            if not module_level:
                findings.append(dict(severity="error" if must_exist else "warning", symbol=s.display, path=s.path,
                                     message=f"Requirement-named {s.kind if s.kind != 'unknown' else 'type'} `{s.name}` is not defined at module level in {s.path}."))
                continue
            entry = module_level[0]
        else:  # function or unknown-callable
            if module_level:
                entry = module_level[0]
            elif nested:
                enclosing = nested[0]["scope"].split(":", 1)[1]
                if s.base_scope == "" :
                    sev = "error"
                    why = f"it was module-level at the base commit and is now nested inside `{enclosing}`"
                else:
                    sev = "warning"
                    why = (f"it is nested inside `{enclosing}` (as at the base commit), so `{s.path.replace('/', '.').rsplit('.', 1)[0].split('.')[-1]}.{s.name}` "
                           f"is NOT importable and any test that calls it directly fails with AttributeError")
                findings.append(dict(severity=sev, symbol=s.display, path=s.path,
                                     message=(f"Requirement-named function `{s.name}` is not accessible at module level in {s.path}: {why}. "
                                              f"Define it at module scope with the stated signature and call it from `{enclosing}`.")))
                continue
            elif methods:
                findings.append(dict(severity="error" if s.base_scope == "" else "warning", symbol=s.display, path=s.path,
                                     message=f"Requirement-named function `{s.name}` exists only as a method ({methods[0]['scope']}) in {s.path}, not at module level."))
                continue
            else:
                findings.append(dict(severity="error" if must_exist else "warning", symbol=s.display, path=s.path,
                                     message=f"Requirement-named function `{s.name}` is not defined in {s.path}" +
                                             (" (it existed at the base commit -- do not remove or rename it)." if existed else " (the Interface declares it there).")))
                continue

        # JS/TS: the symbol must be importable the way tests import it
        if s.path.endswith(_JS_EXTS):
            exp = entry.get("export", "")
            stem = os.path.basename(s.path).rsplit(".", 1)[0]
            if "default" in s.base_export and "default" not in exp:
                findings.append(dict(severity="error", symbol=s.display, path=s.path,
                                     message=f"`{s.name}` was the default export of {s.path} at the base commit and no longer is; tests that `import {s.name} from '.../{stem}'` break."))
            elif "named" in s.base_export and "named" not in exp:
                findings.append(dict(severity="error", symbol=s.display, path=s.path,
                                     message=f"`{s.name}` was a named export of {s.path} at the base commit and no longer is; tests that `import {{ {s.name} }} from '.../{stem}'` break."))
            elif not exp:
                findings.append(dict(severity="warning", symbol=s.display, path=s.path,
                                     message=f"`{s.name}` is not exported from {s.path}; tests cannot import it."))
            elif stem == s.name and "default" not in exp:
                findings.append(dict(severity="warning", symbol=s.display, path=s.path,
                                     message=(f"{s.path} is named after `{s.name}` but only exports it as a named export; tests may "
                                              f"`import {s.name} from '.../{stem}'`. Add `export default {s.name};` alongside the named export.")))

        # signature: every parameter the issue names must be accepted
        want = _param_names(s.signature) if s.signature else []
        have = _param_names(entry.get("sig", "")) if entry.get("sig") else []
        missing = [p for p in want if p not in have]
        if want and have and missing:
            findings.append(dict(severity="warning", symbol=s.display, path=s.path,
                                 message=f"`{s.display}` signature is {entry.get('sig')} but the issue states parameters {want}; missing {missing}."))
    return findings


# --- prompt text ------------------------------------------------------------------------------

def _scope_text(s: SpecSymbol) -> str:
    if s.base_scope is None:
        return "NOT present at the base commit (new)"
    if s.base_scope == "":
        return "module-level at the base commit"
    if s.base_scope.startswith("class:"):
        return f"method of `{s.base_scope[6:]}` at the base commit"
    return f"NESTED inside `{s.base_scope[5:]}` at the base commit (not importable from the module)"


def format_spec_context(symbols: List[dict], access_convention: str, role: str) -> str:
    """The block appended to an agent's task. `role` is 'patch_editor' or 'reproducer'."""
    if not symbols:
        return ""
    syms = [SpecSymbol(**{k: v for k, v in d.items() if k in SpecSymbol.__dataclass_fields__}) for d in symbols]
    lines = [
        "",
        "==============================================================================",
        "REQUIREMENT SYMBOLS (named in the issue's Requirements/Interface; the hidden tests",
        "are likely to import and call these DIRECTLY, with the stated signatures):",
        "==============================================================================",
    ]
    for s in syms:
        kind = s.kind if s.kind != "unknown" else "symbol"
        loc = f" in {s.path}" if s.path else ""
        sig = f"; stated signature {s.signature}" if s.signature else ""
        base = f"; {_scope_text(s)}" if s.path else ""
        if s.base_sig and s.base_sig != s.signature:
            base += f", currently {s.base_sig}"
        if s.base_export:
            base += f", exported as {s.base_export.replace('+', ' and ')} export"
        tag = " [declared in Interface]" if s.declared else ""
        if s.dual:
            kind = (f"called a FUNCTION by the Interface and a METHOD by the Requirements -- expose it BOTH ways "
                    f"(module-level def + staticmethod on `{s.qualifier or 'the class the issue is about'}`)")
        lines.append(f"  - `{s.display}`: {kind}{loc}{base}{sig}{tag}")
    if access_convention:
        lines += ["", "How the repository's existing tests reach these modules (at the base commit):"]
        lines += [f"  {l}" for l in access_convention.splitlines()]
    lines.append("")
    if role == "patch_editor":
        lines += [
            "RULES FOR THESE SYMBOLS:",
            "  - Every requirement-named FUNCTION must be defined at module level of its file with the stated",
            "    signature, so `module.name(...)` works. A helper nested inside another function is invisible to",
            "    tests: lift it to module scope (keep calling it from the original place).",
            "  - Every requirement-named METHOD must exist on its class; every named CLASS/TYPE at module level.",
            "  - JS/TS: keep every existing export of a named symbol; a module named after the symbol (e.g.",
            "    useFoo.ts) must export it BOTH as a named export and as `export default`, since tests import",
            "    either way.",
            "  - Never rename or remove a requirement-named symbol that exists at the base commit.",
            "  - A deterministic spec check runs when you share your patch and blocks it until these hold.",
        ]
    else:
        lines += [
            "RULES FOR THESE SYMBOLS:",
            "  - Your reproduction test MUST call each requirement-named symbol DIRECTLY through the access path",
            "    the existing tests use (e.g. import the module and call `module.name(...)`), with the stated",
            "    signature, and assert the behaviour the requirements state. Reaching a symbol only through its",
            "    caller does not count: if `module.name` is not importable, that is a FAILURE to report.",
            "  - After applying the patch, re-check that every named symbol is still reachable this way.",
        ]
    lines.append("==============================================================================")
    return "\n".join(lines) + "\n"


def format_findings(findings: List[dict]) -> str:
    if not findings:
        return ""
    out = ["[SPEC CHECK] Requirement symbols vs. your current working tree:"]
    for f in findings:
        out.append(f"  - {f['severity'].upper()}: {f['message']}")
    return "\n".join(out)
