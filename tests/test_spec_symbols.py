"""Requirement symbols (--spec-context): extraction from Requirements/Interface text,
symbol tables, resolution at the base commit, access-convention detection, the
conformance check, and the patch editor's spec gate."""
import json
import logging
import subprocess
import sys
import textwrap

import pytest

from agent import spec_symbols as ss
from graph import graph_builder as gb

OPENLIBRARY_REQ = textwrap.dedent("""
    - The existing function `make_author` should be updated to declare `key` and `name` as strings and the return type as `Author`.
    - The existing function `make_author` should build the path using the `"/authors/"` prefix and call `web.ctx.site.new`.
    - The existing function `make_work` should be updated to accept a dictionary as input and declare its return type as `web.Storage`.
    - `make_work` should populate the `"authors"` field ... creating each author using `make_author`.
""")
OPENLIBRARY_IFACE = "No new interfaces are introduced."

NAVIDROME_IFACE = textwrap.dedent("""
    1. Type: Method\\n\\n   Name: `InPlaylist.ToSql`\\n\\n   Path: `model/criteria/operators.go`\\n\\n   Input: `ipl` (`InPlaylist`)\\n\\n   Output: `sql` (`string`), `args` (`[]interface{}`), `err` (`error`)\\n\\n   Description: Builds the SQL fragment.\\n\\n
    2. Type: Method\\n\\n   Name: `InPlaylist.MarshalJSON`\\n\\n   Path: `model/criteria/operators.go`\\n\\n   Input: `ipl` (`InPlaylist`)\\n\\n   Output: `[]byte`, `error`\\n\\n   Description: Serializes.
""")
FLIPT_IFACE = ("Yes, the golden patch introduces: 1. Type: Struct Name: InterceptorOptions Path: internal/server/auth/middleware.go "
               "Description: Configuration 2. Type: Function Name: WithServerSkipsAuthentication Path: internal/server/auth/middleware.go "
               "Input: - server (any) Output: containers.Option[InterceptorOptions] Description: Function that configures")
LRU_IFACE = textwrap.dedent("""
    ##### `func New(size int) (*Cache, error)`
    ##### Methods on `Cache`:
    ##### `func (c *Cache) Add(key, value interface{}) bool`
    ###### `type LRU struct`
""")
PY_IFACE = "Implement `def resolve(path: str, name: str, receiver=None) -> Callable` in `openlibrary/core/models.py`."


def _by_name(symbols):
    return {s.display: s for s in symbols}


# --- extraction ------------------------------------------------------------------------------

def test_extract_from_requirements_prose():
    syms = _by_name(ss.extract_spec_symbols(OPENLIBRARY_REQ, OPENLIBRARY_IFACE))
    assert syms["make_author"].kind == "function" and syms["make_author"].existing
    assert syms["make_author"].signature == "(key, name) -> Author"
    assert syms["make_work"].kind == "function" and syms["make_work"].signature == "-> web.Storage"
    assert "web.ctx.site.new" not in syms          # external 3-part call
    assert "web.Storage" not in syms               # lowercase-qualified prose token
    assert "Author" in syms and syms["Author"].kind == "unknown"
    assert not syms["make_author"].declared


def test_extract_structured_interface_entries():
    syms = _by_name(ss.extract_spec_symbols("", NAVIDROME_IFACE))
    s = syms["InPlaylist.ToSql"]
    assert (s.kind, s.qualifier, s.name, s.declared) == ("method", "InPlaylist", "ToSql", True)
    assert s.path == "model/criteria/operators.go"
    assert s.signature.startswith("() ->") and "Description" not in s.signature and "\\n" not in s.signature
    assert syms["InPlaylist.MarshalJSON"].signature == "() -> `[]byte`, `error`"


def test_extract_run_together_interface_and_kinds():
    syms = _by_name(ss.extract_spec_symbols("", FLIPT_IFACE))
    assert syms["InterceptorOptions"].kind == "struct" and syms["InterceptorOptions"].declared
    f = syms["WithServerSkipsAuthentication"]
    assert f.kind == "function" and f.path == "internal/server/auth/middleware.go"
    assert f.signature == "(server) -> containers.Option[InterceptorOptions]"


def test_extract_code_style_headers():
    syms = _by_name(ss.extract_spec_symbols("", LRU_IFACE))
    assert syms["New"].kind == "function" and syms["New"].signature == "(size int) -> (*Cache, error)"
    assert syms["Cache.Add"].kind == "method" and syms["Cache.Add"].qualifier == "Cache"
    assert syms["LRU"].kind == "struct"
    py = _by_name(ss.extract_spec_symbols("", PY_IFACE))
    assert py["resolve"].kind == "function" and py["resolve"].signature.startswith("(path: str, name: str")


def test_extract_falls_back_to_problem_statement_sections():
    ps = "# Title\nbug\n\n## Requirements\n- The function `frobnicate` must return `None`.\n\n## Interface\nNo new interfaces are introduced\n"
    syms = _by_name(ss.extract_spec_symbols(problem_statement=ps))
    assert list(syms) == ["frobnicate"] and syms["frobnicate"].kind == "function"
    assert ss.extract_spec_symbols(problem_statement="no sections here `foo()`") == []


def test_extract_is_capped_and_ordered():
    req = " ".join(f"function `f{i}` does things." for i in range(20))
    syms = ss.extract_spec_symbols(req, "")
    assert len(syms) == ss._MAX_SYMBOLS


# --- symbol tables ----------------------------------------------------------------------------

def _run_py_table(tmp_path, source, rev=""):
    f = tmp_path / "mod.py"
    f.write_text(source)
    out = subprocess.run([sys.executable, "-c", ss._PY_TABLE_SCRIPT, rev, str(f)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_python_symbol_table_scopes(tmp_path):
    table = _run_py_table(tmp_path, textwrap.dedent("""
        import web
        def make_work(doc: dict) -> web.Storage:
            def make_author(key, name):
                return key
            return doc
        class Author:
            def from_isbn(cls, isbn, *rest, **kw) -> "Author": ...
            class Inner: ...
        async def top(): ...
    """))
    rows = {(r["name"], r["scope"]): r for r in table}
    assert rows[("make_work", "")]["kind"] == "function" and rows[("make_work", "")]["sig"] == "(doc) -> web.Storage"
    assert rows[("make_author", "func:make_work")]["kind"] == "function"
    assert rows[("from_isbn", "class:Author")]["kind"] == "method"
    assert rows[("from_isbn", "class:Author")]["sig"] == "(cls, isbn, *rest, **kw) -> 'Author'"
    assert rows[("Inner", "class:Author")]["kind"] == "class"
    assert rows[("top", "")]["kind"] == "function"


def test_param_names_handles_go_and_python_signatures():
    assert ss._param_names("func (c *Cache) Add(key, value interface{}) bool") == ["key", "value"]
    assert ss._param_names("func New(size int) (*Cache, error)") == ["size"]
    assert ss._param_names("(self, isbn, *rest, **kw) -> 'Author'") == ["isbn", "rest", "kw"]
    assert ss._param_names("(key: str, name: Dict[str, int] = None) -> Author") == ["key", "name"]


def test_go_and_ts_symbol_tables():
    go = "package p\ntype InPlaylist map[string]interface{}\ntype Cache struct{ n int }\nfunc (ipl InPlaylist) ToSql() error { return nil }\nfunc (c *Cache) Add(k int) bool { return true }\nfunc New() {}\n"
    rows = {(r["name"], r["scope"]): r["kind"] for r in ss.symbol_table(_FakeDocker(sources={"a.go": go}), "/app", "a.go")}
    assert rows == {("InPlaylist", ""): "variable", ("Cache", ""): "class", ("Add", "class:Cache"): "method",
                    ("ToSql", "class:InPlaylist"): "method", ("New", ""): "function"}
    ts = "export function foo(a){}\nexport class Bar { baz(x){} }\nconst arrow = (a) => a;\n"
    rows = {(r["name"], r["scope"]): r["kind"] for r in ss.symbol_table(_FakeDocker(sources={"a.ts": ts}), "/app", "a.ts")}
    assert rows == {("foo", ""): "function", ("Bar", ""): "class", ("baz", "class:Bar"): "method", ("arrow", ""): "function"}


def test_python_symbol_table_reports_syntax_error(tmp_path):
    assert "error" in _run_py_table(tmp_path, "def broken(:\n")


class _FakeDocker:
    """Container stand-in: serves symbol tables for python files, source for others,
    git grep hits for resolution, and ls-tree for the base commit."""

    def __init__(self, tables=None, sources=None, tracked=(), defs=None, commit="abc1234"):
        self.tables, self.sources, self.tracked, self.defs, self.commit = tables or {}, sources or {}, list(tracked), defs or {}, commit
        self.repo_path = "/app"
        self.commands = []

    def run_command(self, cmd, timeout=None, **kw):
        self.commands.append(cmd)
        if "git ls-tree" in cmd:
            return 0, "\n".join(self.tracked) + "\n", ""
        if "git grep -l -E" in cmd:
            out = []
            for part in cmd.split("git grep -l -E -e ")[1:]:
                pat, _, rest = part.partition(f" {self.commit}")
                idx = rest.split("sed 's|^|")[1].split("\\t")[0]
                for name, paths in self.defs.items():
                    if name in pat:
                        out += [f"{idx}\t{self.commit}:{p}" for p in paths]
            return 0, "\n".join(out), ""
        if "python3 -c" in cmd:
            path = cmd.rsplit(" ", 1)[-1].strip("'")
            rev = "base" if f" {self.commit} " in cmd or f"'{self.commit}'" in cmd else "work"
            table = self.tables.get((path, rev))
            return (0, json.dumps(table), "") if table is not None else (1, "", "no such file")
        if "git show" in cmd or "cat " in cmd:
            path = cmd.rsplit(":", 1)[-1].strip("'") if "git show" in cmd else cmd.rsplit(" ", 1)[-1].strip("'")
            src = self.sources.get(path)
            return (0, src, "") if src is not None else (128, "", "fatal")
        return 0, "", ""


ADDBOOK = "openlibrary/plugins/upstream/addbook.py"
TEST_ADDBOOK = "openlibrary/plugins/upstream/tests/test_addbook.py"
NESTED = [{"name": "make_work", "kind": "function", "scope": "", "sig": "(doc)", "line": 69},
          {"name": "make_author", "kind": "function", "scope": "func:make_work", "sig": "(key, name)", "line": 72}]
LIFTED = [{"name": "make_author", "kind": "function", "scope": "", "sig": "(key, name) -> Author", "line": 69},
          {"name": "make_work", "kind": "function", "scope": "", "sig": "(doc) -> web.Storage", "line": 85}]


def _resolved_openlibrary(work_table):
    docker = _FakeDocker(tables={(ADDBOOK, "base"): NESTED, (ADDBOOK, "work"): work_table},
                         tracked=[ADDBOOK, TEST_ADDBOOK], defs={"make_author": [ADDBOOK], "make_work": [ADDBOOK]})
    syms = ss.extract_spec_symbols(OPENLIBRARY_REQ, OPENLIBRARY_IFACE)
    syms = ss.resolve_spec_symbols(docker, "/app", "abc1234", syms, docker.tracked)
    return docker, syms


def test_resolve_at_base_commit_records_scope_and_drops_unresolved():
    docker, syms = _resolved_openlibrary(NESTED)
    by = _by_name(syms)
    assert by["make_author"].path == ADDBOOK and by["make_author"].base_scope == "func:make_work"
    assert by["make_work"].base_scope == "" and by["make_work"].base_sig == "(doc)"
    assert "Author" not in by  # not defined in the (fake) repo, not declared in the Interface
    assert all(f" abc1234 " in c or "abc1234:" in c or "abc1234'" in c for c in docker.commands if "grep" in c or "python3" in c)


def test_resolve_prefers_the_file_defining_the_most_symbols():
    other = "scripts/partner_batch_imports.py"
    docker = _FakeDocker(tables={(ADDBOOK, "base"): NESTED,
                                 (other, "base"): [{"name": "make_author", "kind": "function", "scope": "func:contributors", "sig": "(name, _, typ)", "line": 3}]},
                         tracked=[ADDBOOK, other], defs={"make_author": [other, ADDBOOK], "make_work": [ADDBOOK]})
    syms = ss.resolve_spec_symbols(docker, "/app", "abc1234", ss.extract_spec_symbols(OPENLIBRARY_REQ, ""), docker.tracked)
    assert _by_name(syms)["make_author"].path == ADDBOOK   # addbook.py defines both symbols


def test_declared_symbols_survive_even_if_not_at_base():
    docker = _FakeDocker(tracked=["model/criteria/operators.go"])
    syms = ss.resolve_spec_symbols(docker, "/app", "abc1234", ss.extract_spec_symbols("", NAVIDROME_IFACE), docker.tracked)
    assert {s.display for s in syms} >= {"InPlaylist.ToSql", "InPlaylist.MarshalJSON"}
    assert all(s.base_scope is None for s in syms if s.declared)


def test_resolve_skips_invalid_base_commit():
    docker = _FakeDocker()
    syms = ss.extract_spec_symbols(OPENLIBRARY_REQ, "")
    assert ss.resolve_spec_symbols(docker, "/app", "HEAD", syms, ["a.py"]) == []
    assert docker.commands == []


# --- conformance ------------------------------------------------------------------------------

def test_conformance_flags_nested_required_function():
    docker, syms = _resolved_openlibrary(NESTED)
    findings = ss.check_spec_conformance(docker, "/app", [s.to_dict() for s in syms])
    assert [f["severity"] for f in findings] == ["warning"]
    assert "make_author" in findings[0]["message"] and "nested inside `make_work`" in findings[0]["message"]
    assert "addbook.make_author" in findings[0]["message"]


def test_conformance_passes_once_function_is_lifted():
    docker, syms = _resolved_openlibrary(LIFTED)
    assert ss.check_spec_conformance(docker, "/app", [s.to_dict() for s in syms]) == []


def test_conformance_errors_when_base_symbol_removed_or_demoted():
    docker, syms = _resolved_openlibrary([{"name": "make_author", "kind": "function", "scope": "", "sig": "(key, name)", "line": 1}])
    findings = {f["symbol"]: f for f in ss.check_spec_conformance(docker, "/app", [s.to_dict() for s in syms])}
    assert findings["make_work"]["severity"] == "error" and "existed at the base commit" in findings["make_work"]["message"]
    docker, syms = _resolved_openlibrary([{"name": "make_work", "kind": "function", "scope": "", "sig": "(doc)", "line": 1},
                                          {"name": "make_author", "kind": "method", "scope": "class:Helper", "sig": "(self, key, name)", "line": 5}])
    findings = {f["symbol"]: f for f in ss.check_spec_conformance(docker, "/app", [s.to_dict() for s in syms])}
    assert findings["make_author"]["severity"] == "warning" and "only as a method" in findings["make_author"]["message"]


def test_conformance_checks_methods_classes_and_signatures():
    op = "model/criteria/operators.go"
    src_ok = "package criteria\ntype InPlaylist map[string]interface{}\nfunc (ipl InPlaylist) ToSql() (string, []interface{}, error) { return \"\", nil, nil }\n"
    syms = [s.to_dict() for s in ss.extract_spec_symbols("", NAVIDROME_IFACE) if s.name == "ToSql" and s.qualifier == "InPlaylist"]
    for s in syms:
        s["path"] = op
    docker = _FakeDocker(sources={op: src_ok})
    assert ss.check_spec_conformance(docker, "/app", syms) == []
    docker = _FakeDocker(sources={op: "package criteria\ntype InPlaylist map[string]interface{}\n"})
    f = ss.check_spec_conformance(docker, "/app", syms)
    assert f and f[0]["severity"] == "error" and "InPlaylist.ToSql" in f[0]["message"]

    # signature: the issue's parameter names must be accepted
    docker, syms = _resolved_openlibrary([{"name": "make_author", "kind": "function", "scope": "", "sig": "(author_key, author_name)", "line": 1},
                                          {"name": "make_work", "kind": "function", "scope": "", "sig": "(doc)", "line": 9}])
    f = ss.check_spec_conformance(docker, "/app", [s.to_dict() for s in syms])
    assert len(f) == 1 and f[0]["severity"] == "warning" and "missing ['key', 'name']" in f[0]["message"]


def test_conformance_reports_unparseable_file():
    docker, syms = _resolved_openlibrary(None)  # working-tree table unavailable => SyntaxError / missing
    f = ss.check_spec_conformance(docker, "/app", [s.to_dict() for s in syms])
    assert f and all(x["severity"] == "error" for x in f)


# --- access convention & prompt text -----------------------------------------------------------

def test_access_convention_quotes_the_tests_import_style():
    docker = _FakeDocker(sources={TEST_ADDBOOK: "import web\nfrom .. import addbook\n\ndef test_x():\n    addbook.SaveBookHelper(None, None)\n    addbook.make_work({})\n"})
    conv = ss.detect_access_convention(docker, "/app", "abc1234", [TEST_ADDBOOK], [ADDBOOK])
    assert conv.startswith(TEST_ADDBOOK) and "from .. import addbook" in conv and "addbook.<name>(...) (2x)" in conv
    assert ss.detect_access_convention(docker, "/app", "abc1234", [], [ADDBOOK]) == ""
    # third-party modules with the same stem do not count
    docker = _FakeDocker(sources={"openlibrary/tests/accounts/test_models.py": "from requests.models import Response\n"})
    assert ss.detect_access_convention(docker, "/app", "abc1234", ["openlibrary/tests/accounts/test_models.py"], ["openlibrary/core/models.py"]) == ""
    docker = _FakeDocker(sources={"t.py": "from openlibrary.core.models import Edition\n"})
    assert "imports names directly from models" in ss.detect_access_convention(docker, "/app", "abc1234", ["t.py"], ["openlibrary/core/models.py"])


def test_format_spec_context_for_both_roles():
    _, syms = _resolved_openlibrary(NESTED)
    d = [s.to_dict() for s in syms]
    ed = ss.format_spec_context(d, "t.py: from .. import addbook", "patch_editor")
    rp = ss.format_spec_context(d, "t.py: from .. import addbook", "reproducer")
    for text in (ed, rp):
        assert "REQUIREMENT SYMBOLS" in text and "`make_author`: function in " + ADDBOOK in text
        assert "NESTED inside `make_work`" in text and "(key, name) -> Author" in text
        assert "from .. import addbook" in text
    assert "lift it to module scope" in ed and "spec check" in ed
    assert "DIRECTLY through the access path" in rp
    assert ss.format_spec_context([], "", "reproducer") == ""


# --- patch editor gate -------------------------------------------------------------------------

def _editor_with(monkeypatch, findings_seq):
    from agent import patch_editor_agent as pea
    ed = pea.PatchEditorAgent.__new__(pea.PatchEditorAgent)
    ed.spec_symbols = [{"name": "make_author"}]
    ed._spec_block_counts, ed._pending_spec_note = {}, None
    ed.docker_env = type("D", (), {"repo_path": "/app"})()
    ed.logger = logging.getLogger("t")
    posted = []
    ed.message_bus = type("B", (), {"post": lambda self, *a: posted.append(a)})()
    it = iter(findings_seq)
    monkeypatch.setattr(ss, "check_spec_conformance", lambda *a, **k: next(it))
    return ed, posted


def test_editor_spec_gate_blocks_warning_once_then_passes_with_note(monkeypatch):
    warn = [{"severity": "warning", "symbol": "make_author", "path": ADDBOOK, "message": "still nested"}]
    ed, posted = _editor_with(monkeypatch, [warn, warn, []])
    first = ed._run_spec_check()
    assert first and "WARNING: still nested" in first and "NOT posted" in first
    assert ed._run_spec_check() is None and "still nested" in ed._pending_spec_note
    assert ed._run_spec_check() is None
    assert [p[1] for p in posted] == ["spec_check", "spec_check"]


def test_editor_spec_gate_blocks_errors_up_to_three_times(monkeypatch):
    err = [{"severity": "error", "symbol": "make_work", "path": ADDBOOK, "message": "removed"}]
    ed, _ = _editor_with(monkeypatch, [err] * 5)
    assert [bool(ed._run_spec_check()) for _ in range(4)] == [True, True, True, False]


def test_editor_spec_gate_is_inert_without_symbols(monkeypatch):
    ed, posted = _editor_with(monkeypatch, [])
    ed.spec_symbols = []
    assert ed._run_spec_check() is None and posted == []


# --- graph wiring ----------------------------------------------------------------------------------

def test_graph_builds_spec_context_and_reads_localizer_files_from_bus(monkeypatch):
    from test_end_to_end import _init_state, _patch_env
    _patch_env(monkeypatch)
    docker = _FakeDocker(tables={(ADDBOOK, "base"): NESTED}, tracked=[ADDBOOK, TEST_ADDBOOK],
                         defs={"make_author": [ADDBOOK], "make_work": [ADDBOOK]},
                         sources={TEST_ADDBOOK: "from .. import addbook\naddbook.make_work({})\n"})
    monkeypatch.setattr(gb, "DockerEnvironment", lambda *a, **k: docker)
    monkeypatch.setattr(gb, "triage_node", lambda state: {"feasibility_status": "MEDIUM", "triage_buggy_files": [],
                                                           "triage_buggy_functions": ["make_work"]})

    # the localizer posts its file on the bus and returns the placeholder, as the real one does
    class _Loc:
        def __init__(self, *a, message_bus=None, **k):
            self.bus = message_bus
        def run(self):
            self.bus.post("localizer", "localized_files", f"File: {ADDBOOK}\n\nThis file contains the buggy functions.")
            return {"localizer_file": ["(findings shared via share_findings)"], "localizer_rationale": ["x"], "done_count": 1}
    monkeypatch.setattr(gb, "LocalizerAgent", _Loc)

    seen = {}
    def capture(name):
        class _A:
            def __init__(self, *a, problem=None, spec_symbols=None, **k):
                seen[name] = (problem, spec_symbols)
            def run(self):
                return {"done_count": 1}
        return _A
    monkeypatch.setattr(gb, "ReproducerAgent", capture("reproducer"))
    monkeypatch.setattr(gb, "PatchEditorAgent", capture("patch_editor"))

    state = {**_init_state(), "spec_context_enabled": True, "spec_symbols": None, "access_convention": None,
             "related_tests": None, "requirements": OPENLIBRARY_REQ, "interface": OPENLIBRARY_IFACE}
    result = gb.compile_graph(triage_sequential=True).invoke(state)

    names = {s["name"]: s for s in result["spec_symbols"]}
    assert names["make_author"]["base_scope"] == "func:make_work" and names["make_author"]["path"] == ADDBOOK
    assert [p for p, _ in result["related_tests"]] == [TEST_ADDBOOK]      # found via the bus-posted file
    assert "from .. import addbook" in result["access_convention"]
    for role in ("reproducer", "patch_editor"):
        assert "REQUIREMENT SYMBOLS" in seen[role][0] and TEST_ADDBOOK in seen[role][0]
    assert seen["patch_editor"][1] == result["spec_symbols"]
    assert seen["reproducer"][1] is None


def test_graph_spec_context_off_leaves_agents_untouched(monkeypatch):
    from test_end_to_end import _init_state, _patch_env
    _patch_env(monkeypatch)
    monkeypatch.setattr(gb, "triage_node", lambda state: {"feasibility_status": "HIGH"})
    seen = {}
    def capture(name):
        class _A:
            def __init__(self, *a, problem=None, **k):
                seen[name] = problem
            def run(self):
                return {"done_count": 1}
        return _A
    monkeypatch.setattr(gb, "ReproducerAgent", capture("reproducer"))
    monkeypatch.setattr(gb, "PatchEditorAgent", capture("patch_editor"))
    state = {**_init_state(), "spec_context_enabled": False, "spec_symbols": None, "access_convention": None,
             "related_tests": None, "requirements": OPENLIBRARY_REQ, "interface": ""}
    result = gb.compile_graph(triage_sequential=True).invoke(state)
    assert not result.get("spec_symbols") and seen["reproducer"] == seen["patch_editor"] == "bug"


def test_editor_precheck_runs_before_the_tool_posts(monkeypatch):
    """The gate must decide before share_findings posts the diff, so the reproducer never
    validates a non-conforming patch."""
    warn = [{"severity": "warning", "symbol": "make_author", "path": ADDBOOK, "message": "still nested"}]
    ed, posted = _editor_with(monkeypatch, [warn, []])
    monkeypatch.setattr(ed, "_run_build_check", lambda: None)
    blocked = ed._precheck_patch_share()
    assert blocked and blocked.startswith("[PATCH NOT SHARED]") and "still nested" in blocked
    assert [p[1] for p in posted] == ["spec_check"]           # only the finding, never the diff
    assert ed._precheck_patch_share() is None                  # conforming tree: share proceeds

    ed, posted = _editor_with(monkeypatch, [[]])
    monkeypatch.setattr(ed, "_run_build_check", lambda: "[BUILD FAILED]\nboom")
    blocked = ed._precheck_patch_share()
    assert "boom" in blocked and [p[1] for p in posted] == ["build_failed"]


ISBN_REQ = "- The method `get_isbn_or_asin(isbn_or_asin: str)` must return a tuple.\n- The method `is_valid_identifier(isbn: str, asin: str)` must return `True`.\n"
ISBN_IFACE = ("New public interfaces:\n\n- Type: Function\n\n- Name: get_isbn_or_asin\n\n- Path: openlibrary/core/models.py\n\n- Input: isbn_or_asin: str\n\n"
              "- Output: tuple[str, str]\n\n- Description: x\n\n- Type: Function\n\n- Name: is_valid_identifier\n\n- Path: openlibrary/core/models.py\n\n- Input: isbn: str, asin: str\n\n- Output: bool\n")
MODELS = "openlibrary/core/models.py"


def test_conflicting_kinds_are_kept_as_dual():
    syms = _by_name(ss.extract_spec_symbols(ISBN_REQ, ISBN_IFACE))
    s = syms["get_isbn_or_asin"]
    assert s.dual and s.declared and s.path == MODELS
    assert s.signature == "(isbn_or_asin) -> tuple[str, str]"     # name: type inputs, no stray bullet
    assert syms["is_valid_identifier"].signature == "(isbn, asin) -> bool"


def test_dual_symbol_gets_class_from_issue_body_and_needs_both_exposures():
    base = [{"name": "Edition", "kind": "class", "scope": "", "sig": "", "line": 10},
            {"name": "Work", "kind": "class", "scope": "", "sig": "", "line": 90},
            {"name": "from_isbn", "kind": "method", "scope": "class:Edition", "sig": "(cls, isbn)", "line": 12}]
    module_only = base + [{"name": "get_isbn_or_asin", "kind": "function", "scope": "", "sig": "(isbn_or_asin)", "line": 200}]
    both = module_only + [{"name": "get_isbn_or_asin", "kind": "method", "scope": "class:Edition", "sig": "(isbn_or_asin)", "line": 13}]
    docker = _FakeDocker(tables={(MODELS, "base"): base, (MODELS, "work"): module_only}, tracked=[MODELS])
    syms = ss.resolve_spec_symbols(docker, "/app", "abc1234", ss.extract_spec_symbols(ISBN_REQ, ISBN_IFACE), docker.tracked,
                                   problem_statement="Edition.from_isbn should accept ASINs. Edition lookups fail.")
    s = {x.name: x for x in syms}["get_isbn_or_asin"]
    assert s.qualifier == "Edition" and s.display == "Edition.get_isbn_or_asin" and s.base_scope is None
    f = ss.check_spec_conformance(docker, "/app", [x.to_dict() for x in syms])
    msgs = {x["symbol"]: x["message"] for x in f}
    m = msgs["Edition.get_isbn_or_asin"]
    assert "method `get_isbn_or_asin` on class `Edition`" in m and "staticmethod" in m
    docker.tables[(MODELS, "work")] = both
    assert [x["symbol"] for x in ss.check_spec_conformance(docker, "/app", [x.to_dict() for x in syms])] == ["Edition.is_valid_identifier"]
    text = ss.format_spec_context([x.to_dict() for x in syms], "", "patch_editor")
    assert "expose it BOTH ways" in text and "staticmethod on `Edition`" in text


def test_generic_names_are_dropped_unless_localized():
    files = [f"lib/pkg{i}/x.py" for i in range(12)]
    docker = _FakeDocker(tracked=files, defs={"Check": files, "Equals": files},
                         tables={(f, "base"): [{"name": "Check", "kind": "function", "scope": "", "sig": "()", "line": 1}] for f in files})
    req = "- `Check` should return nil for an empty list.\n- `Equals` should return `true`.\n"
    assert ss.resolve_spec_symbols(docker, "/app", "abc1234", ss.extract_spec_symbols(req, ""), files) == []
    syms = ss.resolve_spec_symbols(docker, "/app", "abc1234", ss.extract_spec_symbols(req, ""), files, preferred_files=["lib/pkg3/x.py"])
    assert {s.name: s.path for s in syms} == {"Check": "lib/pkg3/x.py"}


# --- JS/TS export kinds ------------------------------------------------------------------------

HOOK = "applications/mail/src/app/hooks/useShouldMoveOut.ts"


def test_js_export_kind():
    assert ss.js_export_kind("export const useShouldMoveOut = () => {};\n", "useShouldMoveOut") == "named"
    assert ss.js_export_kind("const useShouldMoveOut = () => {};\nexport default useShouldMoveOut;\n", "useShouldMoveOut") == "default"
    assert ss.js_export_kind("export const useShouldMoveOut = () => {};\nexport default useShouldMoveOut;\n", "useShouldMoveOut") == "default+named"
    assert ss.js_export_kind("export default function useShouldMoveOut() {}\n", "useShouldMoveOut") == "default"
    assert ss.js_export_kind("function a() {}\nexport { a as useShouldMoveOut, b };\n", "useShouldMoveOut") == "named"
    assert ss.js_export_kind("function useShouldMoveOut() {}\nexport { useShouldMoveOut as default };\n", "useShouldMoveOut") == "default"
    assert ss.js_export_kind("module.exports = useShouldMoveOut;\n", "useShouldMoveOut") == "default"
    assert ss.js_export_kind("const useShouldMoveOut = () => {};\n", "useShouldMoveOut") == ""
    assert ss.js_export_kind("export const useShouldMoveOutNow = 1;\n", "useShouldMoveOut") == ""


def _hook_symbols(base_src, work_src):
    docker = _FakeDocker(sources={HOOK: base_src}, tracked=[HOOK], defs={"useShouldMoveOut": [HOOK]})
    # the fake serves the same source for base and working tree; swap after resolution
    syms = ss.resolve_spec_symbols(docker, "/app", "abc1234", ss.extract_spec_symbols("- The hook `useShouldMoveOut` must return early when elements are loading.", ""), docker.tracked)
    docker.sources[HOOK] = work_src
    return docker, [s.to_dict() for s in syms]


def test_js_named_only_in_module_named_after_symbol_warns_to_add_default():
    named = "export const useShouldMoveOut = () => {};\n"
    docker, syms = _hook_symbols(named, named)
    assert syms[0]["base_export"] == "named"
    f = ss.check_spec_conformance(docker, "/app", syms)
    assert len(f) == 1 and f[0]["severity"] == "warning" and "export default useShouldMoveOut" in f[0]["message"]
    docker, syms = _hook_symbols(named, named + "export default useShouldMoveOut;\n")
    assert ss.check_spec_conformance(docker, "/app", syms) == []
    text = ss.format_spec_context(syms, "", "patch_editor")
    assert "exported as named export" in text and "export default" in text


def test_js_removing_an_existing_export_is_an_error():
    both = "export const useShouldMoveOut = () => {};\nexport default useShouldMoveOut;\n"
    docker, syms = _hook_symbols(both, "export const useShouldMoveOut = () => {};\n")
    f = ss.check_spec_conformance(docker, "/app", syms)
    assert [x["severity"] for x in f] == ["error"] and "default export" in f[0]["message"]
    docker, syms = _hook_symbols(both, "const useShouldMoveOut = () => {};\nexport default useShouldMoveOut;\n")
    f = ss.check_spec_conformance(docker, "/app", syms)
    assert [x["severity"] for x in f] == ["error"] and "named export" in f[0]["message"]
    docker, syms = _hook_symbols("export const useShouldMoveOut = () => {};\n", "const useShouldMoveOut = () => {};\n")
    f = ss.check_spec_conformance(docker, "/app", syms)
    assert f and f[0]["severity"] == "error"


def test_prose_prop_names_do_not_become_symbols():
    src = "export const elementID = 'x';\ninterface Props { onBack: () => void; }\nexport const useShouldMoveOut = () => {};\n"
    docker = _FakeDocker(sources={HOOK: src}, tracked=[HOOK], defs={"elementID": [HOOK], "onBack": [HOOK], "useShouldMoveOut": [HOOK]})
    req = "- The `useShouldMoveOut` hook must call `onBack` after comparing the provided `elementID` with the list of `elementIDs`."
    syms = ss.resolve_spec_symbols(docker, "/app", "abc1234", ss.extract_spec_symbols(req, ""), docker.tracked)
    assert [s.name for s in syms] == ["useShouldMoveOut"]
