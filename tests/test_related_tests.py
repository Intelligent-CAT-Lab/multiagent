"""Related-test discovery (part of --spec-context): matching/ranking logic, the
in-container discovery with a fake Docker env, and graph injection."""
import subprocess

from agent import related_tests as rt
from graph import graph_builder as gb

TRACKED = [
    "openlibrary/core/models.py",
    "openlibrary/core/__init__.py",
    "openlibrary/tests/core/test_models.py",
    "openlibrary/tests/core/test_db.py",
    "openlibrary/plugins/test_isbn.py",
    "lib/server/auth.go",
    "lib/server/auth_test.go",
    "lib/server/session_test.go",
    "lib/client/client_test.go",
    "src/components/Button.tsx",
    "src/components/__tests__/Button.test.tsx",
    "src/utils/index.ts",
    "test/utils.test.ts",
]


def test_is_test_file():
    assert rt.is_test_file("openlibrary/tests/core/test_models.py")
    assert rt.is_test_file("pkg/foo_test.py")
    assert rt.is_test_file("lib/server/auth_test.go")
    assert rt.is_test_file("src/components/__tests__/Button.test.tsx")
    assert rt.is_test_file("src/a.spec.js")
    assert not rt.is_test_file("openlibrary/core/models.py")
    assert not rt.is_test_file("lib/server/auth.go")
    assert not rt.is_test_file("tests/fixtures/data.json")  # not a source file


def test_resolve_source_files_handles_partial_paths_and_placeholders():
    got = rt.resolve_source_files(
        ["core/models.py", "(not found)", "(skipped - HIGH feasibility)", "", "lib/server/auth.go",
         "openlibrary/tests/core/test_models.py"],  # test files are not sources
        TRACKED,
    )
    assert got == ["openlibrary/core/models.py", "lib/server/auth.go"]


def test_reference_symbols():
    syms = rt.reference_symbols(
        ["openlibrary/core/models.py", "openlibrary/core/__init__.py", "lib/server/auth.go"],
        ["Edition.from_isbn", "get()", "Server::authenticate", "is"],
    )
    # dotted modules for python, bare names for functions; too-short names dropped
    assert syms == ["openlibrary.core.models", "openlibrary.core", "from_isbn", "authenticate"]


def test_reference_symbols_strips_lib_and_src_roots():
    assert rt.reference_symbols(["lib/ansible/modules/copy.py", "agent/src/graph/graph_builder.py"], []) == [
        "lib.ansible.modules.copy", "ansible.modules.copy",
        "agent.src.graph.graph_builder", "graph.graph_builder",
    ]


def test_rank_orders_name_match_then_references_then_go_package():
    related = rt.rank_related_tests(
        TRACKED,
        ["openlibrary/core/models.py", "lib/server/auth.go"],
        {
            "openlibrary/plugins/test_isbn.py": {"from_isbn", "openlibrary.core.models"},
            "openlibrary/tests/core/test_db.py": {"from_isbn"},
            "openlibrary/core/models.py": {"from_isbn"},  # not a test: ignored
        },
    )
    paths = [p for p, _ in related]
    # name matches first (test_models.py, auth_test.go), then by reference count, then same Go package
    assert set(paths[:2]) == {"openlibrary/tests/core/test_models.py", "lib/server/auth_test.go"}
    assert paths[2:4] == ["openlibrary/plugins/test_isbn.py", "openlibrary/tests/core/test_db.py"]
    assert paths[4:] == ["lib/server/session_test.go"]
    assert "lib/client/client_test.go" not in paths  # different package
    assert "openlibrary/core/models.py" not in paths
    reasons = dict(related)
    assert "named after openlibrary/core/models.py" in reasons["openlibrary/tests/core/test_models.py"]
    assert reasons["openlibrary/plugins/test_isbn.py"] == "references from_isbn, openlibrary.core.models"


def test_generic_stems_are_not_name_matched():
    # src/utils/index.ts -> stem "utils", which is too generic to match test/utils.test.ts by name
    assert rt.rank_related_tests(TRACKED, ["src/utils/index.ts"], {}) == []
    assert [p for p, _ in rt.rank_related_tests(TRACKED, ["src/components/Button.tsx"], {})] == [
        "src/components/__tests__/Button.test.tsx"
    ]


def test_limit():
    assert len(rt.rank_related_tests(TRACKED, ["lib/server/auth.go"], {}, limit=1)) == 1


class _FakeDocker:
    """Answers the base-commit `git ls-tree` and git-grep loop like a real container would."""

    def __init__(self, tracked, contents, commit="abc1234"):
        self.tracked, self.contents, self.commit, self.commands = tracked, contents, commit, []

    def run_command(self, cmd, timeout=None, **kw):
        self.commands.append(cmd)
        if f"git ls-tree -r --name-only {self.commit}" in cmd:
            return 0, "\n".join(self.tracked) + "\n", ""
        out = []
        for part in cmd.split("git grep -l -w -F -e ")[1:]:
            sym = part.split(" ", 1)[0].strip("'")
            out += [f"{sym}\t{self.commit}:{p}" for p, text in self.contents.items() if sym in text]
        return 0, "\n".join(out), ""


class _LocalShell:
    """Runs the exact commands discovery would send to the container, on the host."""

    def run_command(self, cmd, timeout=None, **kw):
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _write(repo, path, text):
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)


def test_discovery_reads_only_the_base_commit(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")

    # Base commit: the buggy module, a test named after it, and one that references it
    _write(repo, "openlibrary/core/models.py", "class Edition:\n    def from_isbn(cls, isbn): ...\n")
    _write(repo, "openlibrary/tests/core/test_models.py", "def test_models(): pass\n")
    _write(repo, "openlibrary/plugins/test_isbn.py", "from openlibrary.core.models import Edition\nEdition.from_isbn(1)\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")

    # A later commit (e.g. the fix PR) adds a golden test that would match both ways
    _write(repo, "openlibrary/tests/core/test_from_isbn_new.py", "from openlibrary.core.models import Edition\nEdition.from_isbn(2)\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "later")

    # ...and the working tree/index carry more files, like an image that cherry-picked tests
    _git(repo, "checkout", "-q", base)
    _write(repo, "openlibrary/tests/test_staged.py", "Edition.from_isbn(3)\n")
    _git(repo, "add", "openlibrary/tests/test_staged.py")
    _write(repo, "openlibrary/tests/test_untracked.py", "Edition.from_isbn(4)\n")
    _write(repo, "openlibrary/tests/core/test_models.py", "Edition.from_isbn(5)  # uncommitted edit\n")

    related = rt.discover_related_tests(_LocalShell(), str(repo), ["openlibrary/core/models.py"],
                                        ["Edition.from_isbn"], base_commit=base)
    reasons = dict(related)
    assert list(reasons) == ["openlibrary/tests/core/test_models.py", "openlibrary/plugins/test_isbn.py"]
    # the uncommitted edit to test_models.py must not count as a reference either
    assert reasons["openlibrary/tests/core/test_models.py"] == "named after openlibrary/core/models.py"
    assert reasons["openlibrary/plugins/test_isbn.py"] == "references from_isbn, openlibrary.core.models"


def test_discover_uses_base_commit_in_container():
    docker = _FakeDocker(TRACKED, {"openlibrary/plugins/test_isbn.py": "Edition.from_isbn(x)"})
    related = rt.discover_related_tests(docker, "/app", ["openlibrary/core/models.py"], ["Edition.from_isbn"],
                                        base_commit="abc1234")
    assert [p for p, _ in related] == ["openlibrary/tests/core/test_models.py", "openlibrary/plugins/test_isbn.py"]
    assert all(c.startswith("cd /app && ") for c in docker.commands)
    assert "git ls-files" not in " ".join(docker.commands)


def test_discover_skips_when_base_commit_missing_or_invalid(tmp_path):
    _git(tmp_path, "init", "-q")
    assert rt.discover_related_tests(_LocalShell(), str(tmp_path), ["a.py"], [], base_commit="deadbeef" * 5) == []
    for bad in ("", "abc", "HEAD", "abc1234; rm -rf /"):
        assert rt.discover_related_tests(_FakeDocker(TRACKED, {}), "/app", ["a.py"], [], base_commit=bad) == []


def test_format_related_tests():
    assert rt.format_related_tests([]) == ""
    text = rt.format_related_tests([("tests/test_a.py", "named after a.py")])
    assert "RELATED EXISTING TESTS" in text and "  - tests/test_a.py  (named after a.py)" in text


# --- graph wiring -----------------------------------------------------------

def _run_graph(monkeypatch, enabled):
    from test_end_to_end import _init_state, _patch_env

    _patch_env(monkeypatch)
    monkeypatch.setattr(gb, "triage_node", lambda state: {
        "feasibility_status": "HIGH",
        "triage_buggy_files": ["openlibrary/core/models.py"],
        "triage_buggy_functions": ["Edition.from_isbn"],
    })
    monkeypatch.setattr(gb, "DockerEnvironment", lambda *a, **k: _FakeDocker(TRACKED, {}))

    seen = {}
    def capture(name):
        class _Agent:
            def __init__(self, *a, problem=None, **k):
                seen[name] = problem
            def run(self):
                return {"done_count": 1}
        return _Agent
    monkeypatch.setattr(gb, "ReproducerAgent", capture("reproducer"))
    monkeypatch.setattr(gb, "PatchEditorAgent", capture("patch_editor"))

    state = {**_init_state(), "spec_context_enabled": enabled, "spec_symbols": None,
             "access_convention": None, "related_tests": None, "requirements": "", "interface": ""}
    result = gb.compile_graph(triage_sequential=True).invoke(state)
    return result, seen


def test_graph_injects_related_tests_into_both_agents(monkeypatch):
    result, seen = _run_graph(monkeypatch, enabled=True)
    assert [p for p, _ in result["related_tests"]] == ["openlibrary/tests/core/test_models.py"]
    for agent in ("reproducer", "patch_editor"):
        assert "RELATED EXISTING TESTS" in seen[agent]
        assert "openlibrary/tests/core/test_models.py" in seen[agent]


def test_graph_unchanged_when_disabled(monkeypatch):
    result, seen = _run_graph(monkeypatch, enabled=False)
    assert not result.get("related_tests")
    assert seen["reproducer"] == seen["patch_editor"] == "bug"
