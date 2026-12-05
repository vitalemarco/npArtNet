"""Enforce the hard size and complexity limits of the development standard.

The limits come from ``CONTRIBUTING.md`` (binding reference:
``mvAutoFollow/docs/03-entwicklungsstandards.md``). Every Python file under
the checked roots is parsed with ``ast``; nothing is imported or executed.

``ALLOWED`` lists known violations with a reason. It may only shrink: an
entry that no longer matches a real violation fails the test, so fixed code
cannot silently regain headroom.
"""

from __future__ import annotations

import ast
import unittest
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

# --- Repository configuration: only this block differs between repositories.
ROOT: Final = Path(__file__).resolve().parents[1]
CHECKED_ROOTS: Final = ("npArtNet", "tests", "examples")  # folders or files

MAX_FILE_LINES: Final = 250
MAX_CLASS_LINES: Final = 150
MAX_FUNCTION_LINES: Final = 40
MAX_PARAMETERS: Final = 5
MAX_NESTING: Final = 3
MAX_COMPLEXITY: Final = 10

_PUBLISHED_SIGNATURE: Final = (
    "Published on PyPI: the signature is public API and stays until a deprecation path exists."
)
_SPLIT_PLANNED: Final = (
    "Predates standard v1; to be split internally with re-exports (npArtNet refactoring plan)."
)
_EXAMPLE: Final = (
    "Predates standard v1; example script, shortened when next touched."
)

# "<relative path>::<qualified name>::<rule>" -> reason. Only ever remove entries.
ALLOWED: Final[dict[str, str]] = {
    "npArtNet/client.py::<file>::file-lines": _SPLIT_PLANNED,  # 661
    "npArtNet/client.py::ArtnetClient::class-lines": _SPLIT_PLANNED,  # 650
    "npArtNet/client.py::ArtnetClient.__init__::function-lines": _SPLIT_PLANNED,  # 70
    "npArtNet/client.py::ArtnetClient.__init__::parameters": _PUBLISHED_SIGNATURE,  # 8
    "npArtNet/client.py::ArtnetClient._build_header::function-lines": _SPLIT_PLANNED,  # 51
    "npArtNet/client.py::ArtnetClient.set_patches::function-lines": _SPLIT_PLANNED,  # 161
    "npArtNet/client.py::ArtnetClient.set_patches::complexity": _SPLIT_PLANNED,  # 23
    "npArtNet/patch.py::array_to_dmx_matrix::function-lines": _SPLIT_PLANNED,  # 65
    "npArtNet/server.py::ArtnetServer::class-lines": _SPLIT_PLANNED,  # 163
    "npArtNet/server.py::ArtnetServer.__init__::parameters": _PUBLISHED_SIGNATURE,  # 6
    "npArtNet/server.py::ArtnetServer._listen_loop::function-lines": _SPLIT_PLANNED,  # 41
    "npArtNet/server.py::ArtnetServer._listen_loop::nesting": _SPLIT_PLANNED,  # 5
    "examples/1.4_server_matrix_effect.py::main::nesting": _EXAMPLE,  # 4
    "examples/2.1_easy_patching.py::main::function-lines": _EXAMPLE,  # 45
    "examples/2.3_multi_source_patching.py::main::function-lines": _EXAMPLE,  # 52
    "examples/3.1_simple_engine.py::main::function-lines": _EXAMPLE,  # 44
    "examples/3.2_matrix_effect.py::main::function-lines": _EXAMPLE,  # 67
    "examples/3.2_matrix_effect.py::main::nesting": _EXAMPLE,  # 4
}
# --- End of repository configuration.

_Function = ast.FunctionDef | ast.AsyncFunctionDef
_BLOCKS: Final = (ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith,
                  ast.Try, ast.Match)
_BRANCHES: Final = (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While,
                    ast.ExceptHandler, ast.match_case, ast.comprehension)


@dataclass(frozen=True, slots=True)
class Violation:
    """One measured value above its hard limit."""

    path: str
    name: str
    rule: str
    value: int
    limit: int

    @property
    def key(self) -> str:
        """Return the identifier used in ``ALLOWED``."""
        return f"{self.path}::{self.name}::{self.rule}"

    def __str__(self) -> str:
        return f"{self.key} = {self.value} (limit {self.limit})"


def _length(node: ast.stmt) -> int:
    """Return the number of source lines a statement spans."""
    end = node.end_lineno if node.end_lineno is not None else node.lineno
    return end - node.lineno + 1


def _own_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Yield descendants that belong to ``node`` itself, not to nested scopes."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield child
        yield from _own_nodes(child)


class ComplexityMeter:
    """Measure nesting depth and cyclomatic complexity of one function body."""

    @staticmethod
    def complexity(function: _Function) -> int:
        """Return 1 plus decision points (branches, comprehensions, boolean operands)."""
        total = 1
        for node in _own_nodes(function):
            if isinstance(node, _BRANCHES):
                total += 1 + (len(node.ifs) if isinstance(node, ast.comprehension) else 0)
            elif isinstance(node, ast.BoolOp):
                total += len(node.values) - 1
        return total

    @classmethod
    def nesting(cls, node: ast.AST, depth: int = 0) -> int:
        """Return the deepest block nesting; ``elif`` does not add a level."""
        deepest = depth
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            deepest = max(deepest, cls.nesting(child, cls._child_depth(node, child, depth)))
        return deepest

    @staticmethod
    def _child_depth(parent: ast.AST, child: ast.AST, depth: int) -> int:
        """Return the depth of ``child``; an ``elif`` stays on its ``if`` level."""
        if not isinstance(child, _BLOCKS):
            return depth
        is_elif = isinstance(parent, ast.If) and parent.orelse == [child]
        return depth if is_elif else depth + 1


class StandardsChecker:
    """Collect hard-limit violations for one parsed source file."""

    def __init__(self, path: str, source: str) -> None:
        self._path = path
        self._source = source
        self._found: list[Violation] = []

    def check(self) -> list[Violation]:
        """Return all violations in this file."""
        self._limit("<file>", "file-lines", len(self._source.splitlines()), MAX_FILE_LINES)
        self._visit(ast.parse(self._source, filename=self._path), "")
        return self._found

    def _visit(self, node: ast.AST, prefix: str) -> None:
        """Walk classes and functions, tracking qualified names."""
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                name = prefix + child.name
                self._limit(name, "class-lines", _length(child), MAX_CLASS_LINES)
                self._visit(child, name + ".")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._check_function(child, prefix + child.name)
                self._visit(child, prefix + child.name + ".")
            else:
                self._visit(child, prefix)

    def _check_function(self, function: _Function, name: str) -> None:
        """Apply the function limits."""
        self._limit(name, "function-lines", _length(function), MAX_FUNCTION_LINES)
        self._limit(name, "parameters", self._parameters(function), MAX_PARAMETERS)
        self._limit(name, "nesting", ComplexityMeter.nesting(function), MAX_NESTING)
        self._limit(name, "complexity", ComplexityMeter.complexity(function), MAX_COMPLEXITY)

    @staticmethod
    def _parameters(function: _Function) -> int:
        """Count declared parameters, excluding ``self``/``cls`` and ``*``/``**`` catch-alls."""
        args = function.args
        positional = [*args.posonlyargs, *args.args]
        if positional and positional[0].arg in ("self", "cls"):
            positional = positional[1:]
        return len(positional) + len(args.kwonlyargs)

    def _limit(self, name: str, rule: str, value: int, limit: int) -> None:
        """Record a violation when ``value`` exceeds ``limit``."""
        if value > limit:
            self._found.append(Violation(self._path, name, rule, value, limit))


def _python_files(root: Path) -> list[Path]:
    """Return the configured files and the Python files below configured folders."""
    files: list[Path] = []
    for top in (root / name for name in CHECKED_ROOTS):
        files.extend([top] if top.is_file() else sorted(top.rglob("*.py")))
    return files


def collect_violations(root: Path = ROOT) -> list[Violation]:
    """Check every configured Python file."""
    found: list[Violation] = []
    for path in _python_files(root):
        relative = path.relative_to(root).as_posix()
        found.extend(StandardsChecker(relative, path.read_text("utf-8")).check())
    return found


class TestCodeStandards(unittest.TestCase):
    """The code base respects the hard limits, apart from listed exceptions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.violations = collect_violations()

    def test_no_unlisted_violations(self) -> None:
        unlisted = [str(v) for v in self.violations if v.key not in ALLOWED]
        self.assertEqual(unlisted, [], "\n".join(unlisted))

    def test_allowed_list_only_shrinks(self) -> None:
        current = {v.key for v in self.violations}
        stale = sorted(set(ALLOWED) - current)
        self.assertEqual(stale, [], "remove fixed entries from ALLOWED")


class TestCheckerSelf(unittest.TestCase):
    """The checker measures what the standard means."""

    def _rules(self, source: str) -> set[str]:
        return {v.rule for v in StandardsChecker("x.py", source).check()}

    def test_elif_chain_does_not_count_as_nesting(self) -> None:
        branches = "".join(f"    elif a == {i}:\n        pass\n" for i in range(5))
        self.assertNotIn("nesting", self._rules(f"def f(a):\n    if a:\n        pass\n{branches}"))

    def test_deep_nesting_is_reported(self) -> None:
        source = "def f(a):\n" + "".join(" " * 4 * i + "if a:\n" for i in range(1, 5))
        self.assertIn("nesting", self._rules(source + " " * 20 + "pass\n"))

    def test_parameters_exclude_self(self) -> None:
        method = "class C:\n    def m(self, a, b, c, d, e):\n        pass\n"
        self.assertEqual(self._rules(method), set())
        self.assertIn("parameters", self._rules("def f(a, b, c, d, e, *, g):\n    pass\n"))

    def test_complexity_counts_boolean_operands(self) -> None:
        source = "def f(a):\n    return " + " or ".join(["a"] * 11) + "\n"
        self.assertIn("complexity", self._rules(source))


if __name__ == "__main__":
    unittest.main()
