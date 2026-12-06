"""Flag module-level or class-level functions redefined in the same scope.

Ruff's F811 only flags redefinitions of unused names, so a second top-level
`def` or class method silently shadows an earlier one that was already
referenced. This check inspects each module and class body with `ast` and
fails on any unconditional redefinition of a function name.

    uv run python tools/check_duplicate_defs.py [paths...]

Exits 1 when any duplicate definition is found. Remove the shadowed
definition or rename one of the functions.
"""

import argparse
import ast
import sys
from pathlib import Path

DEFAULT_PATHS = ("quail_b", "tests", "tools")
EXEMPT_DECORATORS = frozenset({"overload"})
EXEMPT_DECORATOR_ATTRS = frozenset({"setter", "deleter", "getter", "register"})


def _is_exempt(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id in EXEMPT_DECORATORS:
            return True
        if isinstance(decorator, ast.Attribute):
            if decorator.attr in EXEMPT_DECORATORS:
                return True
            if decorator.attr in EXEMPT_DECORATOR_ATTRS:
                return True
    return False


def _find_in_body(body: list[ast.stmt], scope: str):
    seen: dict[str, int] = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not _is_exempt(node):
                if node.name in seen:
                    yield node.lineno, seen[node.name], node.name, scope
                else:
                    seen[node.name] = node.lineno
            yield from _find_nested_classes(node.body)
        elif isinstance(node, ast.ClassDef):
            yield from _find_in_body(node.body, f"class {node.name}")
        else:
            yield from _find_nested_classes([node])


def _find_nested_classes(nodes: list[ast.stmt]):
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            yield from _find_in_body(node.body, f"class {node.name}")
        else:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.stmt):
                    yield from _find_nested_classes([child])


def duplicate_defs(source: str, filename: str = "<string>"):
    """Yield (line, first_line, name, scope) for each duplicate def."""
    tree = ast.parse(source, filename=filename)
    yield from _find_in_body(tree.body, "module")


def format_finding(
    path: Path | str, line: int, first: int, name: str, scope: str
) -> str:
    """Format one duplicate-definition error naming the fix."""
    return (
        f"{path}:{line}: duplicate definition of {name!r} in {scope} "
        f"(first defined on line {first}); "
        "remove the shadowed definition or rename one"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="*", default=DEFAULT_PATHS)
    args = parser.parse_args(argv)
    files = []
    for entry in args.paths:
        path = Path(entry)
        files.extend(sorted(path.rglob("*.py")) if path.is_dir() else [path])
    findings = 0
    for path in files:
        source = path.read_text(encoding="utf-8")
        for line, first, name, scope in duplicate_defs(source, str(path)):
            findings += 1
            print(format_finding(path, line, first, name, scope))
    if findings:
        print(
            f"{findings} duplicate function definition(s); "
            "remove each shadowed definition or rename one",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
