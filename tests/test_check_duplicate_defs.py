"""Tests for tools/check_duplicate_defs.py."""

from tools.check_duplicate_defs import duplicate_defs, format_finding, main


def test_flags_duplicate_module_level_functions():
    source_text = (
        "def helper():\n"
        "    return 1\n"
        "\n"
        "def helper():\n"
        "    return 2\n"
    )
    findings = list(duplicate_defs(source_text, "sample.py"))
    assert findings == [(4, 1, "helper", "module")]
    message = format_finding("sample.py", *findings[0])
    assert "duplicate definition of 'helper' in module" in message
    assert "first defined on line 1" in message
    assert "remove the shadowed definition or rename one" in message


def test_flags_duplicate_async_and_class_methods():
    source_text = (
        "async def run():\n"
        "    pass\n"
        "\n"
        "async def run():\n"
        "    pass\n"
        "\n"
        "class Worker:\n"
        "    def step(self):\n"
        "        pass\n"
        "    def step(self):\n"
        "        pass\n"
        "\n"
        "def outer():\n"
        "    class Nested:\n"
        "        def dup(self):\n"
        "            pass\n"
        "        def dup(self):\n"
        "            pass\n"
    )
    findings = list(duplicate_defs(source_text, "sample.py"))
    assert findings == [
        (4, 1, "run", "module"),
        (10, 8, "step", "class Worker"),
        (17, 15, "dup", "class Nested"),
    ]


def test_allows_distinct_scopes_conditional_defs_and_valid_decorators():
    source_text = (
        "from typing import overload\n"
        "\n"
        "@overload\n"
        "def parse(x: int) -> int: ...\n"
        "@overload\n"
        "def parse(x: str) -> str: ...\n"
        "def parse(x):\n"
        "    return x\n"
        "\n"
        "if True:\n"
        "    def choose():\n"
        "        return 1\n"
        "else:\n"
        "    def choose():\n"
        "        return 2\n"
        "\n"
        "class Box:\n"
        "    @property\n"
        "    def value(self):\n"
        "        return 0\n"
        "    @value.setter\n"
        "    def value(self, v):\n"
        "        pass\n"
        "    @value.deleter\n"
        "    def value(self):\n"
        "        pass\n"
        "\n"
        "class OtherBox:\n"
        "    def value(self):\n"
        "        return 1\n"
    )
    assert list(duplicate_defs(source_text, "sample.py")) == []


def test_repository_has_no_duplicate_function_definitions():
    assert main([]) == 0
