"""Runs the examples in every docstring of the installed package as doctests.

pytest's ``--doctest-modules`` collects only ``.py`` files, so the docstrings of the
compiled extension (``arcweight._arcweight``) are run here explicitly.
"""

from __future__ import annotations

import doctest
import importlib

import pytest

MODULES = ["arcweight", "arcweight._arcweight", "arcweight.errors", "arcweight._types"]


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples(name: str) -> None:
    module = importlib.import_module(name)
    finder = doctest.DocTestFinder(exclude_empty=True)
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    tests = finder.find(module, name)
    if name == "arcweight._arcweight":
        # the finder skips objects whose __module__ is not the module itself; the
        # extension's classes report module "arcweight"
        for attr in vars(module).values():
            if hasattr(attr, "__doc__") and getattr(attr, "__doc__", None):
                tests += finder.find(attr, f"{name}.{getattr(attr, '__name__', 'obj')}")
    examples = sum(len(t.examples) for t in tests)
    for test in tests:
        runner.run(test)
    result = runner.summarize(verbose=False)
    assert result.failed == 0, f"{result.failed} of {result.attempted} examples failed"
    if name in ("arcweight", "arcweight._arcweight", "arcweight._types"):
        assert examples > 0, f"no examples found in {name}"
