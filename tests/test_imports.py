"""Smoke tests for the public package layout."""

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "ml_alchemy",
        "ml_alchemy.tokenizers",
        "ml_alchemy.nn",
        "ml_alchemy.blocks",
        "ml_alchemy.models",
        "ml_alchemy.objectives",
        "ml_alchemy.optimizers",
        "ml_alchemy.schedulers",
        "ml_alchemy.data",
        "ml_alchemy.training",
        "ml_alchemy.inference",
        "ml_alchemy.evaluation",
    ],
)
def test_package_import(module_name):
    assert import_module(module_name).__name__ == module_name
