
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
from hypothesis import settings

TRAINING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_ROOT.parent

for path in (str(TRAINING_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from training_paths import SAYSO, register_sayso_integration


def _preload_custom_components_sayso() -> None:
    register_sayso_integration()
    sayso_root = SAYSO / "custom_components" / "sayso"
    for name in ("const", "exceptions", "lfm_parse", "area_context", "completion", "grounding", "name_resolver"):
        if (sayso_root / f"{name}.py").is_file():
            importlib.import_module(f"custom_components.sayso.{name}")


_preload_custom_components_sayso()

settings.register_profile("sayso", derandomize=True, deadline=None, database=None)
settings.load_profile("sayso")


@pytest.fixture(autouse=True)
def _reset_prompt_format():
    from generators.context import set_prompt_format

    set_prompt_format("sayso")
    yield
    set_prompt_format("sayso")
