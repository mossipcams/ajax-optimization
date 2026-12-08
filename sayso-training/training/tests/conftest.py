
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
from hypothesis import settings

TRAINING_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_ROOT.parent

for path in (str(TRAINING_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)


def _stub_homeassistant() -> None:
    if "homeassistant" in sys.modules:
        return
    ha = types.ModuleType("homeassistant")
    sys.modules["homeassistant"] = ha
    ha_const = types.ModuleType("homeassistant.const")
    for name in (
        "CONF_LLM_HASS_API",
        "CONF_MODEL",
        "CONF_PROMPT",
        "CONF_API_KEY",
        "CONF_URL",
    ):
        setattr(ha_const, name, name.lower())
    sys.modules["homeassistant.const"] = ha_const
    ha.const = ha_const


def _preload_custom_components_sayso() -> None:
    if "custom_components.sayso.completion" in sys.modules:
        return
    _stub_homeassistant()
    components_root = REPO_ROOT / "vendor" / "SaySo" / "custom_components"
    sayso_root = components_root / "sayso"
    if not sayso_root.is_dir():
        return
    custom = types.ModuleType("custom_components")
    custom.__path__ = [str(components_root)]
    sys.modules["custom_components"] = custom
    pkg = types.ModuleType("custom_components.sayso")
    pkg.__path__ = [str(sayso_root)]
    sys.modules["custom_components.sayso"] = pkg
    for name in ("const", "exceptions", "lfm_parse", "area_context", "completion", "grounding", "name_resolver"):
        path = sayso_root / f"{name}.py"
        if not path.is_file():
            continue
        module_name = f"custom_components.sayso.{name}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        setattr(pkg, name, module)
        spec.loader.exec_module(module)


_preload_custom_components_sayso()

settings.register_profile("sayso", derandomize=True, deadline=None, database=None)
settings.load_profile("sayso")


@pytest.fixture(autouse=True)
def _reset_prompt_format():
    from generators.context import set_prompt_format

    set_prompt_format("sayso")
    yield
    set_prompt_format("sayso")
