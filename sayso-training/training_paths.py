import importlib.util
import os
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SAYSO = ROOT / "vendor" / "SaySo"
PATHS = (ROOT, ROOT / "training", SAYSO, SAYSO / "satellite")


def pythonpath() -> str:
    return os.pathsep.join(dict.fromkeys([
        *(str(path) for path in PATHS),
        *(path for path in os.environ.get("PYTHONPATH", "").split(os.pathsep) if path),
    ]))


def register_sayso_integration() -> None:
    if "homeassistant" not in sys.modules and importlib.util.find_spec("homeassistant") is None:
        ha = types.ModuleType("homeassistant")
        ha_const = types.ModuleType("homeassistant.const")
        for name in ("CONF_LLM_HASS_API", "CONF_MODEL", "CONF_PROMPT", "CONF_API_KEY", "CONF_URL"):
            setattr(ha_const, name, name.lower())
        ha.const = ha_const
        sys.modules["homeassistant"] = ha
        sys.modules["homeassistant.const"] = ha_const
    if "custom_components.sayso" not in sys.modules:
        components = types.ModuleType("custom_components")
        components.__path__ = [str(SAYSO / "custom_components")]
        package = types.ModuleType("custom_components.sayso")
        package.__path__ = [str(SAYSO / "custom_components" / "sayso")]
        components.sayso = package
        sys.modules["custom_components"] = components
        sys.modules["custom_components.sayso"] = package


def configure() -> None:
    if not (SAYSO / "sayso_contract.py").is_file():
        raise RuntimeError(
            "Initialize SaySo from the repository root: "
            "git submodule update --init sayso-training/vendor/SaySo"
        )
    paths = pythonpath().split(os.pathsep)
    sys.path[:] = paths + [path for path in sys.path if path not in paths]
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    register_sayso_integration()


if __name__ == "__main__":
    configure()
    print(pythonpath())
