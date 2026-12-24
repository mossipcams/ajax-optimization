import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "publish_model.sh"
CONST = ROOT / "vendor" / "SaySo" / "custom_components" / "sayso" / "const.py"


def test_dry_run_rewrites_wrapped_sha(tmp_path):
    gguf = tmp_path / "SaySo-LFM-test.gguf"
    gguf.write_bytes(b"GGUF" + b"x" * 64)
    sha = subprocess.run(
        ["python3", "-c", "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())", str(gguf)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    promoted = tmp_path / "promoted.json"
    promoted.write_text(json.dumps({"gguf_sha256": sha}))
    before = CONST.read_text()
    result = subprocess.run(
        ["bash", str(SCRIPT), str(gguf), "model-v9", "--dry-run"],
        capture_output=True, text=True, env={**os.environ, "PROMOTED_MODEL": str(promoted)},
    )
    assert result.returncode == 0, result.stderr
    assert "dry run" in result.stdout
    assert "DEFAULT_MODEL_SHA256: str | None = (" in result.stdout
    assert f'    "{sha}"' in result.stdout.split("would write:")[1]
    assert "model-v9/" in result.stdout
    assert CONST.read_text() == before
