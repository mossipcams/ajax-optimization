#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

MANIFEST_NAME = "koda_auto_positive.json"
KODA_PROVIDER = "koda_stream"
POSITIVE_LABEL = "positive"
AUTOMATIC_SOURCE = "automatic"
MANIFEST_VERSION = 1
_KODA_MODEL_STEM = re.compile(r"(^|[^a-z0-9])koda([^a-z0-9]|$)", re.IGNORECASE)


def _load_json(path: Path) -> dict | None:
    try:
        text = path.read_bytes().decode("utf-8")
        payload = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _str_field(record: dict, key: str) -> str | None:
    value = record.get(key)
    return value if isinstance(value, str) else None


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""


def _manual_label(record: dict) -> bool:
    label = record.get("label")
    return isinstance(label, str) and label.strip() != ""


def _conflicting_phrase(record: dict) -> bool:
    if "phrase" not in record:
        return False
    phrase = record.get("phrase")
    if phrase is None:
        return False
    if not isinstance(phrase, str):
        return True
    stripped = phrase.strip()
    if stripped == "":
        return False
    return stripped != "Koda"


def _koda_model_basename(path_text: str) -> bool:
    name = Path(path_text).name
    if not name.lower().endswith(".onnx"):
        return False
    stem = Path(name).stem
    if "sayso" in stem.lower() and "koda" not in stem.lower():
        return False
    return _KODA_MODEL_STEM.search(stem) is not None


def _model_path_ok(record: dict) -> bool:
    model_path = _str_field(record, "model_path")
    if model_path is None or model_path.strip() == "":
        return False
    return _koda_model_basename(model_path)


def _record_base_ok(record: dict, capture_id: str) -> bool:
    if record.get("capture_id") != capture_id:
        return False
    if record.get("provider") != KODA_PROVIDER:
        return False
    if record.get("fired") is not True:
        return False
    if not _model_path_ok(record):
        return False
    if _manual_label(record):
        return False
    if _conflicting_phrase(record):
        return False
    return True


def _wake_ok(payload: dict, capture_id: str) -> bool:
    if payload.get("capture_id") != capture_id:
        return False
    if payload.get("kind") != "wake":
        return False
    if payload.get("accepted") is not True:
        return False
    if payload.get("suppressed") is not False:
        return False
    return True


def _stt_ok(payload: dict, capture_id: str) -> bool:
    if payload.get("capture_id") != capture_id:
        return False
    if payload.get("kind") != "stt":
        return False
    if not _nonempty_str(_str_field(payload, "stt_run_id") or ""):
        return False
    if not _nonempty_str(_str_field(payload, "transcript") or ""):
        return False
    failed = _str_field(payload, "failed_reason")
    if failed is not None and failed.strip() != "":
        return False
    if payload.get("failed_reason") is not None and failed is None:
        return False
    if payload.get("underflow") is True:
        return False
    return True


def qualifies_for_auto_positive(spool: Path, capture_id: str) -> bool:
    record_path = spool / "records" / capture_id / "record.json"
    record = _load_json(record_path)
    if record is None:
        return False
    if not _record_base_ok(record, capture_id):
        return False
    wake = _load_json(spool / "outcomes" / f"{capture_id}.wake.json")
    stt = _load_json(spool / "outcomes" / f"{capture_id}.stt.json")
    if wake is None or stt is None:
        return False
    return _wake_ok(wake, capture_id) and _stt_ok(stt, capture_id)


def _list_capture_ids(spool: Path) -> list[str]:
    records = spool / "records"
    if not records.is_dir():
        return []
    return sorted(p.name for p in records.iterdir() if p.is_dir())


def build_manifest_payload(spool: Path) -> dict:
    capture_ids = [cid for cid in _list_capture_ids(spool) if qualifies_for_auto_positive(spool, cid)]
    return {
        "version": MANIFEST_VERSION,
        "label": POSITIVE_LABEL,
        "source": AUTOMATIC_SOURCE,
        "capture_ids": capture_ids,
    }


def refresh_koda_auto_positive_manifest(spool: Path) -> int:
    payload = build_manifest_payload(spool)
    manifest_path = spool / MANIFEST_NAME
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".koda_auto_positive.", dir=spool, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, manifest_path)
    except OSError:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return len(payload["capture_ids"])


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Recompute automatic positive Koda wake labels from linked outcomes (no record.json writes).",
    )
    ap.add_argument("spool", type=Path, help="wake-mining spool (records/, outcomes/)")
    args = ap.parse_args()
    spool = args.spool
    if not spool.is_dir():
        print(f"No such spool directory: {spool}", file=sys.stderr)
        return 1
    count = refresh_koda_auto_positive_manifest(spool)
    print(f"koda_auto_positive {count} -> {spool / MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())