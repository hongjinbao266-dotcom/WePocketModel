"""Run the full receipt workflow against a resident WePocketModel checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import ReceiptAuditAgent
from app import _manifest
from engine import create_backend
from pipeline import ReceiptAuditor, ReceiptFact, load_policy


FIELDS = ("merchant", "receipt_date", "amount", "currency", "category")


def _same_field(name: str, actual: Any, expected: Any) -> bool:
    if name == "amount":
        try:
            return abs(float(actual) - float(expected)) < 0.01
        except (TypeError, ValueError):
            return False
    return str(actual).strip().casefold() == str(expected).strip().casefold()


def _gpu_peak_gib() -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return round(torch.cuda.max_memory_allocated() / (1024**3), 4)
    except Exception:
        return None


def run(model: str, device: str, output: Path, images: list[Path] | None = None) -> dict[str, Any]:
    manifest = _manifest()
    selected = images or [ROOT / "sample_receipts" / name for name in manifest]
    missing = [str(path) for path in selected if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing images: " + ", ".join(missing))

    policy = load_policy(ROOT / "policy.json")
    history = [
        (ROOT / "sample_receipts" / name, ReceiptFact.from_mapping(row, receipt_id=Path(name).stem))
        for name, row in manifest.items()
    ]
    backend = create_backend(model=model, device=device, mock=False, embedding_dim=1024)
    auditor = ReceiptAuditor(backend, policy, history=history)
    agent = ReceiptAuditAgent(auditor)
    results = []
    started = time.perf_counter()
    try:
        for image in selected:
            result, _ = agent.run(image)
            results.append(result)
    finally:
        close = getattr(backend, "close", None)
        if close:
            close()

    field_hits = {name: 0 for name in FIELDS}
    field_total = 0
    valid_json = 0
    complete_required_fields = 0
    status_hits = 0
    duplicate_total = 0
    duplicate_found = 0
    rows: list[dict[str, Any]] = []
    for result in results:
        name = Path(result.image).name
        expected = manifest.get(name, {})
        field_total += len(FIELDS)
        for field in FIELDS:
            field_hits[field] += int(_same_field(field, getattr(result.facts, field), expected.get(field, "")))
        valid_json += int(isinstance(result.facts, ReceiptFact))
        complete_required_fields += int(all(str(getattr(result.facts, field, "")).strip() for field in FIELDS))
        status_hits += int(result.status == expected.get("expected_status"))
        duplicate_of = expected.get("duplicate_of")
        if duplicate_of:
            duplicate_total += 1
            duplicate_found += int(any(item.receipt_id == duplicate_of for item in result.similar[:3]))
        rows.append(result.to_dict())

    info = getattr(backend, "info", None)
    confusion: dict[str, dict[str, int]] = {}
    for result in results:
        expected_status = str(manifest.get(Path(result.image).name, {}).get("expected_status", "unknown"))
        actual_status = str(result.status)
        confusion.setdefault(expected_status, {}).setdefault(actual_status, 0)
        confusion[expected_status][actual_status] += 1
    report = {
        "model": getattr(info, "model_spec", model),
        "device": getattr(info, "device", device),
        "embedding_dim": getattr(info, "embedding_dim", None),
        "samples": len(results),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "valid_normalized_json_rate": round(valid_json / len(results), 4) if results else 0.0,
        "complete_required_fields_rate": round(complete_required_fields / len(results), 4) if results else 0.0,
        "field_exact_match": {name: round(field_hits[name] / len(results), 4) if results else 0.0 for name in FIELDS},
        "field_micro_accuracy": round(sum(field_hits.values()) / field_total, 4) if field_total else 0.0,
        "status_accuracy": round(status_hits / len(results), 4) if results else 0.0,
        "status_confusion": confusion,
        "duplicate_recall_at_3": round(duplicate_found / duplicate_total, 4) if duplicate_total else 0.0,
        "mean_total_seconds": round(sum(item.timings.get("total_s", 0.0) for item in results) / len(results), 3) if results else 0.0,
        "peak_gpu_allocated_gib": _gpu_peak_gib(),
        "results": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate receipt-auditor with a real resident WePocketModel")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("/tmp/receipt-real-evaluation.json"))
    parser.add_argument("--image", type=Path, action="append", default=[])
    args = parser.parse_args()
    report = run(args.model, args.device, args.output, args.image or None)
    summary = {key: value for key, value in report.items() if key != "results"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"JSON report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
