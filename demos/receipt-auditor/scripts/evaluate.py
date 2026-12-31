"""Offline evaluation for the receipt auditor's routing and retrieval stages."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import _manifest, audit_preview


def main() -> int:
    report_path = ROOT / "docs" / "evaluation-report.json"
    results = audit_preview(ROOT / "docs" / "evaluation-preview.html")
    manifest = _manifest()
    expected = {name: row for name, row in manifest.items()}
    status_correct = 0
    duplicate_total = 0
    duplicate_found = 0
    for result in results:
        row = expected[Path(result.image).name]
        status_correct += int(result.status == row.get("expected_status"))
        if row.get("duplicate_of"):
            duplicate_total += 1
            duplicate_found += int(bool(result.similar))
    output = {
        "samples": len(results),
        "status_accuracy": round(status_correct / len(results), 4) if results else 0.0,
        "duplicate_recall_at_3": round(duplicate_found / duplicate_total, 4) if duplicate_total else 0.0,
        "agent_steps": {Path(result.image).name: len(result.agent_trace.get("steps", [])) for result in results},
        "status_counts": {status: sum(item.status == status for item in results) for status in ("pass", "review", "reject")},
    }
    report_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
