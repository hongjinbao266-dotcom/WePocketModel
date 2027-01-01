"""Compare duplicate-retrieval scoring components on the labeled fixture."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import PreviewBackend, _manifest
from pipeline import DEFAULT_RETRIEVAL_WEIGHTS, ReceiptAuditor, ReceiptFact, load_policy
from agent import ReceiptAuditAgent


MODES = {
    "hybrid": DEFAULT_RETRIEVAL_WEIGHTS,
    "semantic_only": {"semantic": 1.0},
    "lexical_only": {"lexical": 1.0},
    "metadata_only": {"merchant": 0.50, "amount": 0.25, "date": 0.25},
}


def main() -> int:
    manifest = _manifest()
    policy = load_policy(ROOT / "policy.json")
    paths = [ROOT / "sample_receipts" / name for name in manifest]
    history = [(path, ReceiptFact.from_mapping(manifest[path.name], receipt_id=path.stem)) for path in paths]
    report = {}
    for name, weights in MODES.items():
        auditor = ReceiptAuditor(PreviewBackend(), policy, history=history, retrieval_weights=weights)
        agent = ReceiptAuditAgent(auditor)
        results = [agent.run(path, fixture=manifest[path.name])[0] for path in paths]
        duplicate_rows = [row for row in manifest.values() if row.get("duplicate_of")]
        duplicate_ids = {row["duplicate_of"] for row in duplicate_rows}
        duplicate_ids.update(Path(row["file"]).stem for row in duplicate_rows)
        negative_rows = [row for row in manifest.values() if Path(row["file"]).stem not in duplicate_ids]
        found = sum(
            any(item.receipt_id == row["duplicate_of"] for item in result.similar[:3])
            for result, row in zip(results, manifest.values())
            if row.get("duplicate_of")
        )
        false_alerts = sum(bool(result.similar) for result, row in zip(results, manifest.values()) if Path(row["file"]).stem not in duplicate_ids)
        report[name] = {
            "duplicate_recall_at_3": round(found / len(duplicate_rows), 4) if duplicate_rows else 0.0,
            "non_duplicate_alert_rate": round(false_alerts / len(negative_rows), 4) if negative_rows else 0.0,
            "threshold": policy.get("duplicate_review_threshold", 0.78),
        }
    print(json.dumps({"samples": len(paths), "modes": report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
