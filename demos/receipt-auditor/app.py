#!/usr/bin/env python3
"""Run the local WePocketModel receipt auditor demo.

Examples:
  python demos/receipt-auditor/app.py preview
  python demos/receipt-auditor/app.py audit --image sample_receipts/receipt_01_meal.png --mock
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from engine import create_backend
from agent import ReceiptAuditAgent
from pipeline import AuditResult, ReceiptAuditor, ReceiptFact, load_policy


def _manifest() -> dict[str, dict[str, Any]]:
    rows = json.loads((DEMO_DIR / "sample_receipts" / "manifest.json").read_text(encoding="utf-8"))
    return {row["file"]: row for row in rows}


class PreviewBackend:
    """Deterministic no-weight backend used for smoke tests and screenshots."""

    embedding_dim = 128

    @staticmethod
    def _vector(text: str) -> list[float]:
        values = [0.0] * PreviewBackend.embedding_dim
        for token in text.casefold().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:2], "big") % len(values)
            values[index] += 1.0 if digest[2] & 1 else -1.0
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]

    def embed(self, content: list[dict[str, Any]]) -> dict[str, Any]:
        text = " ".join(str(item.get("text", "")) for item in content if item.get("type") == "text")
        return {"vector": self._vector(text), "seconds": 0.001, "input": {"input_tokens": 32}}

    def generate(self, content: list[dict[str, Any]], max_new_tokens: int = 256) -> dict[str, Any]:
        return {"text": "{}", "seconds": 0.001, "input": {"input_tokens": 32}}

    def decide(self, request: dict[str, Any], images: list[Path] = ()) -> dict[str, Any]:
        state = json.loads(str(request.get("state", "{}")))
        findings = state.get("findings", [])
        similar = state.get("similar_receipts", [])
        if any(item.get("severity") == "error" for item in findings):
            choice = "reject"
        elif similar or findings:
            choice = "review"
        else:
            choice = "pass"
        choices = {"pass": 0.06, "review": 0.12, "reject": 0.82} if choice == "reject" else {"pass": 0.08, "review": 0.84, "reject": 0.08} if choice == "review" else {"pass": 0.88, "review": 0.08, "reject": 0.04}
        return {"answers": {"q": {"probabilities": choices}}, "candidate_count": 3, "seconds": 0.001, "input": {"input_tokens": 64}}


def _data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_html(results: list[AuditResult], output: Path) -> None:
    cards: list[str] = []
    for result in results:
        facts = result.facts
        findings = "".join(f"<li class='{html.escape(item.severity)}'><b>{html.escape(item.code)}</b> {html.escape(item.message)}</li>" for item in result.findings) or "<li class='ok'>No policy findings</li>"
        similar = "".join(f"<li>{html.escape(item.receipt_id)} · {html.escape(item.merchant)} · score {item.score:.2f} · {html.escape(item.reason)}</li>" for item in result.similar) or "<li>No similar receipt above threshold</li>"
        steps = " → ".join(html.escape(step["name"]) for step in result.agent_trace.get("steps", [])) or "fixed pipeline"
        cards.append(f"""
        <article class='card'>
          <div class='receipt'><img src='{_data_uri(Path(result.image))}' alt='receipt'></div>
          <div class='content'><span class='status {html.escape(result.status)}'>{html.escape(result.status.upper())}</span>
          <h2>{html.escape(facts.merchant or 'Unknown merchant')}</h2>
          <dl><dt>Date</dt><dd>{html.escape(facts.receipt_date or 'missing')}</dd><dt>Total</dt><dd>{facts.currency} {facts.amount:.2f}</dd><dt>Category</dt><dd>{html.escape(facts.category)}</dd></dl>
          <h3>Policy findings</h3><ul>{findings}</ul><h3>Similar receipts</h3><ul>{similar}</ul>
          <h3>Agent route</h3><p class='reason'>{steps}</p>
          <p class='reason'>{html.escape(result.decision_reason)}</p>
          </div>
        </article>""")
    page = f"""<!doctype html><meta charset='utf-8'><title>WePM Receipt Auditor</title>
    <style>body{{font:16px system-ui;background:#f0f4f8;color:#102a43;margin:0;padding:28px}}h1{{margin-top:0}}.sub{{color:#627d98}}.grid{{display:grid;gap:20px;max-width:1200px}}.card{{display:grid;grid-template-columns:210px 1fr;gap:22px;background:white;border-radius:16px;padding:18px;box-shadow:0 5px 18px #102a4320}}.receipt img{{width:200px;border-radius:8px;border:1px solid #d9e2ec}}.status{{display:inline-block;padding:4px 10px;border-radius:99px;font-weight:700;font-size:12px}}.pass{{background:#d3f9d8;color:#276749}}.review{{background:#fff3bf;color:#8d6b00}}.reject{{background:#ffe3e3;color:#9b2c2c}}dl{{display:grid;grid-template-columns:100px 1fr;gap:4px;margin:8px 0}}dt{{color:#627d98}}dd{{margin:0;font-weight:600}}h3{{font-size:14px;margin-bottom:4px}}ul{{margin-top:4px}}.error{{color:#9b2c2c}}.warning{{color:#8d6b00}}.ok{{color:#276749}}.reason{{padding:10px;background:#f0f4f8;border-radius:8px}}</style>
    <h1>WePM Receipt Auditor</h1><p class='sub'>Local multimodal extraction · hybrid retrieval · typed decision · evidence-first report</p><section class='grid'>{''.join(cards)}</section>"""
    output.write_text(page, encoding="utf-8")


def audit_preview(output: Path) -> list[AuditResult]:
    manifest = _manifest()
    policy = load_policy(DEMO_DIR / "policy.json")
    paths = [DEMO_DIR / "sample_receipts" / name for name in manifest]
    backend = PreviewBackend()
    history: list[tuple[Path, ReceiptFact]] = [(path, ReceiptFact.from_mapping(manifest[path.name], receipt_id=path.stem)) for path in paths]
    auditor = ReceiptAuditor(backend, policy, history=history)
    agent = ReceiptAuditAgent(auditor)
    results = [agent.run(path, fixture=manifest[path.name])[0] for path in paths]
    render_html(results, output)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline receipt auditing with WePocketModel")
    parser.add_argument("command", choices=["preview", "audit"])
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--model", default="tencent/WePocketModel1.0-2B")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--policy", type=Path, default=DEMO_DIR / "policy.json")
    parser.add_argument("--output", type=Path, default=DEMO_DIR / "docs" / "receipt-report.html")
    args = parser.parse_args()

    if args.command == "preview":
        results = audit_preview(args.output)
    else:
        if not args.image:
            parser.error("audit requires at least one --image")
        policy = load_policy(args.policy)
        backend = create_backend(model=args.model, device=args.device, mock=args.mock, embedding_dim=1024)
        facts = _manifest()
        history = [(path, ReceiptFact.from_mapping(facts[path.name], receipt_id=path.stem)) for path in args.image if path.name in facts]
        auditor = ReceiptAuditor(backend, policy, history=history)
        agent = ReceiptAuditAgent(auditor)
        results = [agent.run(path, fixture=facts.get(path.name) if args.mock else None)[0] for path in args.image]
        render_html(results, args.output)
        getattr(backend, "close", lambda: None)()

    output_json = args.output.with_suffix(".json")
    output_json.write_text(json.dumps([item.to_dict() for item in results], ensure_ascii=False, indent=2), encoding="utf-8")
    output_csv = args.output.with_suffix(".csv")
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "merchant", "receipt_date", "amount", "currency", "category", "status", "finding_count", "similar_count", "decision_reason"])
        writer.writeheader()
        for item in results:
            writer.writerow({"image": item.image, "merchant": item.facts.merchant, "receipt_date": item.facts.receipt_date, "amount": item.facts.amount, "currency": item.facts.currency, "category": item.facts.category, "status": item.status, "finding_count": len(item.findings), "similar_count": len(item.similar), "decision_reason": item.decision_reason})
    for result in results:
        print(f"{Path(result.image).name}: {result.status} · {result.decision_reason}")
    print(f"HTML report: {args.output}")
    print(f"JSON report: {output_json}")
    print(f"CSV report: {output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
