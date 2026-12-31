from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import ReceiptAuditAgent
from pipeline import ReceiptAuditor, ReceiptFact


class FakeBackend:
    def embed(self, content):
        text = " ".join(str(item.get("text", "")) for item in content)
        vector = [1.0, 0.0] if "深圳湾" in text else [0.0, 1.0]
        return {"vector": vector, "seconds": 0.0, "input": {}}

    def generate(self, content, max_new_tokens=256):
        return {"text": '{"merchant":"测试店","receipt_date":"2026-12-20","amount":88,"currency":"CNY","category":"meals","evidence":"合计 88.00 元"}'}

    def decide(self, request, images=()):
        return {"answers": {"q": {"probabilities": {"pass": 0.8, "review": 0.15, "reject": 0.05}}}}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.policy = {"currency": "CNY", "required_fields": ["merchant", "receipt_date", "amount", "currency", "category"], "max_amount_by_category": {"meals": 300}, "duplicate_review_threshold": 0.78}

    def test_agent_routes_missing_field_to_human_review(self):
        image = Path(self.tmp.name) / "missing-date.png"
        image.touch()
        auditor = ReceiptAuditor(FakeBackend(), self.policy)
        agent = ReceiptAuditAgent(auditor)
        result, trace = agent.run(image, fixture={"merchant": "测试店", "receipt_date": "", "amount": 88, "currency": "CNY", "category": "meals", "evidence": "total"})
        self.assertEqual(result.status, "review")
        self.assertIn("request_human_review", [item.name for item in trace.steps])
        self.assertEqual(trace.stop_reason, "bounded workflow completed")

    def test_agent_records_duplicate_verification_route(self):
        image = Path(self.tmp.name) / "current.png"
        previous = Path(self.tmp.name) / "previous.png"
        image.touch()
        previous.touch()
        fact = ReceiptFact("深圳湾咖啡店", "2026-12-18", 86.0, "CNY", "meals", "total", "previous")
        auditor = ReceiptAuditor(FakeBackend(), self.policy, [(previous, fact)])
        agent = ReceiptAuditAgent(auditor)
        result, trace = agent.run(image, fixture={"merchant": fact.merchant, "receipt_date": fact.receipt_date, "amount": fact.amount, "currency": fact.currency, "category": fact.category, "evidence": fact.evidence})
        self.assertEqual(result.status, "review")
        self.assertIn("verify_duplicate", [item.name for item in trace.steps])
        self.assertLessEqual(len(trace.steps), trace.max_steps)


if __name__ == "__main__":
    unittest.main()
