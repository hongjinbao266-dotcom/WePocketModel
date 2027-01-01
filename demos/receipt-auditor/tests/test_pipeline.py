from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import ReceiptAuditor, ReceiptFact, load_policy, validate_policy, weighted_retrieval_score


class FakeBackend:
    def embed(self, content):
        text = " ".join(str(item.get("text", "")) for item in content)
        vector = [1.0, 0.0] if "深圳湾" in text else [0.0, 1.0]
        return {"vector": vector, "seconds": 0.0, "input": {}}

    def generate(self, content, max_new_tokens=256):
        return {"text": '{"merchant":"测试店","receipt_date":"2026-12-20","amount":88,"currency":"CNY","category":"meals","evidence":"合计 88.00 元"}'}

    def decide(self, request, images=()):
        return {"answers": {"q": {"probabilities": {"pass": 0.8, "review": 0.15, "reject": 0.05}}}}


class ReceiptPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.policy = {
            "currency": "CNY",
            "required_fields": ["merchant", "receipt_date", "amount", "currency", "category"],
            "max_amount_by_category": {"meals": 300, "office": 500},
            "duplicate_review_threshold": 0.78,
        }

    def test_policy_validator_reports_missing_date_and_amount_limit(self):
        fact = ReceiptFact("测试店", "", 650.0, "CNY", "office", "total")
        findings = validate_policy(fact, self.policy)
        self.assertEqual({item.code for item in findings}, {"missing_field", "amount_limit"})
        self.assertTrue(any("receipt_date" in item.message for item in findings))

    def test_duplicate_retrieval_requires_review(self):
        image = self.root / "current.png"
        previous = self.root / "previous.png"
        image.touch()
        previous.touch()
        previous_fact = ReceiptFact("深圳湾咖啡店", "2026-12-18", 86.0, "CNY", "meals", "total", "previous")
        current = ReceiptFact("深圳湾咖啡店", "2026-12-18", 86.0, "CNY", "meals", "total", "current")
        auditor = ReceiptAuditor(FakeBackend(), self.policy, [(previous, previous_fact)])
        result = auditor.audit(image, fixture={"merchant": current.merchant, "receipt_date": current.receipt_date, "amount": current.amount, "currency": current.currency, "category": current.category, "evidence": current.evidence})
        self.assertEqual(result.status, "review")
        self.assertEqual(result.similar[0].receipt_id, "previous")
        self.assertGreaterEqual(result.similar[0].score, 0.78)

    def test_history_cache_keeps_candidates_for_every_batch_item(self):
        first_image = self.root / "first.png"
        second_image = self.root / "second.png"
        first_image.touch()
        second_image.touch()
        first = ReceiptFact("深圳湾咖啡店", "2026-12-18", 86.0, "CNY", "meals", "total", "first")
        second = ReceiptFact("深圳湾咖啡店", "2026-12-18", 86.0, "CNY", "meals", "total", "second")
        auditor = ReceiptAuditor(FakeBackend(), self.policy, [(first_image, first), (second_image, second)])

        first_result = auditor.audit(first_image, fixture={"merchant": first.merchant, "receipt_date": first.receipt_date, "amount": first.amount, "currency": first.currency, "category": first.category, "evidence": first.evidence})
        second_result = auditor.audit(second_image, fixture={"merchant": second.merchant, "receipt_date": second.receipt_date, "amount": second.amount, "currency": second.currency, "category": second.category, "evidence": second.evidence})

        self.assertEqual([item.receipt_id for item in first_result.similar], ["second"])
        self.assertEqual([item.receipt_id for item in second_result.similar], ["first"])

    def test_hard_policy_error_overrides_model_pass(self):
        image = self.root / "current.png"
        image.touch()
        auditor = ReceiptAuditor(FakeBackend(), self.policy)
        result = auditor.audit(image, fixture={"merchant": "测试店", "receipt_date": "2026-12-20", "amount": 650, "currency": "CNY", "category": "office", "evidence": "total"})
        self.assertEqual(result.status, "reject")
        self.assertTrue(any(item.code == "amount_limit" for item in result.findings))

    def test_policy_file_is_loadable(self):
        policy_file = self.root / "policy.json"
        policy_file.write_text('{"max_amount_by_category":{"meals":300}}', encoding="utf-8")
        self.assertEqual(load_policy(policy_file)["max_amount_by_category"]["meals"], 300)

    def test_weighted_retrieval_score_is_interpretable(self):
        components = {"semantic": 0.4, "lexical": 0.8, "merchant": 1.0, "amount": 0.0, "date": 1.0}
        weights = {"semantic": 0.5, "lexical": 0.25, "merchant": 0.15, "amount": 0.05, "date": 0.05}
        self.assertAlmostEqual(weighted_retrieval_score(components, weights), 0.6)

    def test_placeholder_date_is_normalized_to_missing(self):
        fact = ReceiptFact.from_mapping({"merchant": "测试店", "receipt_date": "—", "amount": 88, "currency": "CNY", "category": "meals"})
        self.assertEqual(fact.receipt_date, "")


if __name__ == "__main__":
    unittest.main()
