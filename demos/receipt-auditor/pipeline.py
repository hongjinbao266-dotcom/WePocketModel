"""Auditable offline receipt review pipeline.

The demo deliberately keeps policy enforcement deterministic. WePM handles
multimodal extraction, retrieval and a typed recommendation. The rule engine
keeps the final reasons inspectable and makes the workflow useful when the
model is uncertain.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from engine import image_content


DEFAULT_RETRIEVAL_WEIGHTS = {
    "semantic": 0.55,
    "lexical": 0.20,
    "merchant": 0.15,
    "amount": 0.05,
    "date": 0.05,
}


class Backend(Protocol):
    def generate(self, content: list[dict[str, Any]], max_new_tokens: int = 256) -> dict[str, Any]: ...
    def embed(self, content: list[dict[str, Any]]) -> dict[str, Any]: ...
    def decide(self, request: dict[str, Any], images: list[Path] = ()) -> dict[str, Any]: ...


def _normalise_optional_text(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text.casefold() in {"-", "—", "none", "null", "n/a", "na"} else text


@dataclass(frozen=True)
class ReceiptFact:
    merchant: str
    receipt_date: str
    amount: float
    currency: str
    category: str
    evidence: str
    receipt_id: str = ""

    @classmethod
    def from_mapping(cls, data: dict[str, Any], *, receipt_id: str = "") -> "ReceiptFact":
        return cls(
            merchant=_normalise_optional_text(data.get("merchant", "")),
            receipt_date=_normalise_optional_text(data.get("receipt_date", "")),
            amount=float(data.get("amount", 0) or 0),
            currency=_normalise_optional_text(data.get("currency", "CNY")).upper(),
            category=_normalise_optional_text(data.get("category", "unknown")).lower(),
            evidence=_normalise_optional_text(data.get("evidence", "")),
            receipt_id=str(data.get("receipt_id", receipt_id)),
        )


@dataclass(frozen=True)
class SimilarReceipt:
    receipt_id: str
    merchant: str
    amount: float
    receipt_date: str
    score: float
    reason: str


@dataclass(frozen=True)
class Finding:
    code: str
    severity: str
    message: str
    evidence: str


@dataclass
class AuditResult:
    image: str
    facts: ReceiptFact
    findings: list[Finding] = field(default_factory=list)
    similar: list[SimilarReceipt] = field(default_factory=list)
    status: str = "review"
    status_probabilities: dict[str, float] = field(default_factory=dict)
    decision_reason: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    agent_trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["facts"] = asdict(self.facts)
        return value


class PolicyError(ValueError):
    pass


def load_policy(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("max_amount_by_category"), dict):
        raise PolicyError("policy must contain max_amount_by_category")
    return data


def _parse_json(text: str) -> dict[str, Any]:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else text.strip()
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("model did not return a JSON object")
    value = json.loads(candidate[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("model JSON must be an object")
    return value


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    return dot / (norm_left * norm_right) if norm_left and norm_right else 0.0


def _fact_text(fact: ReceiptFact) -> str:
    return f"{fact.merchant} {fact.category} {fact.currency} {fact.amount:.2f} {fact.receipt_date} {fact.evidence}"


def _date_value(value: str) -> date | None:
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def validate_policy(fact: ReceiptFact, policy: dict[str, Any]) -> list[Finding]:
    findings: list[Finding] = []
    required = policy.get("required_fields", ["merchant", "receipt_date", "amount", "currency", "category"])
    for name in required:
        value = getattr(fact, name, None)
        if value in (None, "", 0):
            findings.append(Finding("missing_field", "error", f"Missing required field: {name}", fact.evidence))

    if fact.currency and fact.currency != str(policy.get("currency", "CNY")).upper():
        findings.append(Finding("currency", "warning", f"Currency {fact.currency} needs manual conversion", fact.evidence))

    limit = policy.get("max_amount_by_category", {}).get(fact.category)
    if limit is None:
        findings.append(Finding("unknown_category", "warning", f"No policy limit for category '{fact.category}'", fact.evidence))
    elif fact.amount > float(limit):
        findings.append(Finding("amount_limit", "error", f"Amount {fact.amount:.2f} exceeds {fact.category} limit {float(limit):.2f}", fact.evidence))

    receipt_date = _date_value(fact.receipt_date)
    if receipt_date is None and fact.receipt_date:
        findings.append(Finding("invalid_date", "error", f"Invalid receipt date: {fact.receipt_date}", fact.evidence))

    return findings


def _lexical_score(current: ReceiptFact, other: ReceiptFact) -> float:
    left = set(_fact_text(current).casefold().split())
    right = set(_fact_text(other).casefold().split())
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _date_score(current: ReceiptFact, other: ReceiptFact) -> float:
    left, right = _date_value(current.receipt_date), _date_value(other.receipt_date)
    if left is None or right is None:
        return 0.0
    distance = abs((left - right).days)
    return 1.0 if distance == 0 else (0.5 if distance <= 2 else 0.0)


def retrieval_components(current: ReceiptFact, other: ReceiptFact, semantic: float) -> dict[str, float]:
    """Return interpretable signals used by the duplicate score."""
    return {
        "semantic": max(0.0, semantic),
        "lexical": _lexical_score(current, other),
        "merchant": float(current.merchant.casefold() == other.merchant.casefold()),
        "amount": float(abs(current.amount - other.amount) < 0.01),
        "date": _date_score(current, other),
    }


def weighted_retrieval_score(components: dict[str, float], weights: dict[str, float] | None = None) -> float:
    chosen = weights or DEFAULT_RETRIEVAL_WEIGHTS
    return sum(float(chosen.get(name, 0.0)) * float(value) for name, value in components.items())


def _similar_reason(current: ReceiptFact, other: ReceiptFact, score: float, lexical: float, date_score: float) -> str:
    parts: list[str] = []
    if current.merchant.casefold() == other.merchant.casefold():
        parts.append("same merchant")
    if current.amount == other.amount:
        parts.append("same amount")
    if current.receipt_date == other.receipt_date:
        parts.append("same date")
    parts.append(f"embedding={score:.2f}")
    parts.append(f"lexical={lexical:.2f}")
    parts.append(f"date={date_score:.2f}")
    return ", ".join(parts)


class ReceiptAuditor:
    def __init__(
        self,
        backend: Backend,
        policy: dict[str, Any],
        history: list[tuple[Path, ReceiptFact]] | None = None,
        retrieval_weights: dict[str, float] | None = None,
    ) -> None:
        self.backend = backend
        self.policy = policy
        self.history = history or []
        self.retrieval_weights = dict(retrieval_weights or DEFAULT_RETRIEVAL_WEIGHTS)
        self._history_vectors: list[tuple[ReceiptFact, list[float]]] = []

    def extract(self, image: Path, *, fixture: dict[str, Any] | None = None) -> ReceiptFact:
        if fixture is not None:
            return ReceiptFact.from_mapping(fixture, receipt_id=image.stem)
        prompt = (
            "Extract this receipt into JSON only. Use exactly these keys: "
            "merchant, receipt_date (YYYY-MM-DD), amount, currency, category, evidence. "
            "Evidence must quote a short visible fragment. Use category values meals, travel, office, other."
        )
        output = self.backend.generate(image_content(image, prompt), max_new_tokens=180)
        return ReceiptFact.from_mapping(_parse_json(str(output.get("text", ""))), receipt_id=image.stem)

    def _vector(self, image: Path, fact: ReceiptFact) -> list[float]:
        result = self.backend.embed(image_content(image, _fact_text(fact)))
        return [float(x) for x in result["vector"]]

    def _prepare_history(self) -> None:
        if self._history_vectors:
            return
        for image, fact in self.history:
            self._history_vectors.append((fact, self._vector(image, fact)))

    def _retrieve(self, image: Path, fact: ReceiptFact) -> list[SimilarReceipt]:
        if not any(other.receipt_id != fact.receipt_id for _, other in self.history):
            return []
        # Cache the complete history once. The current receipt is filtered in
        # the scoring loop so a batch audit can reuse the cache for every item.
        self._prepare_history()
        current = self._vector(image, fact)
        matches: list[SimilarReceipt] = []
        for other, vector in self._history_vectors:
            if other.receipt_id == fact.receipt_id:
                continue
            semantic = max(0.0, _cosine(current, vector))
            components = retrieval_components(fact, other, semantic)
            score = weighted_retrieval_score(components, self.retrieval_weights)
            if score >= float(self.policy.get("duplicate_review_threshold", 0.78)):
                matches.append(SimilarReceipt(other.receipt_id, other.merchant, other.amount, other.receipt_date, round(score, 4), _similar_reason(fact, other, semantic, components["lexical"], components["date"])))
        return sorted(matches, key=lambda item: item.score, reverse=True)[:3]

    def _decide(self, fact: ReceiptFact, findings: list[Finding], similar: list[SimilarReceipt]) -> tuple[str, dict[str, float], str]:
        state = {
            "receipt": asdict(fact),
            "findings": [asdict(item) for item in findings],
            "similar_receipts": [asdict(item) for item in similar],
        }
        request = {
            "state": json.dumps(state, ensure_ascii=False),
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "Choose exactly one audit outcome using the receipt facts and evidence below.",
                    "criteria": {
                        "pass": "All required fields and policy checks are acceptable",
                        "review": "A human should inspect an ambiguity, warning, or possible duplicate",
                        "reject": "A hard policy violation is present",
                    },
                }
            },
        }
        raw = self.backend.decide(request)
        answer = raw.get("answers", {}).get("q", {}).get("probabilities", {})
        probs = {str(k): round(float(v), 4) for k, v in answer.items()}
        model_choice = max(probs, key=probs.get) if probs else "review"
        if any(item.severity == "error" for item in findings):
            choice = "reject"
        elif similar:
            choice = "review"
        elif max(probs.values(), default=0.0) < 0.60:
            choice = "review"
        else:
            choice = model_choice if model_choice in {"pass", "review", "reject"} else "review"
        reason = "Hard policy finding" if choice == "reject" else ("Possible duplicate or warning requires review" if choice == "review" else "No policy exception or duplicate found")
        return choice, probs, reason

    def audit(self, image: Path, *, fixture: dict[str, Any] | None = None) -> AuditResult:
        import time

        started = time.perf_counter()
        fact = self.extract(image, fixture=fixture)
        extracted_at = time.perf_counter()
        findings = validate_policy(fact, self.policy)
        similar = self._retrieve(image, fact)
        retrieved_at = time.perf_counter()
        status, probs, reason = self._decide(fact, findings, similar)
        finished = time.perf_counter()
        return AuditResult(
            image=str(image),
            facts=fact,
            findings=findings,
            similar=similar,
            status=status,
            status_probabilities=probs,
            decision_reason=reason,
            timings={"extract_s": round(extracted_at - started, 4), "retrieve_s": round(retrieved_at - extracted_at, 4), "decide_s": round(finished - retrieved_at, 4), "total_s": round(finished - started, 4)},
        )
