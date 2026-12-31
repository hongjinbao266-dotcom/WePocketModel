"""Bounded stateful Agent orchestration for receipt review.

The Agent owns routing and evidence sufficiency. The model supplies extraction,
retrieval embeddings and typed decision probabilities. A finite state machine
keeps the demo reproducible and prevents an uncertain receipt from being
silently approved.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

from pipeline import AuditResult, ReceiptAuditor, ReceiptFact, SimilarReceipt, validate_policy


@dataclass(frozen=True)
class AgentStep:
    name: str
    reason: str
    next_state: str


@dataclass
class AgentTrace:
    steps: list[AgentStep] = field(default_factory=list)
    stop_reason: str = ""
    max_steps: int = 6

    def add(self, name: str, reason: str, next_state: str) -> None:
        self.steps.append(AgentStep(name, reason, next_state))

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [{"name": step.name, "reason": step.reason, "next_state": step.next_state} for step in self.steps],
            "stop_reason": self.stop_reason,
            "max_steps": self.max_steps,
        }


class ReceiptAuditAgent:
    """Finite-state receipt auditor with explicit tool routing and abstention."""

    def __init__(self, auditor: ReceiptAuditor, *, max_steps: int = 6) -> None:
        if max_steps < 3:
            raise ValueError("max_steps must allow extraction, validation and a decision")
        self.auditor = auditor
        self.max_steps = max_steps

    def run(self, image: Path, *, fixture: dict[str, Any] | None = None) -> tuple[AuditResult, AgentTrace]:
        trace = AgentTrace(max_steps=self.max_steps)
        fact: ReceiptFact | None = None
        findings = []
        similar: list[SimilarReceipt] = []
        status = "review"
        probabilities: dict[str, float] = {}
        reason = ""
        started = time.perf_counter()
        timings: dict[str, float] = {}
        state = "extract"

        for _ in range(self.max_steps):
            if state == "extract":
                step_started = time.perf_counter()
                fact = self.auditor.extract(image, fixture=fixture)
                timings["extract_s"] = round(time.perf_counter() - step_started, 4)
                trace.add("extract_receipt", "Extract normalized fields and a source quote", "validate_fields")
                state = "validate_fields"
                continue

            if state == "validate_fields":
                assert fact is not None
                findings = validate_policy(fact, self.auditor.policy)
                missing = [item for item in findings if item.code == "missing_field"]
                if missing:
                    trace.add("validate_policy", "Required evidence is missing, so request human completion", "human_review")
                    state = "human_review"
                else:
                    trace.add("validate_policy", "Fields are present, continue to policy and history retrieval", "retrieve_evidence")
                    state = "retrieve_evidence"
                continue

            if state == "retrieve_evidence":
                assert fact is not None
                step_started = time.perf_counter()
                similar = self.auditor._retrieve(image, fact)
                timings["retrieve_s"] = round(time.perf_counter() - step_started, 4)
                if similar:
                    trace.add("retrieve_similar_receipts", "Potential duplicate candidates require a second evidence check", "verify_duplicate")
                    state = "verify_duplicate"
                else:
                    trace.add("retrieve_similar_receipts", "No candidate exceeded the duplicate threshold", "decide")
                    state = "decide"
                continue

            if state == "verify_duplicate":
                trace.add("verify_duplicate", "Compare semantic, merchant, amount and date signals before routing", "decide")
                state = "decide"
                continue

            if state == "decide":
                assert fact is not None
                step_started = time.perf_counter()
                status, probabilities, reason = self.auditor._decide(fact, findings, similar)
                timings["decide_s"] = round(time.perf_counter() - step_started, 4)
                confidence = max(probabilities.values(), default=0.0)
                if confidence < 0.60:
                    trace.add("route_decision", f"Decision confidence {confidence:.2f} is below 0.60", "human_review")
                    state = "human_review"
                else:
                    trace.add("route_decision", f"Decision confidence {confidence:.2f} is sufficient", "final_report")
                    state = "final_report"
                continue

            if state == "human_review":
                status = "review"
                reason = reason or "Evidence is incomplete or decision confidence is low"
                trace.add("request_human_review", reason, "final_report")
                state = "final_report"
                continue

            if state == "final_report":
                trace.stop_reason = "bounded workflow completed"
                break
        else:
            trace.stop_reason = "step budget exhausted"

        if fact is None:
            raise RuntimeError("receipt Agent stopped before extraction")
        if not trace.stop_reason:
            trace.stop_reason = "bounded workflow completed"
        result = AuditResult(
            image=str(image),
            facts=fact,
            findings=findings,
            similar=similar,
            status=status,
            status_probabilities=probabilities,
            decision_reason=reason,
            timings={**timings, "total_s": round(time.perf_counter() - started, 4)},
            agent_trace=trace.to_dict(),
        )
        return result, trace
