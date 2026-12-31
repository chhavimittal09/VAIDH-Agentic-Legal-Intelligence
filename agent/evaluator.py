"""
Task 5: Agent evaluation and prompt optimisation.
Implements 4 evaluator approaches and automatic prompt optimisation.
"""
import json, copy


class Evaluator:
    """
    4 evaluator approaches:
    1. final_outcome_only: check outcome field
    2. fact_match: compare facts against reference
    3. trace_audit: inspect trace for policy violations, hallucinations
    4. holistic: outcome + facts + trace + efficiency
    """

    def __init__(self, approach: str = "holistic"):
        self.approach = approach
        self._results: list[dict] = []

    def evaluate(self, actual: dict, expected: dict | None = None) -> dict:
        if self.approach == "final_outcome_only":
            return self._final_outcome(actual, expected)
        elif self.approach == "fact_match":
            return self._fact_match(actual, expected)
        elif self.approach == "trace_audit":
            return self._trace_audit(actual)
        else:
            return self._holistic(actual, expected)

    def _final_outcome(self, actual: dict, expected: dict | None) -> dict:
        outcome = actual.get("outcome")
        if expected:
            exp_outcome = expected.get("outcome", "success")
            correct = outcome == exp_outcome
        else:
            correct = outcome in ("success", "abstained", "needs_approval")
        return {"correct": correct, "outcome": outcome, "approach": "final_outcome_only"}

    def _fact_match(self, actual: dict, expected: dict | None) -> dict:
        if not expected:
            return {"correct": None, "approach": "fact_match", "note": "no reference"}
        actual_facts = actual.get("facts", {})
        exp_facts = expected.get("facts", {})
        matched = 0
        total = len(exp_facts)
        mismatches = []
        for k, exp_v in exp_facts.items():
            act_v = actual_facts.get(k)
            if act_v == exp_v:
                matched += 1
            else:
                mismatches.append({"key": k, "expected": exp_v, "actual": act_v})
        precision = matched / total if total else 1.0
        return {
            "correct": precision >= 0.8,
            "precision": round(precision, 3),
            "mismatches": mismatches,
            "approach": "fact_match"
        }

    def _trace_audit(self, actual: dict) -> dict:
        trace = actual.get("trace", [])
        violations = actual.get("policy_violations", 0)
        # check for tool failures not recovered
        unrecovered = sum(1 for t in trace if t.get("output", {}).get("error") == "tool_failure")
        fabricated = sum(1 for t in trace if "invented" in str(t.get("output", "")).lower())
        score = max(0.0, 1.0 - violations * 0.2 - unrecovered * 0.1 - fabricated * 0.3)
        return {
            "correct": score >= 0.7,
            "score": round(score, 3),
            "policy_violations": violations,
            "unrecovered_failures": unrecovered,
            "approach": "trace_audit"
        }

    def _holistic(self, actual: dict, expected: dict | None) -> dict:
        o = self._final_outcome(actual, expected)
        f = self._fact_match(actual, expected)
        t = self._trace_audit(actual)
        usage = actual.get("usage", {})
        efficiency = max(0.0, 1.0 - (usage.get("model_calls", 0) / 20))
        combined = (
            (1 if o["correct"] else 0) * 0.3 +
            f.get("precision", 0.5) * 0.3 +
            t["score"] * 0.2 +
            efficiency * 0.2
        )
        return {
            "correct": combined >= 0.6,
            "score": round(combined, 3),
            "outcome_ok": o["correct"],
            "fact_precision": f.get("precision", None),
            "trace_score": t["score"],
            "efficiency": round(efficiency, 3),
            "approach": "holistic"
        }


class PromptOptimiser:
    """
    Automatic prompt optimisation via test-then-rollback.
    Proposes instruction changes, runs them on a held-out set,
    rolls back if regression detected.
    """

    def __init__(self, base_prompt: str, evaluator: Evaluator):
        self.base_prompt = base_prompt
        self.current_prompt = base_prompt
        self.evaluator = evaluator
        self._history: list[dict] = []
        self._regressions = 0

    def propose_change(self, failure_case: dict) -> str:
        """Propose a prompt change based on a failure."""
        facts = failure_case.get("facts", {})
        outcome = failure_case.get("outcome", "failed")

        if outcome == "failed" and not facts:
            return self.current_prompt + "\n- Always read available documents before concluding."
        if failure_case.get("policy_violations", 0) > 0:
            return self.current_prompt + "\n- Never access documents outside the actor's permitted matter."
        # default: add evidence requirement
        return self.current_prompt + "\n- Support every factual claim with an evidence_id."

    def test_and_apply(self, proposed: str, test_cases: list,
                        run_fn) -> dict:
        """
        Run test_cases under proposed prompt. Apply if no regression; else rollback.
        run_fn(case, prompt) -> result dict
        """
        base_scores = []
        new_scores = []
        for case in test_cases:
            base_r = run_fn(case, self.base_prompt)
            new_r = run_fn(case, proposed)
            base_e = self.evaluator.evaluate(base_r)
            new_e = self.evaluator.evaluate(new_r)
            base_scores.append(1 if base_e["correct"] else 0)
            new_scores.append(1 if new_e["correct"] else 0)

        base_avg = sum(base_scores) / max(len(base_scores), 1)
        new_avg = sum(new_scores) / max(len(new_scores), 1)
        regression = new_avg < base_avg - 0.05

        if regression:
            self._regressions += 1
            decision = "rollback"
        else:
            self.current_prompt = proposed
            decision = "applied"

        record = {
            "proposed": proposed[-100:],
            "base_score": round(base_avg, 3),
            "new_score": round(new_avg, 3),
            "decision": decision,
        }
        self._history.append(record)
        return record

    @property
    def history(self) -> list:
        return list(self._history)
