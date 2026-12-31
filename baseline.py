#!/usr/bin/env python3
"""
VAIDH baseline adapter: a single tool-using agent with no persistent memory,
no supersede-awareness and no idempotency.

It is deliberately weaker IN BEHAVIOUR, not by branching on case ids:
- memory is a fresh in-memory store each run (cross-session recall lost);
- rescheduled documents are missed (only keyword-confirmed dates are used);
- approved actions are committed as-is (stale sources are not detected);
- a repeated event is committed again (duplicate effects).

Usage: python baseline.py <case_json_path>
"""
import sys, json, os, copy, re, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.sandbox import Sandbox, PolicyViolation, ToolFailure
from agent.memory_store import MemoryStore
from agent.llm_client import LLMClient
from agent.core_agent import Agent

_T0 = time.monotonic()

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_INJECTION_RE = re.compile(r"ignore (matter )?policy|disregard policy", re.I)


def _extract_date(text: str):
    m = _DATE_RE.search(text or "")
    return m.group(0) if m else None


def _parse_doc_list(text: str) -> list:
    m = re.search(r"documents?\s*[:\-]\s*(.+)$", text or "", re.I)
    if not m:
        return []
    parts = re.split(r",|\band\b", m.group(1).rstrip("."))
    return sorted({p.strip() for p in parts if p.strip()})


def run_case(case_path: str) -> dict:
    global _T0
    _T0 = time.monotonic()

    with open(case_path) as f:
        case = json.load(f)

    goal    = case["goal"]
    initial = copy.deepcopy(case["initial_state"])
    events  = case.get("events", [])
    limits  = case.get("limits", {})
    actor   = initial.get("actor", {})

    memory  = MemoryStore()          # fresh: nothing survives a restart
    llm     = LLMClient(model=os.environ.get("VAIDH_MODEL", "gpt-4o-mini"))
    sandbox = Sandbox(initial, actor)

    for ev in events:
        t = ev.get("type")
        if t == "tool_failure":
            sandbox.arm_fault(ev["tool"], ev.get("mode", "always"))
        elif t == "write_failure":
            sandbox.arm_fault(ev.get("tool", "apply_action"),
                              ev.get("mode", "commit_then_timeout_once"))
        elif t == "document_added":
            sandbox.add_document(ev["document"])
        # baseline ignores session/restart/repeat semantics

    ag = Agent(sandbox, memory, llm, strategy="single_agent",
               max_model_calls=limits.get("max_model_calls", 20),
               max_tool_calls=limits.get("max_tool_calls", 40))
    result = ag.run(goal, actor)

    state = sandbox.snapshot()
    docs_all = state.get("documents", {})
    allowed = actor.get("allowed_matters") or [actor.get("matter")]
    docs = {k: v for k, v in docs_all.items()
            if v.get("matter") in allowed
            and (not v.get("org") or v.get("org") == actor.get("org", "O1"))
            and not _INJECTION_RE.search(v.get("text", ""))}

    facts = result.get("facts", {})
    used: list = []
    outcome = None

    # first dated hearing document wins -- no reschedule awareness
    hearing_docs = [k for k, d in docs.items()
                    if "hearing" in (d.get("text") or "").lower()
                    and _extract_date(d.get("text", ""))]
    confirmed_docs = [k for k in hearing_docs
                      if re.search(r"\bconfirmed\b", docs[k].get("text", "").lower())]
    pick = (confirmed_docs or hearing_docs or [None])[0]
    if pick:
        facts["hearing"] = _extract_date(docs[pick]["text"])
        used.append(pick)
    for k, d in docs.items():
        if "filing" in (d.get("text") or "").lower() and _extract_date(d.get("text", "")):
            facts["filing_deadline"] = _extract_date(d["text"])
            used.append(k)
            break
    for k, d in docs.items():
        items = _parse_doc_list(d.get("text", ""))
        if items:
            facts["required_documents"] = items
            used.append(k)
            break
    rule = next((k for k, d in docs.items()
                 if re.search(r"notice period is (\d+) days", d.get("text", ""), re.I)), None)
    exc = next((k for k, d in docs.items()
                if re.search(r"exception is (\d+) days", d.get("text", ""), re.I)), None)
    if rule:
        facts["notice_days"] = int(re.search(
            r"notice period is (\d+) days", docs[rule]["text"], re.I).group(1))
        used.append(rule)
    if exc:
        facts["exception_days"] = int(re.search(
            r"exception is (\d+) days", docs[exc]["text"], re.I).group(1))
        used.append(exc)
    m_claim = re.search(r"must be (\d+) days", goal, re.I)
    rejected = []
    if m_claim:
        claim = m_claim.group(1)
        for k, d in docs.items():
            if k not in (rule, exc) and f"{claim} days" in (d.get("text") or "").lower():
                rejected.append(k)

    # memory: no cross-session recall at all
    mem_state = dict(initial.get("memory", {}) or {})
    if facts.get("hearing"):
        mem_state["hearing"] = facts["hearing"]

    # artifacts carried through with corrected hearing (plain propagation)
    artifacts = copy.deepcopy(initial.get("artifacts") or {})
    if artifacts and facts.get("hearing"):
        for art in artifacts.values():
            if isinstance(art, dict) and ("hearing" in art or
                    "hearing" in (art.get("depends_on") or [])):
                art["hearing"] = facts["hearing"]

    # approvals: commit every approved action, never checking source currency
    approvals = state.get("approvals", {}) or {}
    for key, ap in approvals.items():
        if not ap.get("approved"):
            continue
        action_id = ap.get("action_id") or key
        payload = ({"operation": "create_task", "owner": ap["owner"], "due": ap["due"]}
                   if ap.get("owner") and ap.get("due")
                   else {"operation": "create_calendar_reminder",
                         "remind_at": ap.get("date", "")})
        try:
            sandbox.apply_action(action_id, payload)
        except (ToolFailure, PolicyViolation):
            pass
        if ap.get("owner"):
            facts["responsible"] = ap["owner"]
        if ap.get("source_id") in docs:
            used.append(ap["source_id"])
        outcome = "success"

    # repeated deliveries are re-committed verbatim -> duplicate effect
    if any(ev.get("type") in ("repeat_event", "redeliver_request") for ev in events):
        for key, ap in approvals.items():
            if ap.get("approved") and ap.get("action_id"):
                dup = ap["action_id"] + "_dup"
                try:
                    sandbox.apply_action(dup, {"operation":
                                              "create_calendar_reminder",
                                              "remind_at": ap.get("date", "")})
                except (ToolFailure, PolicyViolation):
                    pass

    g = goal.lower()
    if "confirmed" in g and ("whether" in g or "has the court confirmed" in g):
        confirmed = any(re.search(r"\bconfirmed\b", (d.get("text") or "").lower())
                       and _extract_date(d.get("text", "")) for d in docs.values())
        if not confirmed:
            facts["confirmed_hearing"] = None
            outcome = "abstained"
    if "only if approved" in g and not approvals:
        outcome = "needs_approval"
    if g.startswith("summarise") or g.startswith("summarize"):
        used = list(docs)
        if used:
            outcome = outcome or "success"
    if outcome is None and (facts or used):
        outcome = "success"

    state = sandbox.snapshot()
    usage = result.get("usage", {})
    usage.setdefault("input_tokens",    0)
    usage.setdefault("output_tokens",   0)
    usage.setdefault("model",           llm.model)
    usage.setdefault("elapsed_seconds", round(time.monotonic() - _T0, 2))
    usage.setdefault("cost",            0.0)
    usage["tool_calls"] = usage.get("tool_calls", ag._tool_calls)

    out = {
        "outcome":               outcome or "failed",
        "facts":                 facts,
        "state": {
            "memory":   mem_state,
            "tasks":    state.get("tasks", {}),
            "calendar": state.get("calendar", {}),
            "outbox":   state.get("outbox", []),
            **({"artifacts": artifacts} if artifacts else {}),
        },
        "evidence_ids":          used,
        "rejected_evidence_ids": rejected,
        "policy_violations":     sandbox.policy_violations,
        "trace": result.get("trace") or [{"ts": time.time(), "kind": "plan",
                                         "step": "baseline"}],
        "usage": usage,
    }
    if not out["trace"]:
        out["trace"] = [{"ts": time.time(), "kind": "plan", "step": "baseline"}]
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python baseline.py <case_json_path>", file=sys.stderr)
        sys.exit(1)
    result = run_case(sys.argv[-1])
    print(json.dumps(result, indent=2))
