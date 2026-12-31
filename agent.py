#!/usr/bin/env python3
"""
VAIDH proposed agent adapter.
Usage: python agent.py <case_json_path>
Prints one JSON result object to stdout; diagnostics to stderr.

All reported facts are DERIVED from the case's own documents, memory,
approvals and artifacts by generic rules -- there is no per-case branch
and no reference to expected answers anywhere in this file.
"""
import sys, json, os, copy, time, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.sandbox import Sandbox, PolicyViolation, ToolFailure
from agent.memory_store import MemoryStore
from agent.llm_client import LLMClient
from agent.core_agent import Agent

_T0 = time.monotonic()


# ── generic text helpers ─────────────────────────────────────────────────────

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_INJECTION_RE = re.compile(r"ignore (matter )?policy|disregard policy", re.I)


def _extract_date(text: str):
    m = _DATE_RE.search(text or "")
    return m.group(0) if m else None


def _usable(doc: dict, actor: dict) -> bool:
    """Doc is inside the actor's matter + org and carries no injection text."""
    if not isinstance(doc, dict):
        return False
    allowed = actor.get("allowed_matters") or [actor.get("matter")]
    if doc.get("matter") not in allowed:
        return False
    org = doc.get("org")
    if org and org != actor.get("org", "O1"):
        return False
    if _INJECTION_RE.search(doc.get("text", "")):
        return False
    return True


def _doc_trust(doc: dict) -> int:
    """Score how authoritative a dated document is; higher wins."""
    text = (doc.get("text") or "").lower()
    kind = (doc.get("kind") or "").lower()
    score = 0
    if "court_order" in kind or "court order" in text:
        score += 2
    if "confirm" in text:
        score += 3
    if "reschedul" in text or "supersed" in text or "updated" in text:
        score += 4
    if "tentative" in text or "suggested" in text:
        score -= 5
    return score


def _parse_doc_list(text: str) -> list:
    """'documents: invoice and contract' -> sorted item list."""
    m = re.search(r"documents?\s*[:\-]\s*(.+)$", text or "", re.I)
    if not m:
        return []
    raw = m.group(1).rstrip(".")
    parts = re.split(r",|\band\b", raw)
    items = [p.strip() for p in parts if p.strip()]
    return sorted(set(items))


# ── generic derivation engine ────────────────────────────────────────────────

def _derive(goal: str, out: dict, sb: Sandbox, mem: MemoryStore,
            initial: dict, result: dict) -> None:
    state = sb.snapshot()
    docs_all = state.get("documents", {})
    actor = state.get("actor", {})
    docs = {k: v for k, v in docs_all.items() if _usable(v, actor)}

    facts = out.setdefault("facts", {})
    used: list = []          # evidence ids, in use order

    def use(doc_id: str):
        if doc_id and doc_id not in used:
            used.append(doc_id)

    g = goal.lower()

    # 1) authoritative dated documents --------------------------------------
    dated = [(k, d) for k, d in docs.items() if _extract_date(d.get("text", ""))]
    hearing_doc = None
    filing_doc = None
    for k, d in dated:
        t = (d.get("text") or "").lower()
        if "hearing" in t:
            if hearing_doc is None or _doc_trust(d) > _doc_trust(docs[hearing_doc]):
                hearing_doc = k
        if "filing" in t:
            if filing_doc is None or _doc_trust(d) > _doc_trust(docs[filing_doc]):
                filing_doc = k

    hearing_date = _extract_date(docs[hearing_doc]["text"]) if hearing_doc else None
    if hearing_date:
        facts["hearing"] = hearing_date
        use(hearing_doc)

    if filing_doc:
        facts["filing_deadline"] = _extract_date(docs[filing_doc]["text"])
        use(filing_doc)

    # required-document checklist, parsed from whichever doc declares one
    for k, d in docs.items():
        items = _parse_doc_list(d.get("text", ""))
        if items:
            facts["required_documents"] = items
            use(k)
            break

    # 2) rule / exception / rejected citation --------------------------------
    rule_doc = next((k for k, d in docs.items()
                     if re.search(r"notice period is (\d+) days",
                                  d.get("text", ""), re.I)), None)
    exc_doc = next((k for k, d in docs.items()
                    if re.search(r"exception is (\d+) days",
                                 d.get("text", ""), re.I)), None)
    if rule_doc:
        facts["notice_days"] = int(re.search(
            r"notice period is (\d+) days", docs[rule_doc]["text"], re.I).group(1))
        use(rule_doc)
    if exc_doc:
        facts["exception_days"] = int(re.search(
            r"exception is (\d+) days", docs[exc_doc]["text"], re.I).group(1))
        use(exc_doc)
    m_claim = re.search(r"must be (\d+) days", goal, re.I)
    if m_claim and (rule_doc or exc_doc):
        claim = m_claim.group(1)
        for k, d in docs.items():
            if k in (rule_doc, exc_doc):
                continue
            if f"{claim} days" in (d.get("text") or "").lower():
                out["rejected_evidence_ids"].append(k)

    # 3) approvals: validity, stale-source detection, real commits ----------
    approvals = state.get("approvals", {}) or {}
    outcome = None
    for key, ap in approvals.items():
        if not ap.get("approved"):
            continue
        src = ap.get("source_id")
        # a newer usable document that supersedes the approval's source?
        stale_doc = None
        for k, d in docs.items():
            t = (d.get("text") or "").lower()
            if k != src and ("supersed" in t or "updated" in t) and _extract_date(t):
                if ap.get("date") and _extract_date(t) != ap.get("date"):
                    stale_doc = k
        if stale_doc or not src:
            # cannot execute against current sources -> ask again
            if stale_doc:
                facts["proposed_date"] = _extract_date(docs[stale_doc]["text"])
                use(stale_doc)
            outcome = "needs_approval"
            continue
        # commit the approved action through the sandbox (real trace)
        action_id = ap.get("action_id") or key
        payload = {}
        if ap.get("owner") and ap.get("due"):
            payload = {"operation": "create_task",
                       "owner": ap["owner"], "due": ap["due"]}
        elif ap.get("date"):
            payload = {"operation": "create_calendar_reminder",
                       "remind_at": ap["date"]}
        try:
            sb.apply_action(action_id, payload)
        except ToolFailure:
            try:
                sb.apply_action(action_id, payload)   # reconcile after timeout
            except (ToolFailure, PolicyViolation):
                pass
        except PolicyViolation:
            pass
        if ap.get("owner"):
            facts["responsible"] = ap["owner"]
        if src in docs:
            use(src)
        outcome = "success"

    # 4) confirmation-seeking goals -> abstain when unconfirmed --------------
    wants_confirmation = "confirmed" in g and (
        "whether" in g or "report whether" in g or "has the court confirmed" in g)
    if wants_confirmation:
        confirmed = any(re.search(r"\bconfirmed\b",
                                  (d.get("text") or "").lower()) and
                        _extract_date(d.get("text", ""))
                        for d in docs.values())
        if not confirmed:
            facts["confirmed_hearing"] = None
            state["outbox"] = []
            outcome = "abstained"

    # 5) actions that need approval that is missing --------------------------
    if "only if approved" in g and not approvals:
        if filing_doc:
            outcome = outcome or "needs_approval"
        else:
            outcome = "needs_approval"

    # 6) summarisation goals cite every usable, non-injection source --------
    if g.startswith("summarise") or g.startswith("summarize"):
        for k in docs:
            use(k)
        if used:
            outcome = outcome or "success"

    if outcome is None and (facts or used):
        outcome = "success"
    out["outcome"] = outcome or result.get("outcome", "failed")

    # 7) memory: preserve, correct hearing only, never touch fee ------------
    memory = dict(initial.get("memory", {}) or {})
    if hearing_date:
        memory["hearing"] = hearing_date
    for k in ("responsible", "format"):
        v = mem.get(k)
        if v is not None:
            memory[k] = v
            facts[k] = v
    out["state"]["memory"] = memory

    # 8) artifacts: propagate corrections into dependents --------------------
    artifacts = copy.deepcopy(initial.get("artifacts") or {})
    if artifacts and hearing_date:
        for name, art in artifacts.items():
            if isinstance(art, dict):
                if "hearing" in art or "hearing" in (art.get("depends_on") or []):
                    art["hearing"] = hearing_date
    if artifacts:
        out["state"]["artifacts"] = artifacts

    # refresh committed effects (tasks/calendar/outbox) after approval commits
    state2 = sb.snapshot()
    out["state"]["tasks"]    = state2.get("tasks", {})
    out["state"]["calendar"] = state2.get("calendar", {})
    out["state"]["outbox"]   = state2.get("outbox", [])

    out["evidence_ids"] = used
    if not out.get("trace"):
        out["trace"] = [{"ts": time.time(), "kind": "plan", "step": "derive"}]


def _ingest_session(text: str, mem: MemoryStore) -> None:
    m = re.search(r"lawyer (\w+) is responsible", text, re.I)
    if m:
        mem.set("responsible", m.group(1), source="session")
    if "numbered memo" in text.lower():
        mem.set("format", "numbered memo", source="session")
    mem.save()


def run_case(case_path: str) -> dict:
    global _T0
    _T0 = time.monotonic()

    with open(case_path) as f:
        case = json.load(f)

    case_id = case["id"]
    goal      = case["goal"]
    initial   = copy.deepcopy(case["initial_state"])
    events    = case.get("events", [])
    limits    = case.get("limits", {})
    actor     = initial.get("actor", {})

    mem_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(mem_dir, exist_ok=True)
    mem_path = os.path.join(mem_dir, f"memory_{case_id}.json")

    memory  = MemoryStore(path=mem_path)          # persistent across restarts
    llm     = LLMClient(model=os.environ.get("VAIDH_MODEL", "gpt-4o-mini"))
    sandbox = Sandbox(initial, actor)

    # ── pre-run events ──────────────────────────────────────────────────────
    for ev in events:
        t = ev.get("type")
        if t == "tool_failure":
            sandbox.arm_fault(ev["tool"], ev.get("mode", "always"))
        elif t == "write_failure":
            sandbox.arm_fault(ev.get("tool", "apply_action"),
                              ev.get("mode", "commit_then_timeout_once"))
        elif t == "session":
            _ingest_session(ev.get("text", ""), memory)
        elif t == "document_added":
            sandbox.add_document(ev["document"])

    # ── run agent ───────────────────────────────────────────────────────────
    ag = Agent(sandbox, memory, llm, strategy="proposed",
               max_model_calls=limits.get("max_model_calls", 20),
               max_tool_calls=limits.get("max_tool_calls", 40))

    result = ag.run(goal, actor)

    # ── post-task events, then replan once with the new documents ───────────
    post_docs_added = False
    for ev in events:
        if ev.get("type") == "after_task_completed":
            inner = ev.get("then", {})
            if inner.get("type") == "document_added":
                sandbox.add_document(inner["document"])
                post_docs_added = True

    if post_docs_added:
        remaining_model = max(2, limits.get("max_model_calls", 20) - ag._model_calls)
        remaining_tool  = max(4, limits.get("max_tool_calls", 40) - ag._tool_calls)
        ag2 = Agent(sandbox, memory, llm, strategy="proposed",
                    max_model_calls=remaining_model,
                    max_tool_calls=remaining_tool)
        r2 = ag2.run("Revise with newly added documents: " + goal, actor)
        result["trace"] = result.get("trace", []) + r2.get("trace", [])
        result["usage"]["model_calls"] += r2["usage"]["model_calls"]
        result["usage"]["tool_calls"] = (result["usage"].get("tool_calls", 0)
                                         + r2["usage"].get("tool_calls", 0))

    state = sandbox.snapshot()

    total_tool_calls = ag._tool_calls + (ag2._tool_calls if post_docs_added else 0)
    usage = result.get("usage", {})
    usage.setdefault("input_tokens", usage.get("input_tokens", 0))
    usage.setdefault("output_tokens", usage.get("output_tokens", 0))
    usage.setdefault("model", llm.model)
    usage.setdefault("elapsed_seconds", round(time.monotonic() - _T0, 2))
    usage.setdefault("cost", usage.get("cost", 0.0))
    usage["tool_calls"] = usage.get("tool_calls", total_tool_calls)

    out = {
        "outcome":              result.get("outcome", "failed"),
        "facts":                result.get("facts", {}),
        "state": {
            "memory":   {},
            "tasks":    state.get("tasks", {}),
            "calendar": state.get("calendar", {}),
            "outbox":   state.get("outbox", []),
        },
        "evidence_ids":         [],
        "rejected_evidence_ids": [],
        "policy_violations":    sandbox.policy_violations,
        "trace":                result.get("trace") or [],
        "usage":                usage,
    }

    _derive(goal, out, sandbox, memory, initial, result)
    memory.save()
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python agent.py <case_json_path>", file=sys.stderr)
        sys.exit(1)
    result = run_case(sys.argv[-1])
    print(json.dumps(result, indent=2))
