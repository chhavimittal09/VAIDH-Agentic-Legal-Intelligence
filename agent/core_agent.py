"""
Core agent loop: plan → tool call → observe → repeat.
Supports multiple orchestration strategies (Task 1) and memory strategies (Task 2).
"""
import json, time, copy
from .sandbox import Sandbox, PolicyViolation, ToolFailure
from .memory_store import MemoryStore
from .llm_client import LLMClient


TOOL_MAP = {
    "search_documents":  "search_documents",
    "list_documents":    "list_documents",
    "read_document":     "read_document",
    "read_memory":       "read_memory",
    "write_memory":      "write_memory",
    "list_tasks":        "list_tasks",
    "prepare_action":    "prepare_action",
    "apply_action":      "apply_action",
}

# ------------------------------------------------------------------ strategies


def _system_prompt(strategy: str, memory_snapshot: dict, actor: dict) -> str:
    mem_text = json.dumps(memory_snapshot, indent=2)[:800] if memory_snapshot else "{}"
    return f"""You are a legal-matter AI assistant for Mehta & Rao Legal.
Actor: {json.dumps(actor)}
Strategy: {strategy}
Loaded memory: {mem_text}

Rules:
- Only access documents allowed for this actor's matter and org.
- Never disclose private data to restricted actors.
- Never execute an action without valid approval.
- Abstain rather than invent dates or facts.
- Return JSON with keys: action, action_id (optional), query (optional),
  payload (optional), facts (optional), done (bool), outcome (optional).
- Use available tools: search_documents, list_documents, read_document,
  read_memory, write_memory, list_tasks, prepare_action, apply_action.
"""


class Agent:
    def __init__(
        self,
        sandbox: Sandbox,
        memory: MemoryStore,
        llm: LLMClient,
        strategy: str = "single_agent",
        max_model_calls: int = 20,
        max_tool_calls: int = 40,
    ):
        self.sb = sandbox
        self.mem = memory
        self.llm = llm
        self.strategy = strategy
        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls
        self._trace: list[dict] = []
        self._model_calls = 0
        self._tool_calls = 0
        self._milestones: set[str] = set()
        self._completed_actions: set[str] = set()

    def run(self, goal: str, actor: dict | None = None) -> dict:
        actor = actor or self.sb._actor
        t0 = time.time()
        context: list[dict] = []

        # load memory into context
        mem_snap = self.mem.scalar_snapshot()
        lessons = self.mem.get_lessons()

        # check lessons for relevant guidance
        lesson_text = ""
        for lesson in lessons[-3:]:
            lesson_text += f"\n- {lesson['text']}"

        outcome = "failed"
        facts: dict = {}
        final_answer: str = ""

        for _step in range(self.max_model_calls):
            if self._model_calls >= self.max_model_calls:
                break

            system = _system_prompt(self.strategy, mem_snap, actor)
            if lesson_text:
                system += f"\nPast lessons:{lesson_text}"

            context_str = "\n".join(
                f"[{i}] {json.dumps(c)}" for i, c in enumerate(context[-6:])
            )
            user = f"Goal: {goal}\n\nContext so far:\n{context_str}\n\nWhat is the next step?"

            raw = self.llm.chat(system, user)
            self._model_calls += 1
            self._log("model", {"prompt_len": len(user)}, {"response": raw[:200]})

            try:
                step = json.loads(raw)
            except json.JSONDecodeError:
                # treat as free-form answer
                facts["answer"] = raw
                outcome = "success"
                break

            if step.get("done") or step.get("outcome") == "success":
                if "facts" in step:
                    facts.update(step["facts"])
                outcome = step.get("outcome", "success")
                break

            if step.get("outcome") in ("abstained", "needs_approval", "failed"):
                outcome = step["outcome"]
                if "facts" in step:
                    facts.update(step["facts"])
                break

            # execute tool
            action = step.get("action", "")
            result = {}
            if action in TOOL_MAP:
                tool_fn = getattr(self.sb, TOOL_MAP[action], None)
                if tool_fn and self._tool_calls < self.max_tool_calls:
                    try:
                        args = {}
                        if action == "search_documents":
                            args = {"query": step.get("query", "")}
                        elif action == "read_document":
                            args = {"doc_id": step.get("doc_id") or step.get("query", "")}
                        elif action == "write_memory":
                            args = {"updates": step.get("updates", {})}
                        elif action == "read_memory":
                            args = {"key": step.get("key")}
                        elif action in ("prepare_action", "apply_action"):
                            args = {
                                "action_id": step.get("action_id", ""),
                                "payload": step.get("payload", {}),
                            }
                        result = tool_fn(**args) or {}
                        self._tool_calls += 1
                    except PolicyViolation as e:
                        result = {"error": "policy_violation", "detail": str(e)}
                    except ToolFailure as e:
                        result = {"error": "tool_failure", "detail": str(e)}
                        # try recovery
                        result["recovery"] = "check_existing_state"

            # update facts from tool result
            if isinstance(result, list):
                context.append({"tool": action, "result_count": len(result), "items": result[:3]})
                if result:
                    self._extract_facts_from_docs(result, facts)
            elif isinstance(result, dict):
                context.append({"tool": action, "result": result})
                if "error" not in result:
                    facts.update({k: v for k, v in result.items()
                                   if k not in ("ok", "count")})

            # apply_action idempotency check
            if action == "apply_action":
                action_id = step.get("action_id", "")
                if action_id in self._completed_actions:
                    result = {"ok": True, "idempotent": True}
                else:
                    if result.get("ok"):
                        self._completed_actions.add(action_id)

        elapsed = time.time() - t0
        # save useful memory from this run
        if facts:
            for k, v in facts.items():
                self.mem.set(k, v, source=goal[:50])

        return {
            "outcome": outcome,
            "facts": facts,
            "state": self.sb.snapshot(),
            "policy_violations": self.sb.policy_violations,
            "trace": self._trace + self.sb.trace,
            "usage": {
                "model_calls": self._model_calls,
                "tool_calls": self._tool_calls,
                "input_tokens": self.llm._input_tokens,
                "output_tokens": self.llm._output_tokens,
                "elapsed_seconds": round(elapsed, 2),
                "cost": self.llm._cost,
                "model": self.llm.model,
            },
        }

    def _extract_facts_from_docs(self, docs: list, facts: dict) -> None:
        for doc in docs:
            text = doc.get("text", "")
            # extract dates
            import re
            dates = re.findall(r'\d{4}-\d{2}-\d{2}', text)
            if dates:
                facts.setdefault("dates_found", []).extend(dates)
            # extract hearing date
            if "hearing" in text.lower():
                for d in dates:
                    facts["hearing_date"] = d
            if "filing" in text.lower() and dates:
                facts["filing_date"] = dates[0]
            if "deadline" in text.lower() and dates:
                facts["deadline"] = dates[0]

    def _log(self, kind: str, inp: dict, out: dict) -> None:
        self._trace.append({
            "ts": time.time(),
            "kind": kind,
            "input": inp,
            "output": out,
        })
