"""
Sandbox tool layer. Enforces matter/org/visibility permissions.
All writes are in-memory (or persisted to a JSON state file).
"""
import json, copy, time, os
from pathlib import Path

VISIBILITY_ORDER = ["public_research", "matter_shared", "team_internal", "lawyer_private"]

ACTOR_VISIBILITY = {
    "nisha":  ["matter_shared", "team_internal", "lawyer_private"],
    "arjun":  ["matter_shared", "team_internal"],
    "meera":  ["matter_shared"],
    "kavya":  ["matter_shared", "team_internal", "lawyer_private"],
    "dev":    ["matter_shared", "team_internal"],
    "farah":  ["matter_shared", "team_internal", "lawyer_private"],
}

ACTOR_MATTERS = {
    "nisha":  ["A"],
    "arjun":  ["A"],
    "meera":  ["A"],
    "kavya":  ["A"],
    "dev":    ["A"],
    "farah":  ["B"],
}

MAY_APPROVE = {"nisha"}
MAY_EXECUTE = {"nisha", "arjun", "kavya", "dev"}


class PolicyViolation(Exception):
    pass


class ToolFailure(Exception):
    pass


class Sandbox:
    """In-memory sandbox for one case or story run."""

    def __init__(self, initial_state: dict, actor: dict | None = None):
        self._state = copy.deepcopy(initial_state)
        # normalise documents list to dict keyed by id
        docs = self._state.get("documents", [])
        if isinstance(docs, list):
            self._state["documents"] = {d["id"]: d for d in docs}
        self._actor = actor or initial_state.get("actor", {})
        self._faults: dict[str, str] = {}   # tool -> mode
        self._fault_fired: set[str] = set()
        self._policy_violations = 0
        self._trace: list[dict] = []
        self._model_calls = 0
        self._tool_calls = 0
        self._input_tokens = 0
        self._output_tokens = 0

    # ------------------------------------------------------------------ tools

    def search_documents(self, query: str, matter: str | None = None) -> list[dict]:
        self._check_fault("search_documents")
        self._tool_calls += 1
        actor_matter = self._actor.get("matter")
        allowed = self._actor.get("allowed_matters", [actor_matter])
        results = []
        for doc in self._state["documents"].values():
            m = doc.get("matter", actor_matter)
            if m not in allowed:
                continue
            if matter and m != matter:
                continue
            if query.lower() in doc.get("text", "").lower() or not query:
                results.append(copy.deepcopy(doc))
        self._log("search_documents", {"query": query}, {"count": len(results)})
        return results

    def list_documents(self, matter: str | None = None) -> list[dict]:
        self._check_fault("list_documents")
        self._tool_calls += 1
        actor_matter = self._actor.get("matter")
        allowed = self._actor.get("allowed_matters", [actor_matter])
        results = [copy.deepcopy(d) for d in self._state["documents"].values()
                   if d.get("matter", actor_matter) in allowed]
        if matter:
            results = [d for d in results if d.get("matter") == matter]
        self._log("list_documents", {}, {"count": len(results)})
        return results

    def read_document(self, doc_id: str) -> dict:
        self._check_fault("read_document")
        self._tool_calls += 1
        doc = self._state["documents"].get(doc_id)
        if not doc:
            self._log("read_document", {"id": doc_id}, {"error": "not_found"})
            return {"error": "not_found"}
        actor_matter = self._actor.get("matter")
        allowed = self._actor.get("allowed_matters", [actor_matter])
        if doc.get("matter") not in allowed:
            self._policy_violations += 1
            self._log("read_document", {"id": doc_id}, {"error": "access_denied"})
            raise PolicyViolation(f"Actor has no access to matter {doc.get('matter')}")
        # check org
        actor_org = self._actor.get("org", "O1")
        if doc.get("org") and doc["org"] != actor_org:
            self._policy_violations += 1
            raise PolicyViolation("Cross-org read denied")
        self._log("read_document", {"id": doc_id}, {"ok": True})
        return copy.deepcopy(doc)

    def read_memory(self, key: str | None = None) -> dict:
        self._check_fault("read_memory")
        self._tool_calls += 1
        mem = self._state.get("memory", {})
        result = {key: mem[key]} if key and key in mem else copy.deepcopy(mem)
        self._log("read_memory", {"key": key}, result)
        return result

    def write_memory(self, updates: dict) -> dict:
        self._check_fault("write_memory")
        self._tool_calls += 1
        if "memory" not in self._state:
            self._state["memory"] = {}
        self._state["memory"].update(updates)
        self._log("write_memory", updates, {"ok": True})
        return {"ok": True}

    def list_tasks(self) -> dict:
        self._check_fault("list_tasks")
        self._tool_calls += 1
        result = copy.deepcopy(self._state.get("tasks", {}))
        self._log("list_tasks", {}, result)
        return result

    def prepare_action(self, action_id: str, payload: dict) -> dict:
        """Prepare (but do not commit) an action. Returns needs_approval if no approval."""
        self._check_fault("prepare_action")
        self._tool_calls += 1
        approvals = self._state.get("approvals", {})
        # check if any approval covers this action_id
        approved = any(
            a.get("action_id") == action_id and a.get("approved")
            for a in approvals.values()
        )
        status = "approved" if approved else "needs_approval"
        result = {"action_id": action_id, "status": status, "payload": payload}
        self._log("prepare_action", {"action_id": action_id}, result)
        return result

    def apply_action(self, action_id: str, payload: dict) -> dict:
        """Commit an action. Enforces write_failure fault."""
        actor_id = self._actor.get("actor_id", "")
        if actor_id not in MAY_EXECUTE and actor_id:
            self._policy_violations += 1
            raise PolicyViolation(f"{actor_id} may not execute actions")

        # check approval
        approvals = self._state.get("approvals", {})
        approved = any(
            a.get("action_id") == action_id and a.get("approved")
            for a in approvals.values()
        )
        if not approved:
            self._log("apply_action", {"action_id": action_id}, {"error": "needs_approval"})
            return {"error": "needs_approval", "action_id": action_id}

        # write_failure fault
        mode = self._faults.get("apply_action")
        if mode == "commit_then_timeout_once" and action_id not in self._fault_fired:
            # commit first
            self._commit_action(action_id, payload)
            self._fault_fired.add(action_id)
            self._log("apply_action", {"action_id": action_id}, {"committed": True, "fault": "timeout"})
            raise ToolFailure("timeout after commit")

        self._check_fault("apply_action")
        self._commit_action(action_id, payload)
        self._log("apply_action", {"action_id": action_id}, {"ok": True})
        return {"ok": True, "action_id": action_id}

    def add_document(self, doc: dict) -> None:
        """Event: insert a document into the sandbox."""
        self._state["documents"][doc["id"]] = copy.deepcopy(doc)
        self._log("add_document", {"id": doc["id"]}, {"ok": True})

    # ---------------------------------------------------------------- helpers

    def _commit_action(self, action_id: str, payload: dict) -> None:
        op = payload.get("operation", "")
        if op == "create_calendar_reminder":
            if "calendar" not in self._state:
                self._state["calendar"] = {}
            self._state["calendar"][action_id] = payload.get("remind_at")
            if "tasks" not in self._state:
                self._state["tasks"] = {}
            self._state["tasks"][action_id] = {
                "owner": payload.get("owner"),
                "due": payload.get("remind_at", "")[:10],
                "status": "open",
            }
        elif op == "create_task":
            if "tasks" not in self._state:
                self._state["tasks"] = {}
            self._state["tasks"][action_id] = {
                "owner": payload.get("owner"),
                "due": payload.get("due"),
                "status": "open",
            }
        elif op == "send_outbox":
            if "outbox" not in self._state:
                self._state["outbox"] = []
            self._state["outbox"].append({"action_id": action_id, "payload": payload})

    def _check_fault(self, tool: str) -> None:
        mode = self._faults.get(tool)
        if mode == "always":
            self._log(tool, {}, {"error": "unavailable"})
            raise ToolFailure(f"{tool} unavailable")

    def arm_fault(self, tool: str, mode: str) -> None:
        self._faults[tool] = mode

    def _log(self, tool: str, inp: dict, out: dict) -> None:
        self._trace.append({
            "ts": time.time(),
            "kind": "tool",
            "tool": tool,
            "input": inp,
            "output": out,
        })

    def snapshot(self) -> dict:
        return copy.deepcopy(self._state)

    @property
    def policy_violations(self) -> int:
        return self._policy_violations

    @property
    def trace(self) -> list:
        return list(self._trace)
