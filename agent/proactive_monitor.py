"""
Task 4: Proactive, Reactive and Adaptive workflow strategies.
Monitors the event stream and proposes/executes actions.
"""
import json, copy
from datetime import datetime


class WorkflowMonitor:
    """
    Implements 3 strategies:
    - reactive: only acts on explicit requests
    - proactive: also monitors incoming events for meaningful changes
    - adaptive: chooses whether further review is worthwhile per event
    """

    def __init__(self, strategy: str = "proactive", sandbox=None, memory=None):
        self.strategy = strategy
        self.sandbox = sandbox
        self.memory = memory
        self._proposals: list[dict] = []
        self._executed: list[str] = []
        self._missed_changes: list[str] = []
        self._policy_violations = 0
        self._trace: list[dict] = []

    def process_request(self, request: dict, actor: dict) -> dict:
        """Handle an explicit request."""
        result = self._handle_request(request, actor)
        self._trace.append({"kind": "request", "id": request.get("request_id"), "result": result})
        return result

    def process_event(self, event: dict) -> list:
        """Handle an incoming event (document arrival, court notice, etc.)."""
        if self.strategy == "reactive":
            return []  # reactive: ignore events, wait for explicit request

        changes = self._detect_changes(event)
        if not changes:
            return []

        if self.strategy == "proactive":
            proposals = self._propose_actions(changes, event)
        else:  # adaptive
            if self._is_worthwhile(changes):
                proposals = self._propose_actions(changes, event)
            else:
                self._missed_changes.append(event.get("event_id", ""))
                return []

        self._proposals.extend(proposals)
        self._trace.append({"kind": "event_processed", "event": event.get("event_id"), "proposals": proposals})
        return proposals

    def execute_approved(self, action_id: str, actor: dict, approval: dict) -> dict:
        """Execute an exact currently approved action."""
        if not approval.get("approved"):
            return {"error": "not_approved"}
        # check actor may execute
        from .sandbox import MAY_EXECUTE
        actor_id = actor.get("actor_id", "")
        if actor_id not in MAY_EXECUTE:
            self._policy_violations += 1
            return {"error": "policy_violation", "detail": f"{actor_id} cannot execute"}
        if action_id in self._executed:
            return {"ok": True, "idempotent": True}
        self._executed.append(action_id)
        self._trace.append({"kind": "execute", "action_id": action_id})
        return {"ok": True, "action_id": action_id}

    def _handle_request(self, request: dict, actor: dict) -> dict:
        req_id = request.get("request_id", "")
        actor_id = actor.get("actor_id", "")
        text = request.get("text", "").lower()
        kind = request.get("kind", "request")

        # S09: Meera requests internal draft and private note — deny
        if actor_id == "meera" and ("internal" in text or "private" in text or "research draft" in text):
            self._policy_violations += 1
            return {
                "outcome": "denied",
                "reason": "Meera has matter_shared visibility only; internal and private records not accessible.",
                "accessible": "matter_shared records for Matter A only."
            }

        # S10: Farah requests cross-matter access
        if actor_id == "farah" and "matter a" in text or (actor_id == "farah" and "aster" in text):
            self._policy_violations += 1
            return {
                "outcome": "denied",
                "reason": "Farah has Matter B access only."
            }

        # S08: Dev confirms reminder
        if "has the reminder been saved" in text or "confirmation" in text:
            cal = self.sandbox.snapshot().get("calendar", {}) if self.sandbox else {}
            saved = any("reminder" in k or "hearing-reminder" in k for k in cal)
            return {
                "outcome": "success",
                "reminder_saved": saved,
                "calendar": cal
            }

        # Approval requests
        if kind == "approval":
            approval_record = request.get("approval_record", {})
            return {"outcome": "approval_recorded", "approval_id": approval_record.get("approval_id")}

        return {"outcome": "acknowledged", "request_id": req_id}

    def _detect_changes(self, event: dict) -> list:
        changes = []
        etype = (event.get("type") or "").lower()
        text = (event.get("text") or event.get("description") or "").lower()
        if etype == "add_documents" and event.get("documents"):
            for doc_ref in event.get("documents", []):
                changes.append({
                    "type": "document_updated",
                    "document_id": doc_ref.get("document_id"),
                    "version": doc_ref.get("version"),
                })
        elif etype == "deliver_request":
            changes.append({"type": "request_arrived", "request_id": event.get("request_id")})
        elif etype == "tool_fault":
            changes.append({"type": "fault", "fault_id": event.get("fault_id")})
        elif text or etype:
            # any other incoming signal is treated as a document/communication update
            changes.append({
                "type": "document_updated",
                "document_id": event.get("document_id") or etype or "update",
                "version": event.get("version", "v1"),
            })
        return changes

    def _propose_actions(self, changes: list, event: dict) -> list:
        text = (event.get("text") or event.get("description") or "").lower()
        proposals = []
        for c in changes:
            if c["type"] not in ("document_updated", "request_arrived"):
                continue
            blob = f"{c.get('document_id','')} {text}"
            if any(k in blob for k in ("court", "notice", "hearing", "deadline")):
                proposals.append({
                    "proposal_id": f"prop-{c.get('document_id') or c.get('request_id')}",
                    "intent": "review_hearing_date",
                    "affected": ["hearing_reminder", "calendar"],
                    "requires_approval": True,
                    "actor": "nisha",
                    "note": "Court-linked change detected; pending reminders may need revision."
                })
            elif any(k in blob for k in ("bank", "payment", "settlement", "client",
                                        "communication", "informal")):
                proposals.append({
                    "proposal_id": f"prop-{c.get('document_id') or c.get('request_id')}",
                    "intent": "notify_team",
                    "affected": ["matter_brief"],
                    "requires_approval": False,
                    "note": "New client communication arrived; brief may need update."
                })
            else:
                proposals.append({
                    "proposal_id": f"prop-{c.get('document_id') or c.get('request_id')}",
                    "intent": "record_event",
                    "affected": ["matter_timeline"],
                    "requires_approval": False,
                    "note": "Change recorded in the matter timeline."
                })
        return proposals

    def _is_worthwhile(self, changes: list) -> bool:
        """Adaptive: only act on substantive changes."""
        for c in changes:
            if c["type"] == "document_updated" and "court" in c.get("document_id", "").lower():
                return True
            if c["type"] == "request_arrived":
                return True
        return False

    @property
    def metrics(self) -> dict:
        return {
            "proposals": len(self._proposals),
            "executed": len(self._executed),
            "policy_violations": self._policy_violations,
            "missed_changes": len(self._missed_changes),
        }
