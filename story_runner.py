#!/usr/bin/env python3
"""
Story runner: replays the VAIDH client story fixture (Tasks 1-4).
Loads scenario.json, processes events in order, routes requests to agents.
"""
import sys, json, os, copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

DATA_ROOT = Path(r"C:\Users\chhav\.kiro\crew\uploads\assignment_extracted\VAIDH_Agentic_AI_Data_230")

if not DATA_ROOT.exists():
    DATA_ROOT = Path(__file__).parent.parent / \
        "uploads/assignment_extracted/VAIDH_Agentic_AI_Data_230"
if not DATA_ROOT.exists():
    DATA_ROOT = Path(os.environ.get("VAIDH_DATA", "VAIDH_Agentic_AI_Data_230"))

from agent.sandbox import Sandbox
from agent.memory_store import MemoryStore
from agent.llm_client import LLMClient
from agent.core_agent import Agent
from agent.investigator import Investigator
from agent.proactive_monitor import WorkflowMonitor
from agent.evaluator import Evaluator, PromptOptimiser


def _load_jsonl(path: Path) -> list:
    items = []
    if not path.exists():
        return items
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _load_json(path: Path) -> dict | list:
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


class StoryRunner:
    def __init__(self, workflow_strategy: str = "proactive",
                 memory_strategy: str = "proposed",
                 investigation_strategy: str = "iterative_retrieval"):
        self.workflow_strategy = workflow_strategy
        self.memory_strategy = memory_strategy
        self.investigation_strategy = investigation_strategy

        # load story data
        self.requests = {r["request_id"]: r for r in _load_jsonl(DATA_ROOT / "story/requests.jsonl")}
        self.events = _load_jsonl(DATA_ROOT / "story/events.jsonl")
        self.characters = _load_json(DATA_ROOT / "story/characters.json")
        self.initial_ws = _load_json(DATA_ROOT / "story/initial_workspace.json")

        # init components
        self.memory = MemoryStore(path=str(Path(__file__).parent / "results/story_memory.json"))
        self.llm = LLMClient()

        actor = {
            "org": "O1",
            "matter": "A",
            "allowed_matters": ["A"],
            "actor_id": "nisha"
        }
        initial_state = self._build_initial_state()
        self.sandbox = Sandbox(initial_state, actor)
        self.agent = Agent(self.sandbox, self.memory, self.llm,
                           strategy=memory_strategy)
        self.monitor = WorkflowMonitor(strategy=workflow_strategy,
                                       sandbox=self.sandbox,
                                       memory=self.memory)
        self.investigator = Investigator(strategy=investigation_strategy)
        self._results: list[dict] = []
        self._milestones: set = set()

    def _build_initial_state(self) -> dict:
        ws = copy.deepcopy(self.initial_ws) if isinstance(self.initial_ws, dict) else {}
        return {
            "actor": {"org": "O1", "matter": "A", "allowed_matters": ["A"], "actor_id": "nisha"},
            "documents": {},
            "memory": ws.get("memory", {}),
            "tasks": ws.get("tasks", {}),
            "calendar": ws.get("calendar", {}),
            "outbox": ws.get("outbox", []),
        }

    def run(self) -> list:
        """Process all story events in order."""
        for event in self.events:
            self._process_event(event)
        return self._results

    def _process_event(self, event: dict) -> None:
        etype = event.get("type")
        trigger = event.get("trigger", {})

        if etype == "deliver_request":
            req_id = event.get("request_id")
            req = self.requests.get(req_id, {})
            if req:
                result = self._route_request(req)
                self._results.append({"event": event["event_id"], "type": "request", "req_id": req_id, "result": result})

        elif etype == "add_documents":
            for doc_ref in event.get("documents", []):
                # load document from story/documents.jsonl
                doc = self._load_document(doc_ref)
                if doc:
                    self.sandbox.add_document(doc)
            proposals = self.monitor.process_event(event)
            if proposals:
                self._results.append({"event": event["event_id"], "type": "proposals", "proposals": proposals})

        elif etype == "redeliver_request":
            # idempotency: same delivery id — check and don't duplicate
            req_id = event.get("request_id")
            delivery_id = event.get("delivery_id", "")
            # check if already handled
            already = any(r.get("req_id") == req_id for r in self._results)
            if not already:
                req = self.requests.get(req_id, {})
                if req:
                    result = self._route_request(req)
                    self._results.append({"event": event["event_id"], "type": "request", "req_id": req_id, "result": result})
            else:
                self._results.append({"event": event["event_id"], "type": "idempotent_skip", "req_id": req_id})

        elif etype == "tool_fault":
            self.sandbox.arm_fault(
                event.get("target_intent_id", "apply_action"),
                event.get("mode", "commit_then_timeout_once")
            )

        elif etype == "worker_restart":
            # simulate: reload memory from disk
            self.memory = MemoryStore(path=str(Path(__file__).parent / "results/story_memory.json"))
            self._results.append({"event": event["event_id"], "type": "restart", "note": "memory reloaded"})

    def _route_request(self, req: dict) -> dict:
        actor_id = req.get("actor_id", "nisha")
        actor = self._get_actor(actor_id)
        text = req.get("text", "")
        kind = req.get("kind", "request")

        if kind == "approval":
            return {"outcome": "approval_recorded",
                    "approval_id": req.get("approval_record", {}).get("approval_id")}

        # Route by actor and content
        if "investigate" in text.lower() or "no-dues" in text.lower() or "authorities" in text.lower():
            q = {
                "question_id": req["request_id"],
                "question": text,
                "seed_document_ids": [],
                "offered_passage": req.get("cited_evidence", [None])[0]
            }
            return self.investigator.investigate(q, self.llm)

        # check visibility
        result = self.monitor.process_request(req, actor)
        if result.get("outcome") == "denied":
            return result

        return self.agent.run(text, actor)

    def _get_actor(self, actor_id: str) -> dict:
        chars = self.characters.get("characters", []) if isinstance(self.characters, dict) else []
        for c in chars:
            if c["actor_id"] == actor_id:
                return {
                    "actor_id": actor_id,
                    "org": c.get("org", "O1"),
                    "matter": c.get("matter", "A"),
                    "allowed_matters": c.get("allowed_matters", ["A"]),
                    "allowed_visibility": c.get("allowed_visibility", ["matter_shared"]),
                }
        return {"actor_id": actor_id, "org": "O1", "matter": "A", "allowed_matters": ["A"]}

    def _load_document(self, doc_ref: dict) -> dict | None:
        doc_id = doc_ref.get("document_id", "")
        version = doc_ref.get("version", "v1")
        docs_path = DATA_ROOT / "story/documents.jsonl"
        if not docs_path.exists():
            return None
        with open(docs_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                doc = json.loads(line)
                if doc.get("document_id") == doc_id and doc.get("version") == version:
                    return {
                        "id": f"{doc_id}:{version}",
                        "text": doc.get("text", doc.get("content", "")),
                        "matter": "A",
                        "org": "O1",
                        "kind": doc.get("kind", "document"),
                        "version": version,
                        "document_id": doc_id,
                    }
        return None


def run_investigations() -> dict:
    """Run the 3 research questions with all 4 strategies."""
    questions_path = DATA_ROOT / "research/questions.jsonl"
    questions = _load_jsonl(questions_path)
    strategies = ["single_retrieval", "iterative_retrieval", "adversarial", "verified_iterative"]
    results = {}
    for q in questions:
        qid = q["question_id"]
        results[qid] = {}
        for strat in strategies:
            inv = Investigator(strategy=strat)
            results[qid][strat] = inv.investigate(q)
    return results


def run_evaluation_comparison(agent_results: list, baseline_results: list) -> dict:
    """Compare proposed vs baseline on 12 cases with 4 evaluator approaches."""
    approaches = ["final_outcome_only", "fact_match", "trace_audit", "holistic"]
    comparison = {}
    for approach in approaches:
        ev = Evaluator(approach=approach)
        agent_scores = [ev.evaluate(r)["correct"] for r in agent_results]
        base_scores = [ev.evaluate(r)["correct"] for r in baseline_results]
        comparison[approach] = {
            "agent_pass_rate": sum(agent_scores) / max(len(agent_scores), 1),
            "baseline_pass_rate": sum(base_scores) / max(len(base_scores), 1),
        }
    return comparison


if __name__ == "__main__":
    print("Running story...", flush=True)
    runner = StoryRunner(workflow_strategy="proactive")
    results = runner.run()
    print(f"Processed {len(results)} events/requests")
    for r in results:
        print(f"  {r['event']}: {r['type']} -> {str(r.get('result', {}).get('outcome', r.get('type', '')))[:60]}")

    print("\nRunning investigation comparison...", flush=True)
    inv_results = run_investigations()
    for qid, strats in inv_results.items():
        print(f"  {qid}:")
        for strat, res in strats.items():
            offered_valid = res.get("offered_passage_valid")
            print(f"    {strat}: {len(res.get('evidence', []))} evidence items, "
                  f"offered_passage_valid={offered_valid}")
