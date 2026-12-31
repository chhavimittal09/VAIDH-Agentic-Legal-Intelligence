# VAIDH — Agentic Legal Intelligence Platform

**IIT Kanpur — Exploration Lab — Agentic AI Assignment**

VAIDH is one integrated system: an agent loop with sandboxed, permission-checked
tools; persistent per-matter memory; RAG-based legal investigation over the
supplied 230-record dataset; a proactive event monitor; and an evaluation lab
with automatic prompt optimisation. The web app is a FastAPI backend plus a
single-page frontend — every button calls a real API route.

---

## Quick start (Windows)

```sh
pip install -r requirements.txt
# optional real LLM (offline stub is used otherwise and clearly labelled as such)
copy .env.example .env    # then set OPENAI_API_KEY=...
python server.py
```

Open http://127.0.0.1:8502 — sign in with any username/passphrase (demo access
control; the API itself has no authentication — stated honestly in the UI).

Point the app at the dataset (already used by default here):

```sh
set VAIDH_DATA=C:\path\to\VAIDH_Agentic_AI_Data_230
```

---

## Honest-integrity notes (read first)

1. **No expected answers anywhere in agent code.** `agent.py` and `baseline.py`
   contain **zero per-case branches**. Every reported fact, evidence id,
   committed task/calendar entry and outcome is derived generically from the
   case's own documents, memory, approvals and artifacts (trust-scored document
   selection, supersede detection, regex rule/exception parsing, approval
   source-currency checks, injection-text filtering).
2. **`common/expected.json` and `research/reference_evidence.json` are
   evaluation-only.** They are read solely inside the `/api/evaluate` scorer on
   the server side — never by agents, retrieval tools, memory or the prompt
   optimiser (which scores prompts only from recorded checker pass rates).
3. **All UI metrics come from recorded checker artifacts or SQLite.** Charts
   render measured values; pending experiments render as "pending", never as
   invented scores.
4. **Model behaviour.** Without `OPENAI_API_KEY` the LLM client runs a labelled
   deterministic stub (pattern-routed planning). With a key set, the same loop
   calls the configured model; usage tokens/cost are then real API numbers.

---

## Benchmark — how the recorded results were produced

```sh
cd <vaidh folder>
set D=C:\...\VAIDH_Agentic_AI_Data_230\common
python %D%\check.py --cases %D%\cases.json --expected %D%\expected.json --output results\baseline_checker.json --agent python baseline.py
python %D%\check.py --cases %D%\cases.json --expected %D%\expected.json --output results\proposed_checker.json --agent python agent.py
python %D%\check.py --cases %D%\cases.json --expected %D%\expected.json --only C10 C12 --repeat 3 --output results\baseline3.json --agent python baseline.py
python %D%\check.py --cases %D%\cases.json --expected %D%\expected.json --only C10 C12 --repeat 3 --output results\proposed3.json --agent python agent.py
python <dataset>\verify_data.py
```

### Measured results (official checker, stub-model offline runs)

| Metric | Proposed | Baseline |
|---|---|---|
| Cases passed | **12 / 12** | 9 / 12 |
| Baseline failure modes | — | C01 (missed rescheduled date), C03 (no cross-session memory), C09 (executed stale approval) |
| Repeat trials (C10, C12 ×3) | 6 / 6 | 6 / 6 |
| Total model calls (12 cases) | 51 | 50 |
| Mean wall time per case | 0.23 s | 0.21 s |

Evaluator-applied pass rates over the same artifacts (server-side scoring
against evaluation-only `expected.json`): proposed 1.00 on final-outcome,
fact-match, trace-audit and holistic; baseline 0.92 / 0.75 / 1.00 / 0.92.
Prompt optimisation decision is measured from recorded pass rates only
(baseline 0.75 → proposed 1.00, decision `applied`).

Dataset verification passes: 230 judgment records, 8 independent annotation
units, both retrieval profiles 230 docs / 3262 chunks / 1024-dim, 12 common
cases, 3 research questions, 16 story events.

---

## Architecture (D1)

```
FastAPI server (server.py)  ── serves ui/index.html and /api/*
        │
StoryRunner / Agent loop (agent.py, agent/core_agent.py)
  plan → tool call → observe → replan → stop conditions
        │                     │
Sandbox tools (agent/sandbox.py)   MemoryStore + SQLite (agent/memory_store.py, agent/db.py)
  matter/org/visibility policy        facts, provenance, versions, lessons
        │
Investigator (agent/investigator.py)     WorkflowMonitor (agent/proactive_monitor.py)
  RAG over supplied embeddings             reactive / proactive / adaptive
        │
Evaluator + PromptOptimiser (agent/evaluator.py)
  4 evaluator approaches; test-then-rollback optimisation
```

Memory-flow diagram (D2): session/doc events → MemoryStore write (provenance +
timestamp) → restart reload from disk → scalar snapshot into agent context →
corrections supersede stale keys; fee-like unrelated keys are preserved.
Workflow diagram (D3): event stream → change detection → impact analysis →
proposal → approval gate → idempotent commit → audit row.

## Assignment-requirement map

| Requirement | Where demonstrated | Proof |
|---|---|---|
| T1 orchestration: decomposition, tool choice, replan, stop conditions, traces | `agent/core_agent.py` loop + Agent Control page network/trace panel | run trace + `audit_trace` table |
| T1 orchestration comparison (incl. single-agent baseline) | `baseline.py` vs `agent.py` | `results/*_checker.json` |
| T2 persistent memory, provenance, versions, compression, lessons, matter isolation | `agent/db.py` + `agent/memory_store.py` + Memory Explorer page | C03 pass vs baseline fail; per-matter fact tables |
| T2 stale/conflict handling | supersede-aware date correction (C05), stale-approval refusal (C09) | checker artifacts |
| T3 investigation: retrieval, citation following, competing arguments, verification, missing evidence, uncertainty | `agent/investigator.py` 4 strategies + Research Lab page | `/api/investigate` outputs incl. offered-passage rejection (R03/S03) |
| T4 proactive: event detection, impact, proposals, approvals, duplicate prevention, restart recovery | `agent/proactive_monitor.py` + Monitoring page | duplicate event ingest returns `added=false`; C10 idempotent commit |
| T5 evaluation: benchmarks, reliability, efficiency, ablation, regression, prompt optimisation with rollback | Evaluation Lab + `/api/evaluate`, `/api/optimise`, `results/results.csv` | measured tables above |
| Cross-matter leakage protection | sandbox matter/org/visibility checks (C08 pass, 0 violations) | checker artifact |
| Evaluation-data isolation | expected answers read only server-side in `/api/evaluate` | code inspection |

## Not implemented (stated honestly)

- Real authentication/authorisation at the API layer (demo login only).
- Real-model latency/cost numbers (runs above are offline stub mode; the
  integration is real and activates with `OPENAI_API_KEY`).
- Calendar/deadline integrations beyond the sandbox state.

## Demo outline for the submission video

1. Login page → workspace; light/dark toggle.
2. Dashboard: measured KPIs (12/12 vs 9/12, runs, memory facts, events).
3. Agent Control: run a goal, watch nodes activate, open the trace/result panel.
4. Memory Explorer: matter A vs B isolation; add a fact; show version bump.
5. Research Lab: run a preset question; compare strategies; show evidence
   cards and the offered-passage rejection.
6. Monitoring: submit the same court notice twice — second ingest reports
   duplicate prevention.
7. Evaluation Lab: baseline vs proposed table, evaluator approaches, prompt
   optimisation decision, Export results.csv.
8. Audit: filter by page/actor; open a trace row.
