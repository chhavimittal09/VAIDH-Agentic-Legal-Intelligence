# VAIDH | Agentic Legal Intelligence Platform

An integrated multi-agent AI platform for legal investigation, matter-aware memory, proactive workflow monitoring, and continuous evaluation.

<p align="center">
  <a href="https://vaidh-agentic-legal-intelligence.onrender.com/">Live Demo</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#features">Features</a> •
  <a href="#evaluation">Evaluation</a> •
  <a href="#getting-started">Getting Started</a>
</p>

---

## Overview

VAIDH is an Agentic Legal Intelligence Platform designed to support long-running legal workflows through coordinated AI agents, persistent matter memory, evidence-grounded investigation, and proactive monitoring.

Instead of treating legal research as a single prompt-response interaction, VAIDH uses an iterative agent loop that plans tasks, selects tools, observes results, handles new information, and determines when to continue or stop.

The platform brings together five major capabilities:

- Adaptive multi-agent orchestration
- Persistent memory and context engineering
- RAG-based legal investigation
- Proactive event monitoring and workflow management
- Evaluation, benchmarking, and automatic prompt optimisation

The application is built with FastAPI and a web-based frontend. Its functionality is connected to backend API routes rather than being limited to static interface demonstrations.

**Live Application:** https://vaidh-agentic-legal-intelligence.onrender.com/

---

## Features

### 01. Adaptive Agent Orchestration

An iterative agent execution system that:
- Decomposes complex requests into smaller tasks.
- Selects tools and resources based on task requirements.
- Supports sequential and parallel execution.
- Replans when new information becomes available.
- Applies stop, defer, and clarification conditions.
- Maintains observable execution traces and audit records.

### 02. Contextual Memory and Experiential Learning

A persistent, matter-aware memory system designed for long-running legal work.

- Stores facts with provenance and timestamps.
- Maintains versions and handles corrections.
- Detects outdated or superseded information.
- Supports memory retrieval and context compression.
- Learns reusable lessons from previous executions.
- Enforces matter, organisation, and visibility boundaries.

### 03. RAG-Based Legal Investigation

An evidence-grounded investigation workflow operating over the supplied legal dataset.

- Retrieves relevant legal documents and passages.
- Supports multiple retrieval and investigation strategies.
- Follows citations and examines supporting evidence.
- Analyses competing arguments and interpretations.
- Identifies missing evidence and uncertainty.
- Provides traceable investigation outputs.

### 04. Proactive Workflow Monitoring

A monitoring system that evaluates incoming matter events and identifies changes that may require attention.

- Processes incoming events and detects relevant changes.
- Analyses their impact on existing matter information.
- Identifies potentially stale facts and dependencies.
- Generates proposed workflow actions.
- Applies approval checks before protected actions.
- Prevents duplicate commits through idempotency checks.
- Maintains event and recovery records.

### 05. Evaluation and Self-Optimisation

An evaluation workspace for comparing system behaviour and measuring improvements.

- Compares baseline and proposed agent implementations.
- Evaluates multiple scoring approaches.
- Tracks accuracy, execution calls, and latency.
- Supports ablation and regression experiments.
- Compares prompt versions.
- Applies prompt optimisation with regression checks and rollback.

---

## Architecture

VAIDH follows a modular architecture with a FastAPI application layer, agent orchestration, specialised system components, and persistent storage.

```text
                    VAIDH WEB APPLICATION
                            |
                     FastAPI Backend
                       server.py
                            |
             +--------------+--------------+
             |              |              |
       Agent Control    Memory Explorer   Research Lab
             |              |              |
       Core Agent       Memory Store     Investigator
             |              |              |
       Resource &       SQLite Storage   Legal RAG
       Tool Selection       |              |
             |         Facts, Versions,   Retrieval,
       Sandbox Tools      Provenance      Evidence
             |
       Execution Trace
             |
       +-----+------------------+
       |                        |
 Workflow Monitor          Evaluation Engine
       |                        |
 Event Detection          Benchmark Scoring
 Impact Analysis          Prompt Optimisation
 Approval Gates           Regression Checks
       |                        |
       +-----------+------------+
                   |
             Audit Records
```

### Core Components

| Component | Responsibility |
|---|---|
| `server.py` | FastAPI application and API routes |
| `agent.py` | Proposed agent entry point |
| `baseline.py` | Baseline implementation |
| `agent/core_agent.py` | Agent execution and orchestration |
| `agent/sandbox.py` | Permission-checked tool execution |
| `agent/memory_store.py` | Persistent matter memory |
| `agent/db.py` | SQLite database operations |
| `agent/investigator.py` | RAG-based legal investigation |
| `agent/proactive_monitor.py` | Event monitoring and workflow handling |
| `agent/evaluator.py` | Evaluation and prompt optimisation |

---

## Technology Stack

| Area | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| AI Integration | OpenAI API, deterministic offline stub |
| Agent Architecture | Custom agent loop, tool orchestration |
| Retrieval | RAG, embeddings, vector-based retrieval |
| Memory | Persistent storage, provenance, versioning |
| Evaluation | Benchmark checker, evaluator strategies |
| Deployment | Render |
| Version Control | Git, GitHub |

---

## Evaluation

VAIDH was evaluated using the supplied benchmark cases and the official checker.

The following results are from recorded offline runs using the deterministic stub model.

### Benchmark Comparison

| Metric | Proposed | Baseline |
|---|---:|---:|
| Cases passed | 12/12 | 9/12 |
| Repeat trials (C10, C12) | 6/6 | 6/6 |
| Total model calls | 51 | 50 |
| Mean time per case | 0.23 s | 0.21 s |

### Baseline Failure Analysis

The baseline implementation failed on the following cases:

- C01: Missed a rescheduled date.
- C03: Failed to retain information across sessions.
- C09: Executed an outdated approval.

### Evaluator Results

| Evaluator | Proposed | Baseline |
|---|---:|---:|
| Final outcome | 1.00 | 0.92 |
| Fact match | 1.00 | 0.75 |
| Trace audit | 1.00 | 1.00 |
| Holistic | 1.00 | 0.92 |

### Dataset Verification

The supplied dataset verification reported:

- 230 judgment records.
- 8 independent annotation units.
- 230 documents and 3,262 chunks per retrieval profile.
- 1,024-dimensional saved embeddings.
- 12 common benchmark cases.
- 3 research questions.
- 16 story events.

All figures above refer to the recorded benchmark and dataset verification outputs, not results from a live production deployment.

---

## Getting Started

### Prerequisites

- Python 3.10 or later, subject to the dependencies in `requirements.txt`.
- Git.
- The supplied VAIDH dataset.
- An OpenAI API key if you want to use the real model integration.

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd VAIDH-Agentic-Legal-Intelligence
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create your local environment file:

```bash
copy .env.example .env
```

Add your API key if using the real LLM integration:

```env
OPENAI_API_KEY=your_api_key_here
```

Do not commit your `.env` file or expose API credentials.

### 4. Configure the Dataset

VAIDH uses the supplied legal dataset. The application uses its configured default dataset location, or you can specify a custom path:

```bash
set VAIDH_DATA=C:\path\to\VAIDH_Agentic_AI_Data_230
```

### 5. Start the Application

```bash
python server.py
```

Open:

```text
http://127.0.0.1:8502
```

The demo login accepts any username and passphrase. This is a demonstration access flow, not production authentication.

---

## Benchmark Reproduction

The benchmark results can be reproduced using the supplied checker and dataset.

Run the proposed and baseline implementations:

```bash
python <dataset>\common\check.py --cases <dataset>\common\cases.json --expected <dataset>\common\expected.json --output results\baseline_checker.json --agent python baseline.py
```

```bash
python <dataset>\common\check.py --cases <dataset>\common\cases.json --expected <dataset>\common\expected.json --output results\proposed_checker.json --agent python agent.py
```

Run repeated trials:

```bash
python <dataset>\common\check.py --cases <dataset>\common\cases.json --expected <dataset>\common\expected.json --only C10 C12 --repeat 3 --output results\baseline3.json --agent python baseline.py
```

```bash
python <dataset>\common\check.py --cases <dataset>\common\cases.json --expected <dataset>\common\expected.json --only C10 C12 --repeat 3 --output results\proposed3.json --agent python agent.py
```

Verify the dataset:

```bash
python <dataset>\verify_data.py
```

---

## Design and Integrity Considerations

VAIDH includes several safeguards to keep evaluation and system behaviour separate.

1. Evaluation-only expected answers are accessed by the server-side evaluation scorer, not by the agent, retrieval tools, memory system, or prompt optimiser.
2. Agent execution is based on the available matter documents, memory, tools, approvals, and generated artifacts rather than per-case answer branches.
3. Matter, organisation, and visibility restrictions are applied through sandbox tool checks.
4. Evaluation metrics are derived from recorded checker artifacts and database records.
5. Pending experiments are represented as pending rather than being assigned fabricated scores.
6. Without an API key, the application uses a clearly labelled deterministic offline stub. Real model usage requires configuring the API key.

---

## Current Limitations

VAIDH is an experimental project and is not presented as a production-ready legal service.

- The demo login does not provide real API-level authentication.
- Live model usage requires an API key.
- Real-model latency and cost measurements are not represented by the offline benchmark.
- Calendar and deadline integrations are currently limited to sandbox workflow state.
- Persistent deployment storage must be configured separately where database durability is required.

---

## Project Structure

```text
VAIDH/
│
├── agent/
│   ├── core_agent.py
│   ├── sandbox.py
│   ├── memory_store.py
│   ├── db.py
│   ├── investigator.py
│   ├── proactive_monitor.py
│   └── evaluator.py
│
├── ui/
│   └── index.html
│
├── results/
│   ├── baseline_checker.json
│   ├── proposed_checker.json
│   └── results.csv
│
├── server.py
├── agent.py
├── baseline.py
├── requirements.txt
├── .env.example
└── README.md
```

The structure above highlights the main application components. Additional dataset, configuration, and supporting files are maintained in the repository as required.

---

## Demo

Explore the deployed application:

**[Open VAIDH Live Demo](https://vaidh-agentic-legal-intelligence.onrender.com/)**

The application is hosted on Render. Its free hosting tier may introduce a wake-up delay after periods of inactivity.

---

## Acknowledgements

Developed as part of the IIT Kanpur Agentic AI Developer Internship Assignment.

**VAIDH | Agentic Legal Intelligence Platform**
