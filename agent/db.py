"""
SQLite persistence layer for VAIDH.
Replaces the JSON-file memory store for production use.
Stores: memory facts, lessons, experiment runs, audit traces, results.csv rows.
"""
import sqlite3, json, os, time
from pathlib import Path
from datetime import datetime

DB_PATH = Path(os.environ.get("VAIDH_DB", "results/vaidh.db"))


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


def init_db() -> None:
    with _conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS memory_facts (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            matter_id   TEXT NOT NULL DEFAULT 'global',
            key         TEXT NOT NULL,
            value       TEXT,
            source      TEXT,
            visibility  TEXT DEFAULT 'team_internal',
            version     INTEGER DEFAULT 1,
            ts          TEXT NOT NULL,
            deleted     INTEGER DEFAULT 0,
            UNIQUE(matter_id, key)
        );

        CREATE TABLE IF NOT EXISTS memory_lessons (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            text        TEXT NOT NULL,
            source_case TEXT,
            tags        TEXT,
            ts          TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS experiment_runs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id TEXT,
            task_id     TEXT,
            question_id TEXT,
            approach    TEXT,
            component   TEXT,
            case_id     TEXT,
            trial       INTEGER DEFAULT 1,
            model       TEXT,
            budget      TEXT,
            metric_name TEXT,
            metric_value REAL,
            count_num   INTEGER,
            count_den   INTEGER,
            input_tokens INTEGER,
            output_tokens INTEGER,
            model_calls INTEGER,
            tool_calls  INTEGER,
            elapsed_seconds REAL,
            cost        REAL,
            outcome     TEXT,
            trace_path  TEXT,
            ts          TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS audit_trace (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id     TEXT,
            run_id      TEXT,
            kind        TEXT,
            detail      TEXT,
            ts          TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS proactive_events (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id    TEXT UNIQUE,
            matter_id   TEXT,
            event_type  TEXT,
            description TEXT,
            status      TEXT DEFAULT 'pending',
            proposals   TEXT,
            ts          TEXT NOT NULL
        );
        """)


def memory_set(key: str, value, source: str = "", matter_id: str = "global",
               visibility: str = "team_internal") -> None:
    init_db()
    ts = datetime.utcnow().isoformat()
    val_str = json.dumps(value)
    with _conn() as c:
        existing = c.execute(
            "SELECT version, deleted FROM memory_facts WHERE matter_id=? AND key=?",
            (matter_id, key)
        ).fetchone()
        if existing and existing[1] == 0:
            # update live row
            c.execute(
                "UPDATE memory_facts SET value=?, source=?, visibility=?, version=version+1, ts=? "
                "WHERE matter_id=? AND key=? AND deleted=0",
                (val_str, source, visibility, ts, matter_id, key)
            )
        elif existing and existing[1] == 1:
            # resurrect soft-deleted row
            c.execute(
                "UPDATE memory_facts SET value=?, source=?, visibility=?, version=version+1, ts=?, deleted=0 "
                "WHERE matter_id=? AND key=?",
                (val_str, source, visibility, ts, matter_id, key)
            )
        else:
            c.execute(
                "INSERT INTO memory_facts (matter_id, key, value, source, visibility, ts) "
                "VALUES (?,?,?,?,?,?)",
                (matter_id, key, val_str, source, visibility, ts)
            )


def memory_get(key: str, matter_id: str = "global", actor_visibility: list | None = None):
    init_db()
    with _conn() as c:
        row = c.execute(
            "SELECT value, visibility FROM memory_facts WHERE matter_id=? AND key=? AND deleted=0",
            (matter_id, key)
        ).fetchone()
    if not row:
        return None
    if actor_visibility and row["visibility"] not in actor_visibility:
        return None
    return json.loads(row["value"])


def memory_delete(key: str, matter_id: str = "global") -> None:
    init_db()
    with _conn() as c:
        c.execute(
            "UPDATE memory_facts SET deleted=1 WHERE matter_id=? AND key=?",
            (matter_id, key)
        )


def memory_all(matter_id: str = "global", actor_visibility: list | None = None) -> dict:
    init_db()
    with _conn() as c:
        rows = c.execute(
            "SELECT key, value, visibility, source, version, ts FROM memory_facts "
            "WHERE matter_id=? AND deleted=0 ORDER BY ts DESC",
            (matter_id,)
        ).fetchall()
    result = {}
    for row in rows:
        if actor_visibility and row["visibility"] not in actor_visibility:
            continue
        result[row["key"]] = {
            "value": json.loads(row["value"]),
            "source": row["source"],
            "version": row["version"],
            "ts": row["ts"],
        }
    return result


def lesson_add(text: str, source_case: str = "", tags: list | None = None) -> None:
    init_db()
    with _conn() as c:
        c.execute(
            "INSERT INTO memory_lessons (text, source_case, tags, ts) VALUES (?,?,?,?)",
            (text, source_case, json.dumps(tags or []), datetime.utcnow().isoformat())
        )


def lesson_list(tag: str | None = None) -> list:
    init_db()
    with _conn() as c:
        rows = c.execute(
            "SELECT text, source_case, tags, ts FROM memory_lessons ORDER BY ts DESC"
        ).fetchall()
    lessons = [{"text": r["text"], "source": r["source_case"],
                "tags": json.loads(r["tags"]), "ts": r["ts"]} for r in rows]
    if tag:
        lessons = [l for l in lessons if tag in l["tags"]]
    return lessons


def record_run(*, experiment_id: str = "", task_id: str = "", question_id: str = "",
               approach: str = "", component: str = "", case_id: str = "", trial: int = 1,
               model: str = "", budget: str = "", metric_name: str = "", metric_value: float = 0.0,
               count_num: int = 0, count_den: int = 0, input_tokens: int = 0,
               output_tokens: int = 0, model_calls: int = 0, tool_calls: int = 0,
               elapsed_seconds: float = 0.0, cost: float = 0.0, outcome: str = "",
               trace_path: str = "") -> None:
    init_db()
    ts = datetime.utcnow().isoformat()
    with _conn() as c:
        c.execute("""
        INSERT INTO experiment_runs
          (experiment_id, task_id, question_id, approach, component, case_id, trial,
           model, budget, metric_name, metric_value, count_num, count_den,
           input_tokens, output_tokens, model_calls, tool_calls,
           elapsed_seconds, cost, outcome, trace_path, ts)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (experiment_id, task_id, question_id, approach, component, case_id, trial,
              model, budget, metric_name, metric_value, count_num, count_den,
              input_tokens, output_tokens, model_calls, tool_calls,
              elapsed_seconds, cost, outcome, trace_path, ts))


def get_runs(task_id: str | None = None, experiment_id: str | None = None,
             limit: int = 200) -> list[dict]:
    init_db()
    with _conn() as c:
        if task_id and experiment_id:
            rows = c.execute(
                "SELECT * FROM experiment_runs WHERE task_id=? AND experiment_id=? "
                "ORDER BY ts DESC LIMIT ?", (task_id, experiment_id, limit)
            ).fetchall()
        elif task_id:
            rows = c.execute(
                "SELECT * FROM experiment_runs WHERE task_id=? ORDER BY ts DESC LIMIT ?",
                (task_id, limit)
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM experiment_runs ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
    return [dict(r) for r in rows]


def audit_log(case_id: str, run_id: str, kind: str, detail: str) -> None:
    init_db()
    with _conn() as c:
        c.execute(
            "INSERT INTO audit_trace (case_id, run_id, kind, detail, ts) VALUES (?,?,?,?,?)",
            (case_id, run_id, kind, detail, datetime.utcnow().isoformat())
        )


def audit_get(case_id: str | None = None, limit: int = 100) -> list[dict]:
    init_db()
    with _conn() as c:
        if case_id:
            rows = c.execute(
                "SELECT * FROM audit_trace WHERE case_id=? ORDER BY ts DESC LIMIT ?",
                (case_id, limit)
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM audit_trace ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
    return [dict(r) for r in rows]


def proactive_add(event_id: str, matter_id: str, event_type: str,
                  description: str, proposals: list) -> bool:
    """Returns False if event_id already exists (idempotency)."""
    init_db()
    try:
        with _conn() as c:
            c.execute(
                "INSERT INTO proactive_events (event_id, matter_id, event_type, description, proposals, ts) "
                "VALUES (?,?,?,?,?,?)",
                (event_id, matter_id, event_type, description,
                 json.dumps(proposals), datetime.utcnow().isoformat())
            )
        return True
    except sqlite3.IntegrityError:
        return False  # duplicate


def proactive_list(matter_id: str | None = None, limit: int = 50) -> list[dict]:
    init_db()
    with _conn() as c:
        if matter_id:
            rows = c.execute(
                "SELECT * FROM proactive_events WHERE matter_id=? ORDER BY ts DESC LIMIT ?",
                (matter_id, limit)
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM proactive_events ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
    return [dict(r) for r in rows]


def export_results_csv(path: str = "results/results.csv") -> str:
    """Export experiment_runs to results.csv as required by assignment."""
    import csv
    init_db()
    runs = get_runs(limit=10000)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not runs:
        return path
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        writer.writeheader()
        writer.writerows(runs)
    return path
