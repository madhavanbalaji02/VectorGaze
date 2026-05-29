"""
Analytics — SQLite session tracking, violation history, and aggregated charts.
No extra dependencies — uses stdlib sqlite3 only.
"""

import sqlite3
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

_DB_PATH = "./data/analytics.db"


def _conn():
    Path(_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(_DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init_db() -> None:
    with _conn() as c:
        c.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at   TEXT NOT NULL,
                ended_at     TEXT,
                video_id     TEXT,
                query        TEXT,
                total_frames INTEGER DEFAULT 0,
                violation_count INTEGER DEFAULT 0,
                avg_clip_score  REAL DEFAULT 0.0,
                avg_vlm_conf    REAL DEFAULT 0.0
            );
            CREATE TABLE IF NOT EXISTS violations (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id    INTEGER,
                timestamp_sec REAL,
                query         TEXT,
                clip_score    REAL,
                vlm_conf      REAL,
                reasoning     TEXT,
                video_id      TEXT,
                detected_at   TEXT DEFAULT (datetime('now')),
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );
        """)


def start_session(video_id: str, query: str) -> int:
    init_db()
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO sessions (started_at, video_id, query) VALUES (?,?,?)",
            (datetime.utcnow().isoformat(), video_id, query),
        )
        return cur.lastrowid


def end_session(session_id: int, total_frames: int, violations: List[Dict[str, Any]]) -> None:
    init_db()
    avg_clip = (
        sum(v.get("clip_score", v.get("score", 0)) for v in violations) / max(len(violations), 1)
    )
    avg_vlm = sum(v.get("confidence", 0) for v in violations) / max(len(violations), 1)

    with _conn() as c:
        c.execute(
            """UPDATE sessions SET ended_at=?, total_frames=?, violation_count=?,
               avg_clip_score=?, avg_vlm_conf=? WHERE id=?""",
            (datetime.utcnow().isoformat(), total_frames, len(violations), avg_clip, avg_vlm, session_id),
        )
        for v in violations:
            c.execute(
                """INSERT INTO violations
                   (session_id, timestamp_sec, query, clip_score, vlm_conf, reasoning, video_id)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    session_id,
                    v.get("timestamp", 0),
                    v.get("query", ""),
                    v.get("clip_score", v.get("score", 0)),
                    v.get("confidence", 0),
                    v.get("reasoning", ""),
                    v.get("video_id", ""),
                ),
            )


def get_recent_sessions(limit: int = 10) -> List[Dict]:
    init_db()
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_violations_over_time(days: int = 30) -> List[Dict]:
    init_db()
    with _conn() as c:
        rows = c.execute(
            """SELECT date(detected_at) AS day, COUNT(*) AS count,
                      AVG(clip_score) AS avg_clip, AVG(vlm_conf) AS avg_vlm
               FROM violations
               WHERE detected_at >= datetime('now', ?)
               GROUP BY date(detected_at)
               ORDER BY day ASC""",
            (f"-{days} days",),
        ).fetchall()
    return [dict(r) for r in rows]


def get_violations_by_query() -> List[Dict]:
    init_db()
    with _conn() as c:
        rows = c.execute(
            "SELECT query, COUNT(*) AS count FROM violations GROUP BY query ORDER BY count DESC"
        ).fetchall()
    return [dict(r) for r in rows]
