"""SQLite episodic memory storing past AgentForge goals, answers, and step counts."""

import sqlite3
from pathlib import Path
from typing import Any


class EpisodicMemory:
    """Lightweight SQLite store for recalling past agent runs."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                goal TEXT NOT NULL,
                answer TEXT NOT NULL,
                steps_used INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.commit()

    def save(self, goal: str, answer: str, steps_used: int) -> None:
        self._conn.execute(
            "INSERT INTO episodes (goal, answer, steps_used) VALUES (?, ?, ?)",
            (goal, answer, steps_used),
        )
        self._conn.commit()

    def clear(self) -> None:
        self._conn.execute("DELETE FROM episodes")
        self._conn.commit()

    def recent(self, limit: int = 5) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT id, goal, answer, steps_used, created_at FROM episodes "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "id": r[0],
                "goal": r[1],
                "answer": r[2],
                "steps_used": r[3],
                "created_at": r[4],
            }
            for r in rows
        ]
