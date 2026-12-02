"""In-process reservation primitive for a future direct-candidate coordinator.

This does not observe external GPU users or survive a process restart. The
coordinator must supply validated whole-job memory reservations, account for
other users, and own the complete candidate lifecycle before using it.
"""

import math
import sqlite3
from datetime import datetime, timezone
from threading import Lock


class DirectAdmission:
    def __init__(self, *, memory_budget_mb: float, direct_slots: int = 3):
        if isinstance(memory_budget_mb, bool) or not isinstance(memory_budget_mb, (int, float)) or not math.isfinite(memory_budget_mb) or memory_budget_mb <= 0:
            raise ValueError("memory budget must be positive and finite")
        if type(direct_slots) is not int or direct_slots < 1:
            raise ValueError("direct slots must be a positive integer")
        self._budget = memory_budget_mb
        self._slots = direct_slots
        self._active = {}
        self._lock = Lock()

    def reserve(self, job_id: str, peak_mb: float | None) -> str:
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("job id must be a nonempty string")
        if peak_mb is not None and (isinstance(peak_mb, bool) or not isinstance(peak_mb, (int, float)) or not math.isfinite(peak_mb) or peak_mb <= 0):
            raise ValueError("peak reservation must be positive and finite")
        with self._lock:
            if job_id in self._active:
                raise ValueError("job already has a direct slot")
            if len(self._active) >= self._slots:
                return "scheduler"
            if peak_mb is None or peak_mb > self._budget:
                return "memory_unverified"
            if sum(self._active.values()) + peak_mb > self._budget:
                return "memory_busy"
            self._active[job_id] = peak_mb
            return "direct"

    def release(self, job_id: str) -> None:
        with self._lock:
            del self._active[job_id]

    def snapshot(self) -> dict[str, float]:
        """Copy the reservations atomically for a coordinator's accounting."""
        with self._lock:
            return dict(self._active)


class SharedDirectAdmission:
    """Atomic cross-process reservations; stale leases require explicit recovery.

    The caller must reconcile live processes before releasing a stale lease.
    This component alone does not launch jobs or inspect external GPU users.
    """
    def __init__(self, path, *, memory_budget_mb: float, direct_slots: int = 3):
        DirectAdmission(memory_budget_mb=memory_budget_mb, direct_slots=direct_slots)
        self._path = str(path)
        with sqlite3.connect(self._path, timeout=30, isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS policy (id INTEGER PRIMARY KEY CHECK(id=1), budget REAL NOT NULL, slots INTEGER NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS reservations (job_id TEXT PRIMARY KEY, peak REAL NOT NULL, state TEXT NOT NULL DEFAULT 'reserved')")
            if "state" not in {row[1] for row in db.execute("PRAGMA table_info(reservations)")}:
                db.execute("ALTER TABLE reservations ADD COLUMN state TEXT NOT NULL DEFAULT 'reserved'")
            db.execute("CREATE TABLE IF NOT EXISTS lifecycle (sequence INTEGER PRIMARY KEY, job_id TEXT NOT NULL, event TEXT NOT NULL, created_at TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO policy VALUES (1, ?, ?)", (memory_budget_mb, direct_slots))
            if db.execute("SELECT budget, slots FROM policy WHERE id=1").fetchone() != (memory_budget_mb, direct_slots):
                raise ValueError("direct admission policy mismatch")
            db.commit()

    def reserve(self, job_id: str, peak_mb: float | None) -> str:
        # Reuse the strict input validation without relying on its local state.
        validator = DirectAdmission(memory_budget_mb=1)
        validator.reserve(job_id, peak_mb)
        with sqlite3.connect(self._path, timeout=30, isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM reservations WHERE job_id=?", (job_id,)).fetchone():
                raise ValueError("job already has a direct slot")
            if db.execute("SELECT 1 FROM lifecycle WHERE job_id=?", (job_id,)).fetchone():
                raise ValueError("job id has prior execution evidence")
            budget, slots = db.execute("SELECT budget, slots FROM policy WHERE id=1").fetchone()
            count, used = db.execute("SELECT COUNT(*), COALESCE(SUM(peak), 0) FROM reservations").fetchone()
            if count >= slots:
                return "scheduler"
            if peak_mb is None or peak_mb > budget:
                return "memory_unverified"
            if used + peak_mb > budget:
                return "memory_busy"
            db.execute("INSERT INTO reservations (job_id, peak) VALUES (?, ?)", (job_id, peak_mb))
            db.commit()
            return "direct"

    def release(self, job_id: str) -> None:
        with sqlite3.connect(self._path, timeout=30, isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM reservations WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            if row[0] != "reserved":
                raise ValueError("started jobs require a terminal event")
            if db.execute("DELETE FROM reservations WHERE job_id=?", (job_id,)).rowcount != 1:
                raise KeyError(job_id)
            db.commit()

    def mark_started(self, job_id: str) -> None:
        with sqlite3.connect(self._path, timeout=30, isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM reservations WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            if row[0] != "reserved":
                raise ValueError("job already started")
            db.execute("UPDATE reservations SET state='running' WHERE job_id=?", (job_id,))
            db.execute("INSERT INTO lifecycle (job_id,event,created_at) VALUES (?,?,?)", (job_id, "started", datetime.now(timezone.utc).isoformat()))
            db.commit()

    def mark_uncertain(self, job_id: str) -> None:
        """Retain a lease when a launch or its start evidence is ambiguous."""
        with sqlite3.connect(self._path, timeout=30, isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM reservations WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            if row[0] != "reserved":
                raise ValueError("only an unstarted reservation can become uncertain")
            db.execute("UPDATE reservations SET state='uncertain' WHERE job_id=?", (job_id,))
            db.commit()

    def finish(self, job_id: str, outcome: str) -> None:
        if outcome not in {"completed", "failed", "cancelled"}:
            raise ValueError("invalid terminal outcome")
        with sqlite3.connect(self._path, timeout=30, isolation_level=None) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM reservations WHERE job_id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            if row[0] != "running":
                raise ValueError("terminal event requires a started job")
            db.execute("INSERT INTO lifecycle (job_id,event,created_at) VALUES (?,?,?)", (job_id, outcome, datetime.now(timezone.utc).isoformat()))
            db.execute("DELETE FROM reservations WHERE job_id=?", (job_id,))
            db.commit()

    def events(self, job_id: str) -> list[tuple[str, str]]:
        with sqlite3.connect(self._path, timeout=30) as db:
            return db.execute("SELECT event,created_at FROM lifecycle WHERE job_id=? ORDER BY sequence", (job_id,)).fetchall()

    def snapshot(self) -> dict[str, float]:
        with sqlite3.connect(self._path, timeout=30) as db:
            return dict(db.execute("SELECT job_id, peak FROM reservations"))
