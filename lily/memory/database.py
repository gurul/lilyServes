"""Shared async SQLite plumbing for the two memory databases.

One connection per file, WAL mode, and every operation on a worker thread
behind one asyncio lock, so the event loop never waits on disk.
"""
from __future__ import annotations

import asyncio
import os
import sqlite3
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class SqliteDB:
    def __init__(self, data_dir: str, filename: str) -> None:
        os.makedirs(data_dir, exist_ok=True)
        self._path = os.path.join(data_dir, filename)
        self._lock = asyncio.Lock()
        self._conn: sqlite3.Connection | None = None
        self._closed = False

    def _setup(self, conn: sqlite3.Connection) -> None:
        """Create or migrate the schema. Runs once, on the worker thread."""
        raise NotImplementedError

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        # A deleted or scrubbed row must not stay readable in a free page.
        # https://www.sqlite.org/pragma.html#pragma_secure_delete: "When
        # secure_delete is on, SQLite overwrites deleted content with zeros."
        conn.execute("PRAGMA secure_delete=ON")
        conn.row_factory = sqlite3.Row
        self._setup(conn)
        return conn

    async def open(self) -> None:
        self._conn = await asyncio.to_thread(self._connect)

    async def close(self) -> None:
        # Take the lock so no query can be mid-flight on the connection.
        async with self._lock:
            if self._conn is not None:
                await asyncio.to_thread(self._conn.close)
                self._conn = None
            self._closed = True

    async def _run_locked(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Run `fn` on the worker thread. Caller holds _lock."""
        if self._closed or self._conn is None:
            raise RuntimeError("memory store closed")
        return await asyncio.to_thread(fn, self._conn)

    async def _run(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Serialize DB work onto a thread, one operation at a time."""
        async with self._lock:
            return await self._run_locked(fn)
