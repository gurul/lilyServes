"""SQLite persistence for lily.memory.

FTS5 provides lexical (BM25) retrieval with an automatic LIKE fallback when
the SQLite build lacks FTS5. Embeddings live in a float32 BLOB column and are
mirrored in an in-process VectorIndex, so cosine search never touches the disk.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import time

import numpy as np

from lily.memory.database import SqliteDB
from lily.memory.lifecycle import EPISODE_TTL_IMPORTANCE_FLOOR
from lily.memory.models import Memory, MemoryType
from lily.memory.operational import redact
from lily.memory.vector_index import VectorIndex, unit

log = logging.getLogger("lily.memory.store")

# Saturation constant for absolute BM25 normalization: score = raw / (raw + K).
# Absolute (not min-max) so a single strong hit scores high and scores are
# comparable across queries.
BM25_K = 2.0

# FTS5 'secure-delete' first shipped in SQLite 3.42.0; older builds reject it.
# https://www.sqlite.org/fts5.html (6.13): "if the 'secure-delete' option is
# set to 1, then full-text entries are actually removed from the database
# when existing FTS5 table rows are updated or deleted."
FTS5_SECURE_DELETE_MIN = (3, 42, 0)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id           TEXT PRIMARY KEY,
    memory_type  TEXT NOT NULL,
    content      TEXT NOT NULL,
    entities     TEXT DEFAULT '[]',
    topics       TEXT DEFAULT '[]',
    importance   REAL DEFAULT 0.5,
    confidence   REAL DEFAULT 0.8,
    caller       TEXT DEFAULT '',
    call_sid     TEXT DEFAULT '',
    created_at   REAL,
    last_recalled REAL DEFAULT 0,
    recall_count INTEGER DEFAULT 0,
    embedding    BLOB,
    status       TEXT DEFAULT 'active',
    superseded_by TEXT DEFAULT '',
    expires_at   REAL DEFAULT 0,
    source_count INTEGER DEFAULT 1,
    updated_at   REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_caller ON memories(caller);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
"""

# Lifecycle columns arrived after the first release; existing DBs are
# upgraded in place (SQLite backfills the constant defaults).
_MIGRATIONS = (
    ("status", "ALTER TABLE memories ADD COLUMN status TEXT DEFAULT 'active'"),
    ("superseded_by", "ALTER TABLE memories ADD COLUMN superseded_by TEXT DEFAULT ''"),
    ("expires_at", "ALTER TABLE memories ADD COLUMN expires_at REAL DEFAULT 0"),
    ("source_count", "ALTER TABLE memories ADD COLUMN source_count INTEGER DEFAULT 1"),
    ("updated_at", "ALTER TABLE memories ADD COLUMN updated_at REAL DEFAULT 0"),
)

_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content, entities, topics,
    content='memories', content_rowid='rowid'
);
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, entities, topics)
    VALUES (new.rowid, new.content, new.entities, new.topics);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, entities, topics)
    VALUES ('delete', old.rowid, old.content, old.entities, old.topics);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF content, entities, topics ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, entities, topics)
    VALUES ('delete', old.rowid, old.content, old.entities, old.topics);
    INSERT INTO memories_fts(rowid, content, entities, topics)
    VALUES (new.rowid, new.content, new.entities, new.topics);
END;
"""


class MemoryDB(SqliteDB):
    def __init__(self, data_dir: str) -> None:
        super().__init__(data_dir, "lily_memory.db")
        self.fts_enabled = False
        self.index = VectorIndex()

    # ----- lifecycle ---------------------------------------------------------

    def _setup(self, conn: sqlite3.Connection) -> None:
        conn.executescript(_SCHEMA)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)")}
        for col, ddl in _MIGRATIONS:
            if col not in cols:
                conn.execute(ddl)
                if col == "expires_at":
                    # One-shot backfill: pre-upgrade commitments would otherwise
                    # never expire and clutter the profile card forever.
                    conn.execute(
                        "UPDATE memories SET expires_at = created_at + 1209600.0 "
                        "WHERE memory_type = 'commitment'"
                    )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_caller_type ON memories(caller, memory_type)"
        )
        conn.commit()
        # Missing triggers mean the previous session ran without FTS — its
        # writes bypassed the index, so a rebuild is owed regardless of what
        # the row counts happen to say (updates/deletes can equalize them).
        had_triggers = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'trigger' AND name = 'memories_ai'"
        ).fetchone() is not None
        try:
            conn.executescript(_FTS_SCHEMA)
            self.fts_enabled = True
            self._enable_fts_secure_delete(conn)
            missing = conn.execute(
                "SELECT (SELECT count(*) FROM memories) - (SELECT count(*) FROM memories_fts)"
            ).fetchone()[0]
            if missing or not had_triggers:
                conn.execute("INSERT INTO memories_fts(memories_fts) VALUES ('rebuild')")
                conn.commit()
                log.info("rebuilt FTS index (%d rows were unindexed)", missing)
        except sqlite3.OperationalError as e:
            log.warning("FTS5 unavailable (%s) — lexical search degrades to LIKE", e)
            self.fts_enabled = False
            # The content triggers reference memories_fts; without FTS5 they
            # would break every write, so drop them (plain DDL, no fts needed).
            for trigger in ("memories_ai", "memories_ad", "memories_au"):
                conn.execute(f"DROP TRIGGER IF EXISTS {trigger}")
            conn.commit()
        self._load_vectors(conn)

    @staticmethod
    def _enable_fts_secure_delete(conn: sqlite3.Connection) -> None:
        """Make FTS5 drop index entries on delete instead of leaving
        delete-keys that keep the old tokens readable until a merge. The
        option is persistent; it needs SQLite >= 3.42.0, and once used, older
        FTS5 builds cannot read the table without a 'rebuild'."""
        if sqlite3.sqlite_version_info < FTS5_SECURE_DELETE_MIN:
            log.warning(
                "SQLite %s < 3.42.0: FTS5 secure-delete unavailable; forgotten "
                "tokens may persist in the FTS index until a merge",
                sqlite3.sqlite_version,
            )
            return
        try:
            conn.execute(
                "INSERT INTO memories_fts(memories_fts, rank) VALUES ('secure-delete', 1)"
            )
            conn.commit()
        except sqlite3.OperationalError as e:
            log.warning("FTS5 secure-delete not enabled (%s)", e)

    def _load_vectors(self, conn: sqlite3.Connection) -> None:
        self.index = VectorIndex()
        bad = []
        for row in conn.execute(
            "SELECT id, caller, memory_type, embedding FROM memories "
            "WHERE embedding IS NOT NULL AND status = 'active'"
        ):
            blob = row["embedding"]
            vec = None
            if isinstance(blob, bytes) and blob and len(blob) % 4 == 0:
                vec = unit(np.frombuffer(blob, dtype=np.float32))
            if vec is None or not self.index.put(row["id"], row["caller"], row["memory_type"], vec):
                bad.append((row["id"],))
        if bad:
            # NULL the unreadable blobs so the rows lazily re-embed instead of
            # poisoning every future load.
            conn.executemany("UPDATE memories SET embedding = NULL WHERE id = ?", bad)
            conn.commit()
            log.warning("dropped %d unreadable embeddings; they will re-embed", len(bad))
        log.info("loaded %d memory vectors", len(self.index))

    async def open(self) -> None:
        await super().open()
        log.info("lily.memory open at %s (fts=%s)", self._path, self.fts_enabled)

    def _index_put(self, memory_id: str, caller: str, memory_type: str, vec: np.ndarray) -> None:
        if not self.index.put(memory_id, caller, memory_type, vec):
            log.warning("embedding dim %d differs from the index — stored to DB only", len(vec))

    # ----- writes ------------------------------------------------------------

    async def insert(self, memory: Memory) -> None:
        def w(conn: sqlite3.Connection):
            conn.execute(
                "INSERT INTO memories (id, memory_type, content, entities, topics, "
                "importance, confidence, caller, call_sid, created_at, last_recalled, "
                "recall_count, status, superseded_by, expires_at, source_count, "
                "updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                memory.to_row(),
            )
            conn.commit()

        await self._run(w)

    async def set_embedding(self, memory_id: str, vector: list[float]) -> None:
        blob = np.asarray(vector, dtype=np.float32).tobytes()

        def w(conn: sqlite3.Connection):
            cur = conn.execute(
                "UPDATE memories SET embedding = ? WHERE id = ?", (blob, memory_id)
            )
            conn.commit()
            if not cur.rowcount:
                return None
            return conn.execute(
                "SELECT caller, memory_type, status FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()

        vec = unit(vector)
        # DB write and index mutation share one critical section so a
        # concurrent delete() can never leave a ghost vector in RAM.
        async with self._lock:
            row = await self._run_locked(w)
            if row is None or vec is None:
                return  # memory deleted before the embedding landed, or degenerate
            if row["status"] != "active":
                return  # retired mid-flight: blob kept, but no ghost index row
            self._index_put(memory_id, row["caller"], row["memory_type"], vec)

    async def delete(self, memory_id: str) -> bool:
        def w(conn: sqlite3.Connection):
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
            return cur.rowcount > 0

        async with self._lock:
            deleted = await self._run_locked(w)
            if deleted:
                self.index.remove(memory_id)
        return deleted

    async def mark_recalled(self, memory_ids: list[str], ts: float) -> None:
        if not memory_ids:
            return

        def w(conn: sqlite3.Connection):
            conn.executemany(
                "UPDATE memories SET last_recalled = ?, recall_count = recall_count + 1 "
                "WHERE id = ?",
                [(ts, mid) for mid in memory_ids],
            )
            conn.commit()

        await self._run(w)

    # ----- reads -------------------------------------------------------------

    async def get(self, memory_id: str) -> Memory | None:
        def q(conn: sqlite3.Connection):
            return conn.execute(
                "SELECT * FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()

        row = await self._run(q)
        return Memory.from_row(row) if row else None

    async def get_many(self, memory_ids: list[str]) -> dict[str, Memory]:
        if not memory_ids:
            return {}

        def q(conn: sqlite3.Connection):
            marks = ",".join("?" * len(memory_ids))
            return conn.execute(
                f"SELECT * FROM memories WHERE id IN ({marks})", memory_ids
            ).fetchall()

        rows = await self._run(q)
        return {row["id"]: Memory.from_row(row) for row in rows}

    async def recent(
        self,
        limit: int = 50,
        memory_type: str = "",
        caller: str = "",
        include_inactive: bool = False,
    ) -> list[Memory]:
        def q(conn: sqlite3.Connection):
            sql = "SELECT * FROM memories"
            clauses, params = [], []
            if not include_inactive:
                clauses.append("status = 'active'")
            if memory_type:
                clauses.append("memory_type = ?")
                params.append(memory_type)
            if caller:
                clauses.append("caller = ?")
                params.append(caller)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)
            return conn.execute(sql, params).fetchall()

        rows = await self._run(q)
        return [Memory.from_row(row) for row in rows]

    async def count(self) -> int:
        def q(conn: sqlite3.Connection):
            return conn.execute("SELECT COUNT(*) AS n FROM memories").fetchone()["n"]

        return await self._run(q)

    async def missing_embedding_ids(self, limit: int = 50, after: str = "") -> list[str]:
        """Rows written while the embedder was down — candidates for healing.
        Ordered by id; pass the last id seen as `after` to page through."""
        def q(conn: sqlite3.Connection):
            return [
                r["id"] for r in conn.execute(
                    "SELECT id FROM memories WHERE embedding IS NULL "
                    "AND status = 'active' AND id > ? ORDER BY id LIMIT ?",
                    (after, limit),
                ).fetchall()
            ]

        return await self._run(q)

    # ----- lexical search ----------------------------------------------------

    @staticmethod
    def _terms(query: str) -> list[str]:
        """Word tokens of a query, lower-cased. Punctuation is dropped so
        "pharmacy?" matches like "pharmacy" in both FTS and coverage."""
        return [t.lower() for t in re.findall(r"\w+", query)]

    @classmethod
    def _fts_quote(cls, query: str) -> str:
        """Quote each term so user text can't hit FTS5 query syntax."""
        return " OR ".join(f'"{t}"' for t in cls._terms(query))

    @staticmethod
    def _scope_clause(caller: str, memory_types: list[str] | None) -> tuple[str, list]:
        """SQL predicate limiting rows to a caller scope and/or memory types.

        Unattributed memories (caller='') are visible in every caller scope.
        """
        sql, params = "", []
        if caller:
            sql += " AND (m.caller = '' OR m.caller = ?)"
            params.append(caller)
        if memory_types:
            sql += f" AND m.memory_type IN ({','.join('?' * len(memory_types))})"
            params.extend(memory_types)
        return sql, params

    async def lexical_search(
        self,
        query: str,
        limit: int = 25,
        caller: str = "",
        memory_types: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return (memory_id, lexical_score 0..1) — best match first."""
        if not query.strip():
            return []
        scope_sql, scope_params = self._scope_clause(caller, memory_types)

        if self.fts_enabled:
            match = self._fts_quote(query)
            if not match:
                return []

            def q(conn: sqlite3.Connection):
                return conn.execute(
                    "SELECT m.id, m.content, m.entities, m.topics, "
                    # Column weights: a hit on entities (who) beats topics
                    # (what kind) beats content prose.
                    "bm25(memories_fts, 1.0, 3.0, 2.0) AS rank "
                    "FROM memories_fts JOIN memories m ON m.rowid = memories_fts.rowid "
                    f"WHERE memories_fts MATCH ? AND m.status = 'active'{scope_sql} "
                    "ORDER BY rank LIMIT ?",
                    [match, *scope_params, limit],
                ).fetchall()

            try:
                rows = await self._run(q)
            except sqlite3.OperationalError as e:
                log.warning("FTS query failed (%s)", e)
                return []
            # Absolute scoring, comparable across queries and corpus sizes:
            # term coverage is the anchor (BM25's IDF collapses to ~0 on small
            # corpora where every doc matches), saturated bm25 adds
            # discrimination between matches at scale.
            terms = self._terms(query)
            out = []
            for row in rows:
                raw = max(0.0, -row["rank"])
                saturated = raw / (raw + BM25_K)
                haystack = " ".join(
                    (row["content"], row["entities"] or "", row["topics"] or "")
                ).lower()
                coverage = sum(1 for t in terms if t in haystack) / len(terms)
                out.append((row["id"], 0.6 * coverage + 0.4 * saturated))
            out.sort(key=lambda pair: pair[1], reverse=True)
            return out

        # LIKE fallback: fraction of query terms present.
        terms = self._terms(query)
        if not terms:
            return []

        def q_like(conn: sqlite3.Connection):
            where = " OR ".join("lower(m.content) LIKE ?" for _ in terms)
            params = ["%" + t + "%" for t in terms]
            params.extend(scope_params)
            params.append(limit * 4)
            return conn.execute(
                f"SELECT m.id, m.content FROM memories m "
                f"WHERE ({where}) AND m.status = 'active'{scope_sql} LIMIT ?",
                params,
            ).fetchall()

        rows = await self._run(q_like)
        scored = []
        for row in rows:
            content = row["content"].lower()
            hit = sum(1 for t in terms if t in content) / len(terms)
            if hit > 0:
                scored.append((row["id"], hit))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    # ----- semantic search ---------------------------------------------------

    async def vector_search(
        self,
        query_vec: list[float],
        limit: int = 25,
        caller: str = "",
        memory_types: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return (memory_id, raw cosine -1..1) — best match first."""
        vec = unit(query_vec)
        if vec is None:
            return []
        async with self._lock:
            return self.index.search(vec, limit, caller, memory_types)

    async def get_vectors(self, memory_ids: list[str]) -> dict[str, np.ndarray]:
        """Unit vectors for the given ids (missing/vectorless ids omitted)."""
        async with self._lock:
            return self.index.get(memory_ids)

    # ----- lifecycle ---------------------------------------------------------

    async def set_status(self, memory_id: str, status: str, superseded_by: str = "") -> bool:
        """Retire (or reactivate) a memory. Non-active rows leave the search
        index but keep their embedding, so a reactivated row is searchable
        again after the next open() without a re-embed."""
        now = time.time()

        def w(conn: sqlite3.Connection):
            if superseded_by:
                # Never retire a fact in favor of a row that is gone or was
                # retired itself while maintenance ran: that could leave no
                # active copy of the fact at all.
                exists = conn.execute(
                    "SELECT 1 FROM memories WHERE id = ? AND status = 'active'", (superseded_by,)
                ).fetchone()
                if exists is None:
                    return False
            cur = conn.execute(
                "UPDATE memories SET status = ?, superseded_by = ?, updated_at = ? "
                "WHERE id = ?",
                (status, superseded_by, now, memory_id),
            )
            conn.commit()
            return cur.rowcount > 0

        async with self._lock:
            changed = await self._run_locked(w)
            if changed and status != "active":
                self.index.remove(memory_id)
        return changed

    async def similarity_to(self, memory_ids: list[str], vector: list[float]) -> dict[str, float]:
        """Cosine of `vector` against just the given ids' index rows."""
        vec = unit(vector)
        if vec is None:
            return {}
        rows = await self.get_vectors(memory_ids)
        return {mid: float(row @ vec) for mid, row in rows.items() if row.shape == vec.shape}

    async def merge_into(self, old_id: str, memory, now: float,
                         vector: list[float] | None = None) -> bool:
        """Atomically absorb the (newer) `memory` row into `old_id`: reinforce
        the old row and delete the new one in a single commit. Both rows are
        re-checked inside the critical section, so a concurrent forget() can
        never have its content resurrected by a half-done merge.
        When the survivor adopts the newer content, `vector` (the newer
        content's embedding) becomes the survivor's embedding; without one,
        the embedding is NULLed and the open() healer re-embeds it.
        Returns False (no writes) when either row is gone or retired."""
        vec = unit(vector) if vector is not None else None
        blob = np.asarray(vector, dtype=np.float32).tobytes() if vec is not None else None

        def w(conn: sqlite3.Connection):
            old = conn.execute(
                "SELECT content, importance, confidence, entities, topics, caller, "
                "memory_type, expires_at FROM memories WHERE id = ? AND status = 'active'", (old_id,)
            ).fetchone()
            new = conn.execute(
                "SELECT 1 FROM memories WHERE id = ? AND status = 'active'", (memory.id,)
            ).fetchone()
            if old is None or new is None:
                return False, False, None
            adopt = len(memory.content) > len(old["content"])
            # Redact the union: rows written before entity/topic redaction
            # existed are scrubbed the first time they are merged.
            merged_entities = list(dict.fromkeys(redact(e) for e in (
                json.loads(old["entities"] or "[]") + memory.entities)))
            merged_topics = list(dict.fromkeys(redact(t) for t in (
                json.loads(old["topics"] or "[]") + memory.topics)))
            # The newer row is deleted below, so its later expiry must survive
            # in the merged one. 0 means "never" and wins over any date.
            expiries = (old["expires_at"] or 0.0, memory.expires_at)
            expires_at = max(expiries) if all(expiries) else 0.0
            importance = min(1.0, max(old["importance"], memory.importance) + 0.05)
            if (
                old["memory_type"] == MemoryType.EPISODE
                and max(old["importance"], memory.importance) < EPISODE_TTL_IMPORTANCE_FLOOR <= importance
            ):
                expires_at = 0.0  # reinforced past the fade-out line: now kept
            conn.execute(
                "UPDATE memories SET content = ?, importance = ?, confidence = ?, "
                "entities = ?, topics = ?, expires_at = ?, source_count = source_count + 1, "
                # Adopted content invalidates the old embedding: take the new
                # text's vector, or NULL so the open() healer re-embeds it.
                "updated_at = ?, embedding = CASE WHEN ? THEN ? ELSE embedding END "
                "WHERE id = ?",
                (
                    memory.content if adopt else old["content"],
                    importance,
                    max(old["confidence"], memory.confidence),
                    json.dumps(merged_entities),
                    json.dumps(merged_topics),
                    expires_at,
                    now,
                    1 if adopt else 0,
                    blob,
                    old_id,
                ),
            )
            conn.execute("DELETE FROM memories WHERE id = ?", (memory.id,))
            conn.commit()
            return True, adopt, (old["caller"], old["memory_type"])

        async with self._lock:
            merged, adopted, owner = await self._run_locked(w)
            if merged:
                self.index.remove(memory.id)
                if adopted:
                    if vec is not None:
                        self._index_put(old_id, owner[0], owner[1], vec)
                    else:
                        self.index.remove(old_id)
        return merged

    async def expire_due(self, now: float) -> list[str]:
        """Flip past-due active memories to 'expired' and evict their vectors."""
        def w(conn: sqlite3.Connection):
            ids = [
                r["id"] for r in conn.execute(
                    "SELECT id FROM memories WHERE status = 'active' "
                    "AND expires_at > 0 AND expires_at <= ?", (now,)
                ).fetchall()
            ]
            if ids:
                conn.executemany(
                    "UPDATE memories SET status = 'expired', updated_at = ? WHERE id = ?",
                    [(now, mid) for mid in ids],
                )
                conn.commit()
            return ids

        async with self._lock:
            expired = await self._run_locked(w)
            for mid in expired:
                self.index.remove(mid)
        return expired

    async def purge_dead(self, cutoff: float) -> int:
        """Hard-delete long-retired rows — retired means eventually gone from
        disk. SAFETY rows are exempt: scam history is the product."""
        def w(conn: sqlite3.Connection):
            cur = conn.execute(
                "DELETE FROM memories WHERE status IN ('expired','superseded') "
                "AND updated_at < ? AND memory_type != 'safety'", (cutoff,)
            )
            conn.commit()
            return cur.rowcount

        return await self._run(w)

    async def profile_rows(self, caller: str, now: float) -> dict:
        """One round-trip powering the caller profile card: stable facts, open
        commitments, recent history, safety record. Pure indexed SQL."""
        def q(conn: sqlite3.Connection):
            facts = conn.execute(
                "SELECT * FROM memories WHERE status = 'active' "
                "AND memory_type IN ('person','preference') "
                "AND (caller = ? OR caller = '') "
                "ORDER BY importance DESC, created_at DESC LIMIT 8",
                (caller,),
            ).fetchall()
            commitments = conn.execute(
                "SELECT * FROM memories WHERE status = 'active' "
                "AND memory_type = 'commitment' "
                "AND (caller = ? OR caller = '') "
                "AND (expires_at = 0 OR expires_at > ?) "
                "ORDER BY CASE WHEN expires_at = 0 THEN 1 ELSE 0 END, "
                "expires_at ASC LIMIT 5",
                (caller, now),
            ).fetchall()
            recent = conn.execute(
                "SELECT * FROM memories WHERE status = 'active' "
                "AND memory_type IN ('episode','win') AND caller = ? "
                "ORDER BY created_at DESC LIMIT 3",
                (caller,),
            ).fetchall()
            safety = conn.execute(
                "SELECT * FROM memories WHERE memory_type = 'safety' AND caller = ? "
                "ORDER BY created_at DESC",
                (caller,),
            ).fetchall()
            return facts, commitments, recent, safety

        facts, commitments, recent, safety = await self._run(q)
        return {
            "facts": [Memory.from_row(r) for r in facts],
            "commitments": [Memory.from_row(r) for r in commitments],
            "recent": [Memory.from_row(r) for r in recent],
            "safety": [Memory.from_row(r) for r in safety],
        }
