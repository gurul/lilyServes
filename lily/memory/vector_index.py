"""In-process cosine index over unit vectors.

Rows live in a matrix that doubles when full, so an insert is amortized O(1)
instead of a copy of the whole matrix. A removal moves the last row into the
gap. Nothing here awaits, and all calls come from the event loop, so a search
always sees a consistent index; `get` returns copies because its result
outlives the call.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("lily.memory.index")

_MIN_CAPACITY = 64


def unit(vector) -> np.ndarray | None:
    """`vector` as unit-length float32, or None when it has no direction."""
    vec = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm == 0 or not np.isfinite(norm):
        return None
    return vec / norm


class VectorIndex:
    def __init__(self) -> None:
        self.ids: list[str] = []
        self._row: dict[str, int] = {}
        # Callers and types are interned to small ints, so a scope filter is
        # an integer compare. Caller code 0 is "" (unattributed).
        self._caller_codes: dict[str, int] = {"": 0}
        self._type_codes: dict[str, int] = {}
        self._matrix: np.ndarray | None = None
        self._callers = np.empty(0, dtype=np.int32)
        self._types = np.empty(0, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, memory_id: str) -> bool:
        return memory_id in self._row

    def _reserve(self, dim: int) -> None:
        if self._matrix is None:
            capacity = _MIN_CAPACITY
        elif len(self.ids) == len(self._matrix):
            capacity = 2 * len(self._matrix)
        else:
            return
        n = len(self.ids)
        matrix = np.empty((capacity, dim), dtype=np.float32)
        callers = np.empty(capacity, dtype=np.int32)
        types = np.empty(capacity, dtype=np.int32)
        if self._matrix is not None:
            matrix[:n], callers[:n], types[:n] = self._matrix[:n], self._callers[:n], self._types[:n]
        self._matrix, self._callers, self._types = matrix, callers, types

    def put(self, memory_id: str, caller: str, memory_type: str, vec: np.ndarray) -> bool:
        """Insert or replace a unit vector. False on a dimension mismatch."""
        if self._matrix is not None and vec.shape[0] != self._matrix.shape[1]:
            return False
        row = self._row.get(memory_id)
        if row is None:
            self._reserve(vec.shape[0])
            row = self._row[memory_id] = len(self.ids)
            self.ids.append(memory_id)
            self._callers[row] = self._caller_codes.setdefault(
                caller or "", len(self._caller_codes))
            self._types[row] = self._type_codes.setdefault(memory_type, len(self._type_codes))
        self._matrix[row] = vec
        return True

    def remove(self, memory_id: str) -> None:
        row = self._row.pop(memory_id, None)
        if row is None:
            return
        last_id = self.ids.pop()
        if last_id != memory_id:
            last = len(self.ids)
            self.ids[row] = last_id
            self._row[last_id] = row
            self._matrix[row] = self._matrix[last]
            self._callers[row] = self._callers[last]
            self._types[row] = self._types[last]
        if not self.ids:
            self._matrix = None  # the next vector may have another dimension

    def get(self, memory_ids: list[str]) -> dict[str, np.ndarray]:
        """Copies of the unit vectors for the ids that are indexed."""
        return {mid: self._matrix[self._row[mid]].copy() for mid in memory_ids if mid in self._row}

    def search(
        self, vec: np.ndarray, limit: int, caller: str = "", memory_types: list[str] | None = None
    ) -> list[tuple[str, float]]:
        """(id, cosine) for the best `limit` rows in scope, best first."""
        n = len(self.ids)
        if limit <= 0 or not n or self._matrix.shape[1] != vec.shape[0]:
            return []
        # Scope before ranking, so a filtered search cannot be starved by the
        # global top-k.
        rows = None
        if caller or memory_types:
            mask = np.ones(n, dtype=bool)
            if caller:
                callers = self._callers[:n]
                mask &= (callers == 0) | (callers == self._caller_codes.get(caller, 0))
            if memory_types:
                mask &= np.isin(self._types[:n],
                                [self._type_codes.get(t, -1) for t in memory_types])
            rows = np.flatnonzero(mask)
        sims = (self._matrix[:n] if rows is None else self._matrix[rows]) @ vec
        if limit < len(sims):
            top = np.argpartition(sims, -limit)[-limit:]
            top = top[np.argsort(sims[top])[::-1]]
        else:
            top = np.argsort(sims)[::-1]
        return [(self.ids[i if rows is None else rows[i]], float(sims[i])) for i in top]
