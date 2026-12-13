"""Immutable 0..N-1 point ordinal tracking for strict LAS point preservation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PointIndex:
    """Immutable wrapper around original 0..N-1 LAS point ordinals.

    Every filtering, tiling, subsampling, or model-inference stage must carry
    original point ordinals via PointIndex so results map back 1-to-1 to the
    immutable source LAS record order.
    """

    _ordinals: np.ndarray
    total_count: int

    def __post_init__(self) -> None:
        arr = np.asarray(self._ordinals, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"PointIndex ordinals must be 1-D, got shape {arr.shape}.")
        if self.total_count < 0:
            raise ValueError(f"total_count must be >= 0, got {self.total_count}.")
        if arr.size > 0:
            if int(arr.min()) < 0 or int(arr.max()) >= self.total_count:
                raise ValueError(
                    f"Ordinals out of bounds for total_count={self.total_count}: "
                    f"min={int(arr.min())}, max={int(arr.max())}."
                )
        # Copy into a dedicated read-only buffer so external callers cannot mutate it.
        ro = np.array(arr, dtype=np.int64, copy=True)
        ro.setflags(write=False)
        object.__setattr__(self, "_ordinals", ro)

    @classmethod
    def from_count(cls, count: int) -> PointIndex:
        """Create a full identity PointIndex covering 0..count-1."""
        if count < 0:
            raise ValueError(f"count must be >= 0, got {count}.")
        return cls(_ordinals=np.arange(count, dtype=np.int64), total_count=int(count))

    @classmethod
    def from_array(
        cls,
        ordinals: np.ndarray | list[int],
        total_count: int | None = None,
    ) -> PointIndex:
        """Create a PointIndex from an explicit array of source ordinals."""
        arr = np.asarray(ordinals, dtype=np.int64)
        if total_count is None:
            total_count = int(arr.max()) + 1 if arr.size > 0 else 0
        return cls(_ordinals=arr, total_count=int(total_count))

    @property
    def ordinals(self) -> np.ndarray:
        """Read-only int64 array of original LAS point ordinals."""
        return self._ordinals

    def __len__(self) -> int:
        return int(self._ordinals.shape[0])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PointIndex):
            return NotImplemented
        return (
            self.total_count == other.total_count
            and np.array_equal(self._ordinals, other._ordinals)
        )

    def subset(self, selector: np.ndarray | slice | list[int]) -> PointIndex:
        """Return a new PointIndex for a boolean mask, slice, or integer index selection."""
        sel = np.asarray(selector) if not isinstance(selector, slice) else selector
        if isinstance(sel, np.ndarray) and sel.dtype == np.bool_:
            if sel.ndim != 1 or sel.shape[0] != len(self):
                raise ValueError(
                    f"Boolean mask length {sel.shape} does not match PointIndex length {len(self)}."
                )
        sub_ordinals = self._ordinals[sel]
        return PointIndex(_ordinals=sub_ordinals, total_count=self.total_count)

    def assert_unique(self) -> None:
        """Assert that all ordinals in this PointIndex are strictly unique."""
        unique_count = int(np.unique(self._ordinals).shape[0])
        if unique_count != len(self):
            raise AssertionError(
                f"PointIndex uniqueness violated: {len(self)} entries, {unique_count} unique."
            )

    def assert_bijection(self, expected_count: int | None = None) -> None:
        """Assert a 1-to-1 bijection onto 0..expected_count-1 (any order)."""
        target = self.total_count if expected_count is None else int(expected_count)
        if len(self) != target:
            raise AssertionError(
                f"PointIndex bijection failed: length {len(self)} != expected {target}."
            )
        self.assert_unique()
        if target > 0:
            if int(self._ordinals.min()) != 0 or int(self._ordinals.max()) != target - 1:
                raise AssertionError(
                    f"PointIndex does not cover [0, {target - 1}]: "
                    f"min={int(self._ordinals.min())}, max={int(self._ordinals.max())}."
                )

    def assert_exact_order(self, expected_count: int | None = None) -> None:
        """Assert exact identity ordering 0, 1, ..., expected_count-1."""
        target = self.total_count if expected_count is None else int(expected_count)
        self.assert_bijection(expected_count=target)
        expected = np.arange(target, dtype=np.int64)
        if not np.array_equal(self._ordinals, expected):
            raise AssertionError(
                "PointIndex ordering mismatch: ordinals are not in exact 0..N-1 order."
            )

    def inverse_permutation(self) -> np.ndarray:
        """Return index array mapping source ordinal -> position in this PointIndex.

        Requires a valid bijection onto 0..total_count-1.
        """
        self.assert_bijection()
        inv = np.empty(self.total_count, dtype=np.int64)
        inv[self._ordinals] = np.arange(self.total_count, dtype=np.int64)
        return inv

    def map_to_full(
        self,
        values: np.ndarray,
        fill_value: Any = np.nan,
        dtype: np.dtype | type | str | None = None,
    ) -> np.ndarray:
        """Scatter per-subset values back into a full-resolution array of length total_count."""
        vals = np.asarray(values)
        if vals.shape[0] != len(self):
            raise ValueError(
                f"values first dimension ({vals.shape[0]}) != PointIndex length ({len(self)})."
            )
        self.assert_unique()
        out_dtype = np.dtype(dtype) if dtype is not None else vals.dtype
        out_shape = (self.total_count,) + vals.shape[1:]
        full = np.full(out_shape, fill_value, dtype=out_dtype)
        full[self._ordinals] = vals
        return full
