"""Layer 2: Generic Anti-Cheat Causal Delay Guard (`CausalDelayGuard`).

Domain-agnostic FIFO delay wrapper enforcing `delay_frames >= 9`, zero future leak,
and complete buffer re-initialization on `reset()`.
"""

from __future__ import annotations

from collections import deque
from typing import Generic, TypeVar

T = TypeVar("T")


class CausalDelayGuard(Generic[T]):
    """Generic FIFO delay buffer enforcing strict `delay_frames >= 9` causal isolation."""

    def __init__(self, delay_frames: int = 10) -> None:
        d = int(delay_frames)
        if d < 9:
            raise ValueError(f"Anti-cheat invariant: delay_frames must be >= 9, got {d}")
        self.delay_frames = d
        self._queue: deque[tuple[int, T]] = deque(maxlen=self.delay_frames + 1)

    def reset(self, initial_snapshot: T, initial_frame: int = 0) -> None:
        """Fill the entire delay queue with the frame-0 snapshot (zero residue from prior episodes)."""
        f0 = int(initial_frame)
        self._queue = deque(
            [(f0, initial_snapshot)] * (self.delay_frames + 1),
            maxlen=self.delay_frames + 1,
        )

    def push(self, frame: int, snapshot: T) -> None:
        """Append a newly finalized snapshot for `frame`."""
        self._queue.append((int(frame), snapshot))

    def peek(self, current_frame: int) -> tuple[int, T]:
        """Return `(observed_frame, snapshot)` guaranteed to satisfy `observed_frame <= max(0, current_frame - delay_frames)`."""
        if not self._queue:
            raise RuntimeError("CausalDelayGuard.peek() called before reset()")
        obs_frame, snap = self._queue[0]
        cf = int(current_frame)
        if cf >= self.delay_frames:
            if obs_frame > cf - self.delay_frames:
                raise ValueError(
                    f"Causal leak detected: observed_frame={obs_frame} > "
                    f"current_frame - delay_frames ({cf - self.delay_frames})"
                )
        elif obs_frame != 0:
            raise ValueError(
                f"Startup causal leak: for current_frame={cf} < delay_frames={self.delay_frames}, "
                f"observed_frame must be 0, got {obs_frame}"
            )
        return obs_frame, snap

    def __len__(self) -> int:
        return len(self._queue)
