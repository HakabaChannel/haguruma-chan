"""Physics world mutation definitions, A+B composition, and mid-episode shock schedules.

All numeric parameters are loaded from `spec.json` (`phys_world_v0.2`) so Python
and Vanilla JS share a single authoritative specification.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

SPEC_PATH = Path(__file__).resolve().parent / "spec.json"

MUTATION_NAMES: tuple[str, ...] = (
    "standard",
    "ice_floor",
    "low_gravity",
    "heavy_gravity",
    "limb_weakened",
    "actuator_swap",
)

_CACHED_SPEC: dict[str, Any] | None = None


def load_spec(reload: bool = False) -> dict[str, Any]:
    """Load the single-source-of-truth `spec.json`."""
    global _CACHED_SPEC
    if _CACHED_SPEC is None or reload:
        with SPEC_PATH.open("r", encoding="utf-8") as fh:
            _CACHED_SPEC = json.load(fh)
    return _CACHED_SPEC


@dataclass(frozen=True)
class MutationConfig:
    """Hidden environment physics parameters (never leaked into observations)."""

    name: str = "standard"
    components: tuple[str, ...] = ("standard",)
    gravity_scale: float = 1.0
    global_ice: bool = False
    front_torque_scale: float = 1.0
    rear_torque_scale: float = 1.0
    actuator_swap: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "components": list(self.components),
            "gravity_scale": float(self.gravity_scale),
            "global_ice": bool(self.global_ice),
            "front_torque_scale": float(self.front_torque_scale),
            "rear_torque_scale": float(self.rear_torque_scale),
            "actuator_swap": bool(self.actuator_swap),
        }

    def joint_torque_scales(self) -> tuple[float, float, float, float]:
        return (
            self.front_torque_scale,
            self.front_torque_scale,
            self.rear_torque_scale,
            self.rear_torque_scale,
        )


def _single_mutation(
    name: str,
    *,
    weakened_limb: str = "front",
    spec: dict[str, Any] | None = None,
) -> MutationConfig:
    cfg_spec = spec if spec is not None else load_spec()
    muts = cfg_spec["mutations"]
    key = name.strip()
    limb = weakened_limb.strip().lower()

    if key == "limb_weakened_front":
        key = "limb_weakened"
        limb = "front"
    elif key == "limb_weakened_rear":
        key = "limb_weakened"
        limb = "rear"

    if key not in muts:
        raise ValueError(
            f"Unknown mutation {name!r}. Valid base mutations: {sorted(muts.keys())}"
        )

    raw = muts[key]
    front_scale = float(raw["front_torque_scale"])
    rear_scale = float(raw["rear_torque_scale"])
    if key == "limb_weakened":
        if limb not in ("front", "rear"):
            raise ValueError(f"weakened_limb must be 'front' or 'rear', got {weakened_limb!r}")
        weak_factor = float(raw["front_torque_scale"])
        if limb == "front":
            front_scale, rear_scale = weak_factor, 1.0
            comp_name = "limb_weakened"
        else:
            front_scale, rear_scale = 1.0, weak_factor
            comp_name = "limb_weakened_rear"
    else:
        comp_name = key

    return MutationConfig(
        name=comp_name,
        components=(comp_name,),
        gravity_scale=float(raw["gravity_scale"]),
        global_ice=bool(raw["global_ice"]),
        front_torque_scale=front_scale,
        rear_torque_scale=rear_scale,
        actuator_swap=bool(raw["actuator_swap"]),
    )


def make_mutation(
    name: str = "standard",
    *,
    weakened_limb: str = "front",
    spec: dict[str, Any] | None = None,
) -> MutationConfig:
    """Create a single or '+'-delimited compound MutationConfig (e.g. 'ice_floor+limb_weakened')."""
    if not name or not name.strip():
        return _single_mutation("standard", weakened_limb=weakened_limb, spec=spec)
    parts = [p.strip() for p in name.split("+") if p.strip()]
    if not parts:
        return _single_mutation("standard", weakened_limb=weakened_limb, spec=spec)
    if len(parts) == 1:
        return _single_mutation(parts[0], weakened_limb=weakened_limb, spec=spec)
    return compose_mutations(
        *parts,
        weakened_limb=weakened_limb,
        spec=spec,
    )


def compose_mutations(
    *mutations: str | MutationConfig,
    weakened_limb: str = "front",
    spec: dict[str, Any] | None = None,
) -> MutationConfig:
    """Compose multiple mutations multiplicatively / logically (A+B compound mutations)."""
    resolved: list[MutationConfig] = []
    for item in mutations:
        if isinstance(item, MutationConfig):
            resolved.append(item)
        elif isinstance(item, str):
            for part in item.split("+"):
                part_s = part.strip()
                if part_s:
                    resolved.append(
                        _single_mutation(part_s, weakened_limb=weakened_limb, spec=spec)
                    )
        else:
            raise TypeError(f"Expected str or MutationConfig, got {type(item).__name__}")

    if not resolved:
        return _single_mutation("standard", weakened_limb=weakened_limb, spec=spec)

    gravity_scale = 1.0
    global_ice = False
    front_torque_scale = 1.0
    rear_torque_scale = 1.0
    actuator_swap = False
    components: list[str] = []

    for m in resolved:
        gravity_scale *= m.gravity_scale
        global_ice = global_ice or m.global_ice
        front_torque_scale *= m.front_torque_scale
        rear_torque_scale *= m.rear_torque_scale
        actuator_swap = actuator_swap ^ m.actuator_swap
        for c in m.components:
            if c == "standard":
                continue
            if c == "ice_floor":
                if "ice_floor" not in components:
                    components.append(c)
            elif c == "actuator_swap":
                if "actuator_swap" not in components:
                    components.append(c)
            else:
                components.append(c)

    if not actuator_swap:
        components = [c for c in components if c != "actuator_swap"]

    if not components:
        components = ["standard"]
        comp_name = "standard"
    else:
        comp_name = "+".join(components)

    return MutationConfig(
        name=comp_name,
        components=tuple(components),
        gravity_scale=gravity_scale,
        global_ice=global_ice,
        front_torque_scale=front_torque_scale,
        rear_torque_scale=rear_torque_scale,
        actuator_swap=actuator_swap,
    )


@dataclass(frozen=True)
class ShockEvent:
    """A mid-episode mutation transition triggered at an exact simulation step."""

    step: int
    mutation: MutationConfig
    label: str = ""


class MutationSchedule:
    """Deterministic schedule of mid-episode physical shocks."""

    def __init__(self, events: Iterable[ShockEvent] = ()) -> None:
        sorted_events = sorted(events, key=lambda e: e.step)
        for ev in sorted_events:
            if ev.step < 0:
                raise ValueError(f"ShockEvent.step must be >= 0, got {ev.step}")
        self._events: tuple[ShockEvent, ...] = tuple(sorted_events)
        self._by_step: dict[int, ShockEvent] = {ev.step: ev for ev in sorted_events}

    @classmethod
    def from_pairs(
        cls,
        pairs: Sequence[tuple[int, str | MutationConfig]],
        *,
        weakened_limb: str = "front",
        spec: dict[str, Any] | None = None,
    ) -> "MutationSchedule":
        events: list[ShockEvent] = []
        for step, mut in pairs:
            cfg = (
                mut
                if isinstance(mut, MutationConfig)
                else make_mutation(mut, weakened_limb=weakened_limb, spec=spec)
            )
            events.append(ShockEvent(step=int(step), mutation=cfg, label=cfg.name))
        return cls(events)

    @property
    def events(self) -> tuple[ShockEvent, ...]:
        return self._events

    def shock_at(self, step: int) -> ShockEvent | None:
        return self._by_step.get(step)
