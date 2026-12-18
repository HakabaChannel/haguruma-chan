"""M8.3 Game Domain Observation Adapter & 2D Side-View Duel Arena."""

from haguruma.game_env.contracts import (
    BOSS_ORIGIN_ID_TO_NAME,
    BOSS_ORIGIN_NAME_TO_ID,
    DUEL_SCHEMA_VERSION,
    BossActionId,
    BossDecision,
    BossStateId,
    DelayedBossObservation,
    DuelEventKind,
    DuelState,
    FighterState,
    PlayerInput,
    PlayerStateId,
    ProjectileState,
    TacticalSMCVector,
    load_duel_spec,
)

__all__ = [
    "BOSS_ORIGIN_ID_TO_NAME",
    "BOSS_ORIGIN_NAME_TO_ID",
    "DUEL_SCHEMA_VERSION",
    "BossActionId",
    "BossDecision",
    "BossStateId",
    "DelayedBossObservation",
    "DuelEventKind",
    "DuelState",
    "FighterState",
    "PlayerInput",
    "PlayerStateId",
    "ProjectileState",
    "TacticalSMCVector",
    "load_duel_spec",
]
