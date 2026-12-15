"""Haguruma-chan Stage 1 models (M0 Baseline, M1 RecurrentCore, M2 SyncCTM, M3 FastWeights)."""

from haguruma.models.baseline_onepass import (
    BaselineOnePassConfig,
    BaselineOnePassModel,
    ForwardOutput,
)
from haguruma.models.fast_weights import (
    DualFastWeightAdapter,
    DualFastWeightsConfig,
    FastWeightAdapter,
    FastWeightsConfig,
    compute_delta_w_geometry,
    freeze_model_parameters,
    model_weights_sha256,
)
from haguruma.models.recurrent_core import (
    DeltaWHook,
    RecurrentCoreConfig,
    RecurrentCoreModel,
    apply_delta_w,
)
from haguruma.models.sync_ctm import (
    DecayedSynchronyModule,
    PrivateNeuronLevelModel,
    SyncCTMConfig,
    SyncCTMModel,
    compute_certainty,
    compute_certainty_details,
    compute_ctm_two_point_loss,
)

__all__ = [
    "BaselineOnePassConfig",
    "BaselineOnePassModel",
    "DecayedSynchronyModule",
    "DeltaWHook",
    "DualFastWeightAdapter",
    "DualFastWeightsConfig",
    "FastWeightAdapter",
    "FastWeightsConfig",
    "ForwardOutput",
    "PrivateNeuronLevelModel",
    "RecurrentCoreConfig",
    "RecurrentCoreModel",
    "SyncCTMConfig",
    "SyncCTMModel",
    "apply_delta_w",
    "compute_certainty",
    "compute_certainty_details",
    "compute_ctm_two_point_loss",
    "compute_delta_w_geometry",
    "freeze_model_parameters",
    "model_weights_sha256",
]
