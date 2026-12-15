"""
Names of the RL observation encoders and action decoders (the "codec") before they were renamed.

The observation and action managers became observation encoders and action decoders: the old names still work but
emit a `DeprecationWarning` (see `scml.common.deprecated_names` and `scml.common.renamed_kwargs`).
"""

from __future__ import annotations

__all__ = ["CODEC_NAME_RENAMES", "CODEC_KWARG_RENAMES"]

CODEC_NAME_RENAMES: dict[str, str] = {
    # classes
    "ObservationManager": "ObservationEncoder",
    "BaseObservationManager": "BaseObservationEncoder",
    "FlexibleObservationManager": "FlexibleObservationEncoder",
    "DefaultObservationManager": "DefaultObservationEncoder",
    "PriceFreeObservationManager": "PriceFreeObservationEncoder",
    "SituationObservationManager": "SituationObservationEncoder",
    "PriceFreeSituationObservationManager": "PriceFreeSituationObservationEncoder",
    "ActionManager": "ActionDecoder",
    "FlexibleActionManager": "FlexibleActionDecoder",
    "DefaultActionManager": "DefaultActionDecoder",
    "PriceFreeActionManager": "PriceFreeActionDecoder",
    # functions
    "make_observation_manager": "make_observation_encoder",
    "make_action_manager": "make_action_decoder",
    "default_single_price_managers": "default_single_price_codec",
    "make_situation_managers": "make_situation_codec",
    "selfplay_managers": "selfplay_codec",
}
"""Old (deprecated) class and function names mapped to their new names."""

CODEC_KWARG_RENAMES: dict[str, str] = {
    "observation_manager": "observation_encoder",
    "action_manager": "action_decoder",
    "observation_managers": "observation_encoders",
    "action_managers": "action_decoders",
    "observation_manager_params": "observation_encoder_params",
    "action_manager_params": "action_decoder_params",
    "obs_manager": "obs_encoder",
}
"""Old (deprecated) keyword arguments mapped to their new names."""
