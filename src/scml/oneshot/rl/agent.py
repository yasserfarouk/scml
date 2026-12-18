from random import shuffle
from typing import Any

from negmas.gb.common import ResponseType
from negmas.helpers import instantiate
from negmas.outcomes import Outcome
from negmas.sao.common import SAOResponse, SAOState

from scml.common import deprecated_names as _deprecated_names
from scml.common import renamed_kwargs as _renamed_kwargs
from scml.oneshot.agent import OneShotAgent
from scml.oneshot.agents import GreedyOneShotAgent
from scml.oneshot.context import Context
from scml.oneshot.rl.renames import CODEC_KWARG_RENAMES as _CODEC_KWARG_RENAMES
from scml.oneshot.rl.renames import CODEC_NAME_RENAMES as _CODEC_NAME_RENAMES

from ..policy import OneShotPolicy
from .action import ActionDecoder, FlexibleActionDecoder
from .common import RLAction, RLModel, RLState
from .observation import ObservationEncoder, notify_negotiation_end

__all__ = ["OneShotRLAgent"]


class OneShotRLAgent(OneShotPolicy):
    """A oneshot agent that can execute  trained RL models in appropriate worlds. It falls back to the given agent type otherwise

    Args:
        models: List of models to choose from.
        observation_encoders: List of observation encoders. Must be the same length as `models`
        action_decoders: List of action decoders of the same length as `models` or `None` to use the default action decoder.
        fallback_type: A `OneShotAgent` type to use as a fall-back if the current world is not compatible with any codec
        fallback_params: Parameters of the `fallback_type`
        dynamic_context_switching: If `True`, the world is tested each step (instead of only at init) to find the appropriate model
        randomize_test_order: If `True`, the order at which the codec are checked for compatibility with the current world
                              is randomized.
        **kwargs: Any other OneShotPolicy parameters

    Remarks:
        - Default codec: if `action_decoders` is not given, every model uses a `FlexibleActionDecoder`
          for the context of its observation encoder (it was `ANACOneShotContext` which, for a model trained
          in another context, gave a different action space). If the world has a single price per negotiation, the
          defaults are instead the price-free codec of `default_single_price_codec` (spaces
          identical to the encoder and decoder that `make_action_decoder` and `make_observation_encoder` return for
          ``make_single_price_context(ANACOneShotContext)``), and `observation_encoders` may also be
          omitted (one `PriceFreeObservationEncoder` per model). A default action decoder paired with a
          given price-aware observation encoder stays a `FlexibleActionDecoder`.
        - In a price-band world (world parameter ``price_band = b > 0``, e.g. SCML 2027) the defaults are the price-aware
          codec of `default_price_band_codec` (``n_prices = 2b + 1``). The price-free codec is never used
          outside single-price worlds: their model is skipped (see `context_switch`).
        - With a `PriceFreeObservationEncoder` (or any encoder in a price-band world), the model is called once per negotiation round: the
          first-proposals call that negmas makes when the agent responds first (its partners already
          offered) is skipped, because negmas replaces its result by the responses to those offers.
          The observation history then holds one entry per round, as in training.
    """

    @_renamed_kwargs(_CODEC_KWARG_RENAMES)
    def __init__(
        self,
        *args,
        models: list[RLModel] | tuple[RLModel, ...] = (),
        observation_encoders: list[ObservationEncoder] | tuple[ObservationEncoder, ...] = (),
        action_decoders: list[ActionDecoder] | tuple[ActionDecoder, ...] | None = None,
        fallback_type: type[OneShotAgent] | None = GreedyOneShotAgent,
        fallback_params: dict[str, Any] | None = None,
        dynamic_context_switching: bool = False,
        randomize_test_order: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._models = models
        self._default_action_decoders = action_decoders is None
        self._default_obs_encoders = not observation_encoders
        if action_decoders is None:
            # each model acts in the context it observes (its observation encoder's context)
            action_decoders = [FlexibleActionDecoder(o.context) for o in observation_encoders]
        self._action_decoders = action_decoders
        self._obs_encoders = observation_encoders
        self._fallback_type = fallback_type
        self._dynamic_context_switching = dynamic_context_switching
        self._randomize_test_order = randomize_test_order
        self._fallback_params = fallback_params if fallback_params is not None else {}
        self._valid_context: Context = None  # type: ignore
        self._valid_action_decoder: ActionDecoder = None  # type: ignore
        self._valid_obs_encoder: ObservationEncoder = None  # type: ignore
        self._valid_index: int = -1
        self._fallback_agent: OneShotAgent = None  # type: ignore

    def setup_fallback(self):
        if not self._fallback_type:
            raise ValueError("No fallback type available")
        self._fallback_agent = instantiate(self._fallback_type, **self._fallback_params)
        # replace me with the newly created agent
        self._fallback_agent.id = self.id
        self._fallback_agent.name = self.name
        self._fallback_agent._awi = self._awi
        self._fallback_agent._owner = self._owner
        self._owner._obj = self._fallback_agent  # type: ignore
        self._fallback_agent.init()

    def has_no_valid_model(self):
        return self._valid_index < 0

    def context_switch(self):
        aolist = zip(self._action_decoders, self._obs_encoders, range(len(self._obs_encoders)), strict=False)
        if self._randomize_test_order:
            aolist = list(aolist)
            shuffle(aolist)
        self._valid_index = -1
        for a, o, i in aolist:
            if not self._handles_prices(a, o):
                continue
            # only this agent's position is checked: the other agents can be of any type (e.g. other competitors' agents)
            if a.context.is_valid_awi(self.awi, raise_on_failure=False) and o.context.is_valid_awi(self.awi, raise_on_failure=False):
                self._valid_index = i
                break

        if self.has_no_valid_model() and self._fallback_agent is None:
            # replace me with the newly created agent
            self.setup_fallback()

    def init(self):
        super().init()
        self._set_single_price_defaults()
        # nothing remembered from another world (e.g. encoders reused by several agents/worlds)
        for o in self._obs_encoders:
            reset = getattr(o, "reset", None)
            if callable(reset):
                reset()
        self.context_switch()

    def _handles_prices(self, action_decoder: ActionDecoder, obs_encoder: ObservationEncoder) -> bool:
        """
        Whether the codec can encode this world's prices.

        Remarks:
            - The price-free codec (`PriceFreeObservationEncoder`/`PriceFreeActionDecoder`) only work in single-price
              worlds; in any other world (e.g. a price-band world) their model is skipped (the agent falls back
              instead of raising in every negotiation). Contexts do not check prices, so this is checked here.
        """
        from scml.oneshot.rl.price_free import PriceFreeActionDecoder, PriceFreeObservationEncoder
        from scml.oneshot.rl.single_price import is_single_price_world

        if not isinstance(obs_encoder, PriceFreeObservationEncoder) and not isinstance(action_decoder, PriceFreeActionDecoder):
            return True
        return is_single_price_world(self.awi._world)  # type: ignore[attr-defined]

    def _set_single_price_defaults(self):
        """Uses price-free default codec in single-price worlds and the band codec in price-band worlds (see the class remarks)."""
        if not (self._default_action_decoders or self._default_obs_encoders):
            return
        from scml.oneshot.rl.price_free import (
            PriceFreeObservationEncoder,
            default_price_band_codec,
            default_single_price_codec,
        )
        from scml.oneshot.rl.single_price import (
            is_price_band_world,
            is_single_price_world,
            world_price_band,
            world_quantity_multiplier,
        )

        world = self.awi._world  # type: ignore[attr-defined]
        n = len(self._models)
        qm = world_quantity_multiplier(world)
        if is_price_band_world(world):
            band_obs, band_action = default_price_band_codec(world_price_band(world), qm)
            if self._default_obs_encoders:
                self._obs_encoders = [band_obs() for _ in range(n)]
            if self._default_action_decoders:
                # sized like the paired observation encoder's context (a given encoder keeps its own context)
                self._action_decoders = [
                    band_action() if self._default_obs_encoders else FlexibleActionDecoder(o.context, n_prices=getattr(o, "n_prices", 2))
                    for o in self._obs_encoders
                ]
            return
        if not is_single_price_world(world):
            return
        default_obs, default_action = default_single_price_codec(qm) if qm != 1.0 else default_single_price_codec()
        if self._default_obs_encoders:
            self._obs_encoders = [default_obs() for _ in range(n)]
        if self._default_action_decoders:
            # the action default follows the paired observation encoder: a price-aware observation
            # encoder (a model trained for multi-price worlds) keeps the price-aware default action decoder
            self._action_decoders = [
                default_action() if isinstance(o, PriceFreeObservationEncoder) else a
                for o, a in zip(self._obs_encoders, list(self._action_decoders) + [None] * len(self._obs_encoders), strict=False)
            ]

    def encode_state(self, mechanism_states: dict[str, SAOState]) -> RLState:
        _ = mechanism_states
        if not self.has_no_valid_model():
            return self._obs_encoders[self._valid_index].encode(self.awi)
        raise RuntimeError("This is an RL agent running in fallback mode and its encode_state should never be called")

    def decode_action(self, action: RLAction) -> dict[str, SAOResponse]:
        if not self.has_no_valid_model():
            return self._action_decoders[self._valid_index].decode(self.awi, action)
        raise RuntimeError("This is an RL agent running in fallback mode and its decode_action should never be called")

    def act(self, state: RLState) -> RLAction:
        if not self.has_no_valid_model():
            return self._models[self._valid_index](state)
        raise RuntimeError("This is an RL agent running in fallback mode and its act() method should never be called")

    # =====================
    # Negotiation Callbacks
    # =====================

    def first_proposals(self) -> dict[str, Outcome | None]:
        """The first proposals of the day (skipped when they would be discarded; see the class remarks)."""
        if self._first_proposals_are_discarded():
            return {}
        return super().first_proposals()

    def _first_proposals_are_discarded(self) -> bool:
        if self.has_no_valid_model():
            return False
        from scml.oneshot.rl.price_free import PriceFreeObservationEncoder
        from scml.oneshot.rl.single_price import is_price_band_world, is_single_price_world, is_two_price_world

        # the worlds the fast simulator trains in (single-price, price-band and 2024-2026 two-price worlds), whatever the
        # codec, and the price-free codec anywhere: the fast simulator asks for one decision per round
        world = self.awi._world  # type: ignore[attr-defined]
        if not isinstance(self._obs_encoders[self._valid_index], PriceFreeObservationEncoder) and not (
            is_price_band_world(world) or is_two_price_world(world) or is_single_price_world(world)
        ):
            return False
        # partners' offers exist only if negmas asks for first proposals while the agent responds
        return any(offer is not None for offer in self.awi.current_offers.values())

    def propose(self, *args, **kwargs) -> Outcome | None:
        """Called when the agent is asking to propose in one negotiation"""
        if not self.has_no_valid_model():
            return super().propose(*args, **kwargs)
        return self._fallback_agent.propose(*args, **kwargs)

    def respond(self, *args, **kwargs) -> ResponseType:
        """Called when the agent is asked to respond to an offer"""
        if not self.has_no_valid_model():
            return super().respond(*args, **kwargs)
        return self._fallback_agent.respond(*args, **kwargs)

    # =====================
    # Time-Driven Callbacks
    # =====================

    def before_step(self):
        """Called at at the BEGINNING of every production step (day)"""
        if not self.has_no_valid_model():
            return super().before_step()
        return self._fallback_agent.before_step()

    def step(self):
        """Called at at the END of every production step (day)"""
        if self._dynamic_context_switching:
            self.context_switch()
        if not self.has_no_valid_model():
            return super().step()
        return self._fallback_agent.step()

    # ================================
    # Negotiation Control and Feedback
    # ================================

    def on_negotiation_failure(self, *args, **kwargs) -> None:
        """Called when a negotiation the agent is a party of ends without agreement"""
        partners = kwargs.get("partners", args[0] if args else ())
        partner = next((p for p in partners if p != self.id), None)
        for e in self._obs_encoders or ():
            notify_negotiation_end(e, self.awi, partner, None)
        if not self.has_no_valid_model():
            return super().on_negotiation_failure(*args, **kwargs)
        return self._fallback_agent.on_negotiation_failure(*args, **kwargs)

    def on_negotiation_success(self, *args, **kwargs) -> None:
        """Called when a negotiation the agent is a party of ends with agreement"""
        contract = kwargs.get("contract", args[0] if args else None)
        if contract is not None:
            partner = next((p for p in contract.partners if p != self.id), None)
            for e in self._obs_encoders or ():
                notify_negotiation_end(e, self.awi, partner, contract.agreement)
        if not self.has_no_valid_model():
            return super().on_negotiation_success(*args, **kwargs)
        return self._fallback_agent.on_negotiation_success(*args, **kwargs)


__getattr__ = _deprecated_names(__name__, globals(), _CODEC_NAME_RENAMES)
