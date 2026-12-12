from random import shuffle
from typing import Any

from negmas.gb.common import ResponseType
from negmas.helpers import instantiate
from negmas.outcomes import Outcome
from negmas.sao.common import SAOResponse, SAOState

from scml.oneshot.agent import OneShotAgent
from scml.oneshot.agents import GreedyOneShotAgent
from scml.oneshot.context import Context

from ..policy import OneShotPolicy
from .action import ActionManager, FlexibleActionManager
from .common import RLAction, RLModel, RLState
from .observation import ObservationManager

__all__ = ["OneShotRLAgent"]


class OneShotRLAgent(OneShotPolicy):
    """A oneshot agent that can execute  trained RL models in appropriate worlds. It falls back to the given agent type otherwise

    Args:
        models: List of models to choose from.
        observation_managers: List of observation managers. Must be the same length as `models`
        action_managers: List of action managers of the same length as `models` or `None` to use the default action manager.
        fallback_type: A `OneShotAgent` type to use as a fall-back if the current world is not compatible with any observation/action managers
        fallback_params: Parameters of the `fallback_type`
        dynamic_context_switching: If `True`, the world is tested each step (instead of only at init) to find the appropriate model
        randomize_test_order: If `True`, the order at which the observation/action managers are checked for compatibility with the current world
                              is randomized.
        **kwargs: Any other OneShotPolicy parameters

    Remarks:
        - Default managers: if `action_managers` is not given, every model uses a `FlexibleActionManager`
          for the context of its observation manager (it was `ANACOneShotContext` which, for a model trained
          in another context, gave a different action space). If the world has a single price per negotiation (SCML 2027), the
          defaults are instead the price-free managers of `default_single_price_managers` (spaces
          identical to the managers that `make_action_manager` and `make_observation_manager` return for
          ``make_single_price_context(ANACOneShotContext)``), and `observation_managers` may also be
          omitted (one `PriceFreeObservationManager` per model). A default action manager paired with a
          given price-aware observation manager stays a `FlexibleActionManager`.
        - With a `PriceFreeObservationManager`, the model is called once per negotiation round: the
          first-proposals call that negmas makes when the agent responds first (its partners already
          offered) is skipped, because negmas replaces its result by the responses to those offers.
          The observation history then holds one entry per round, as in training.
    """

    def __init__(
        self,
        *args,
        models: list[RLModel] | tuple[RLModel, ...] = (),
        observation_managers: list[ObservationManager] | tuple[ObservationManager, ...] = (),
        action_managers: list[ActionManager] | tuple[ActionManager, ...] | None = None,
        fallback_type: type[OneShotAgent] | None = GreedyOneShotAgent,
        fallback_params: dict[str, Any] | None = None,
        dynamic_context_switching: bool = False,
        randomize_test_order: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._models = models
        self._default_action_managers = action_managers is None
        self._default_obs_managers = not observation_managers
        if action_managers is None:
            # each model acts in the context it observes (its observation manager's context)
            action_managers = [FlexibleActionManager(o.context) for o in observation_managers]
        self._action_managers = action_managers
        self._obs_managers = observation_managers
        self._fallback_type = fallback_type
        self._dynamic_context_switching = dynamic_context_switching
        self._randomize_test_order = randomize_test_order
        self._fallback_params = fallback_params if fallback_params is not None else {}
        self._valid_context: Context = None  # type: ignore
        self._valid_action_manager: ActionManager = None  # type: ignore
        self._valid_obs_manager: ObservationManager = None  # type: ignore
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
        aolist = zip(self._action_managers, self._obs_managers, range(len(self._obs_managers)), strict=False)
        if self._randomize_test_order:
            aolist = list(aolist)
            shuffle(aolist)
        self._valid_index = -1
        for a, o, i in aolist:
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
        # nothing remembered from another world (e.g. managers reused by several agents/worlds)
        for o in self._obs_managers:
            reset = getattr(o, "reset", None)
            if callable(reset):
                reset()
        self.context_switch()

    def _set_single_price_defaults(self):
        """Uses price-free default managers in single-price worlds (see the class remarks)."""
        if not (self._default_action_managers or self._default_obs_managers):
            return
        from scml.oneshot.rl.price_free import PriceFreeObservationManager, default_single_price_managers
        from scml.oneshot.rl.single_price import is_single_price_world

        if not is_single_price_world(self.awi._world):  # type: ignore[attr-defined]
            return
        n = len(self._models)
        default_obs, default_action = default_single_price_managers()
        if self._default_obs_managers:
            self._obs_managers = [default_obs() for _ in range(n)]
        if self._default_action_managers:
            # the action default follows the paired observation manager: a price-aware observation
            # manager (a model trained for multi-price worlds) keeps the price-aware default action manager
            self._action_managers = [
                default_action() if isinstance(o, PriceFreeObservationManager) else a
                for o, a in zip(self._obs_managers, list(self._action_managers) + [None] * len(self._obs_managers), strict=False)
            ]

    def encode_state(self, mechanism_states: dict[str, SAOState]) -> RLState:
        _ = mechanism_states
        if not self.has_no_valid_model():
            return self._obs_managers[self._valid_index].encode(self.awi)
        raise RuntimeError("This is an RL agent running in fallback mode and its encode_state should never be called")

    def decode_action(self, action: RLAction) -> dict[str, SAOResponse]:
        if not self.has_no_valid_model():
            return self._action_managers[self._valid_index].decode(self.awi, action)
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
        from scml.oneshot.rl.price_free import PriceFreeObservationManager

        if not isinstance(self._obs_managers[self._valid_index], PriceFreeObservationManager):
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
        if not self.has_no_valid_model():
            return super().on_negotiation_failure(*args, **kwargs)
        return self._fallback_agent.on_negotiation_failure(*args, **kwargs)

    def on_negotiation_success(self, *args, **kwargs) -> None:
        """Called when a negotiation the agent is a party of ends with agreement"""
        if not self.has_no_valid_model():
            return super().on_negotiation_success(*args, **kwargs)
        return self._fallback_agent.on_negotiation_success(*args, **kwargs)
