from typing import Any, Protocol, runtime_checkable

from negmas import SAOResponse

from scml.oneshot.awi import OneShotAWI

__all__ = ["RewardFunction", "DefaultRewardFunction", "OpenNegotiationReward"]


@runtime_checkable
class RewardFunction(Protocol):
    """
    Represents a reward function.

    Remarks:
        - `before_action` is called before the action is executed for initialization and should return info to be passed to the call
        - `__call__` is called with the awi (to get the state), action and info and should return the reward

    """

    def before_action(self, awi: OneShotAWI) -> Any:
        """
        Called before executing the action from the RL agent to save any required information for
        calculating the reward in its return

        Remarks:
            The returned value will be passed as `info` to `__call__()` when it is time to calculate
            the reward.
        """
        ...

    def __call__(self, awi: OneShotAWI, action: dict[str, SAOResponse], info: Any) -> float:
        """
        Called to calculate the reward to be given to the agent at the end of a step.

        Args:
            awi: `OneShotAWI` to access the agent's state
            action: The action (decoded) as a mapping from partner ID to responses to their last offer.
            info: Information generated from `before_action()`. You an use this to store baselines for calculating the reward

        Returns:
            The reward (a number) to be given to the agent at the end of the step.
        """
        ...


class DefaultRewardFunction(RewardFunction):
    """
    The default reward function of SCML

    Remarks:
        - The reward is the difference between the balance before the action and after it.

    """

    def before_action(self, awi: OneShotAWI) -> float:
        return awi.current_score

    def __call__(self, awi: OneShotAWI, action: dict[str, SAOResponse], info: float):
        _ = action
        return awi.current_score - info


class OpenNegotiationReward(DefaultRewardFunction):
    """
    The default reward plus a small bonus for every round after which the agent still negotiates, which decays to zero.

    Args:
        bonus: The bonus of the first step. It must be small compared with the profit of a day (as a fraction of the
               initial balance): if staying in the negotiation all day earns more than an agreement, the policy learns
               not to agree.
        decay_steps: The bonus decreases linearly to zero over this many steps of the environment, and the reward is the
                     default one from then on. Use a part of the training steps (e.g. half of them).

    Remarks:
        - Agreements close negotiations, so a policy that still acts randomly rarely sees what holding out for a better
          price brings. The bonus makes it hold out early in training. It is gone at the end, so the final policy is
          trained on the score alone.
        - No bonus is given for a round that ends the day's negotiations.
        - Steps are counted over episodes, for each environment: create one instance per environment and, with ``n``
          environments, divide `decay_steps` by ``n``.
        - Returns recorded while the bonus is positive include it: compare policies by their scores.
    """

    def __init__(self, bonus: float = 0.0005, decay_steps: int = 500_000):
        if decay_steps <= 0:
            raise ValueError(f"decay_steps must be positive (got {decay_steps})")
        self.bonus = float(bonus)
        self.decay_steps = int(decay_steps)
        self.n_calls = 0

    def before_action(self, awi: OneShotAWI) -> tuple[float, int]:  # type: ignore[override]
        return super().before_action(awi), awi.current_step

    def __call__(self, awi: OneShotAWI, action: dict[str, SAOResponse], info: tuple[float, int]) -> float:  # type: ignore[override]
        score, day = info
        reward = super().__call__(awi, action, score)
        if self.n_calls < self.decay_steps and awi.current_step == day and awi.current_states:
            reward += self.bonus * (1 - self.n_calls / self.decay_steps)
        self.n_calls += 1
        return reward
