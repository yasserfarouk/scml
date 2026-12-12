"""
**Submitted to ANAC 2027 SCML (OneShot track, MARL)**
*Team* type your team name here
*Authors* type your team member names with their emails here

This code is free to use or update given that proper attribution is given to
the authors and the ANAC 2027 SCML competition.
"""

from __future__ import annotations

from scml.oneshot.rl.agent import OneShotRLAgent

from .common import deployment_managers, load_policy

__all__ = ["MyAgent"]


class MyAgent(OneShotRLAgent):
    """
    Runs the policy trained by train.py in ONE factory of a normal competition world.

    The policy was trained by self-play (it controlled several factories of each training world); here it
    controls only this agent's factory, next to built-in agents and other teams' agents.
    """

    def __init__(self, *args, **kwargs):
        obs_manager, act_manager = deployment_managers()
        kwargs.update(models=[load_policy()], observation_managers=[obs_manager], action_managers=[act_manager])
        super().__init__(*args, **kwargs)


if __name__ == "__main__":
    from .helpers.runner import run

    run([MyAgent])
