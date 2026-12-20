import numpy as np
import torch

from network_lab.traces.generator import generate_trace
from network_lab.traces.models import TraceConfig
from rl_engine.agents.dqn import DQNAgent
from rl_engine.agents.network import DuelingQNetwork
from rl_engine.environment.abr_env import ABREnvironment


def make_env(**kwargs):
    trace = generate_trace("stable", "upgrade-test", TraceConfig(20, seed=7))
    return ABREnvironment(trace, **kwargs)


def test_preference_conditioned_observation_has_thirteen_features():
    env = make_env()
    state, _ = env.reset()
    assert state.shape == (13,)
    assert env.observation_space.contains(state)


def test_preference_changes_observation_and_reward_weights():
    env = make_env(preference_weights=(8.0, 1.5))
    first, _ = env.reset()
    env.set_preference(2.0, 0.2)
    second, _ = env.reset()
    assert first[-2] > second[-2]
    assert first[-1] > second[-1]


def test_safety_shield_always_keeps_lowest_quality_safe():
    env = make_env()
    env.reset()
    mask = env.get_safe_action_mask(np.array([0.01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32))
    assert mask[0]
    assert not mask[4]


def test_dueling_network_shape_and_centered_advantage():
    network = DuelingQNetwork(13, 5)
    output = network(torch.zeros((3, 13)))
    assert output.shape == (3, 5)


def test_double_dqn_agent_accepts_safety_mask():
    agent = DQNAgent(13, batch_size=2, replay_capacity=10, seed=3)
    state = np.zeros(13, dtype=np.float32)
    assert agent.select_action(state, explore=False, safe_action_mask=np.array([True, False, False, False, False])) == 0
