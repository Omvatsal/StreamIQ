"""Configurable DQN training hyperparameters."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = 100
    learning_rate: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    replay_capacity: int = 100_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    target_update_frequency: int = 100
    gradient_clip: float = 1.0
    seed: int = 42
    checkpoint_every: int = 25
    validation_every: int = 10
    validation_rebuffer_weight: float = 4.0
    validation_switch_weight: float = 0.5
    preference_rebuffer_range: tuple[float, float] = (2.0, 10.0)
    preference_smoothness_range: tuple[float, float] = (0.2, 2.0)
    preference_anchor_probability: float = 0.25
