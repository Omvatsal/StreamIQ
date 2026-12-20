"""Configurable ABR reward calculation."""

from dataclasses import dataclass
from typing import Literal


RewardObjective = Literal["legacy", "qoe_aligned", "evaluation_aligned"]


@dataclass(frozen=True)
class RewardConfig:
    quality_weight: float = 1.0
    rebuffer_penalty: float = 4.0
    switch_penalty: float = 0.5
    asymmetric_smoothness: bool = False
    oscillation_penalty: float = 0.0
    objective: RewardObjective = "legacy"

    def __post_init__(self) -> None:
        if self.objective not in {"legacy", "qoe_aligned", "evaluation_aligned"}:
            raise ValueError(f"unsupported reward objective: {self.objective}")


def calculate_reward(
    quality_index: int,
    rebuffer_seconds: float,
    previous_bitrate_mbps: float | None,
    current_bitrate_mbps: float,
    config: RewardConfig,
    previous_switch_direction: int = 0,
) -> float:
    switch = (
        0.0
        if previous_bitrate_mbps is None
        else abs(current_bitrate_mbps - previous_bitrate_mbps)
    )
    if config.objective == "qoe_aligned":
        return current_bitrate_mbps - 4.0 * rebuffer_seconds - 0.5 * switch
    if config.objective == "evaluation_aligned":
        return current_bitrate_mbps - 40.0 * rebuffer_seconds - 5.0 * switch
    if config.asymmetric_smoothness and previous_bitrate_mbps is not None:
        direction = 2.5 if current_bitrate_mbps < previous_bitrate_mbps else 0.5
        smoothness = direction * switch
        current_direction = -1 if current_bitrate_mbps < previous_bitrate_mbps else (1 if current_bitrate_mbps > previous_bitrate_mbps else 0)
        oscillation = config.oscillation_penalty if current_direction and current_direction == -previous_switch_direction else 0.0
    else:
        smoothness = switch
        oscillation = 0.0
    return (
        config.quality_weight * quality_index
        - config.rebuffer_penalty * rebuffer_seconds
        - config.switch_penalty * smoothness
        - oscillation
    )
