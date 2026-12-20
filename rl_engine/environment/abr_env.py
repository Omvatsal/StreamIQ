"""Gymnasium-compatible adaptive bitrate environment."""

from typing import Literal, Optional
from dataclasses import replace

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from network_lab.traces.models import NetworkTrace

from .buffer import BufferState
from .metrics import EpisodeMetrics, SegmentMetric
from .network import TraceNetworkAdapter
from .reward import RewardConfig, calculate_reward
from .video import VideoModel


class ABREnvironment(gym.Env):
    """One action downloads one four-second video segment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        trace: NetworkTrace,
        video: Optional[VideoModel] = None,
        buffer_capacity_seconds: float = 60.0,
        throughput_history_length: int = 5,
        reward_config: Optional[RewardConfig] = None,
        include_previous_bitrate: bool = True,
        network_packet_loss_retries: bool = False,
        state_representation: Literal["full", "without_buffer", "buffer_change"] = "full",
        include_stability_features: bool = True,
        include_preferences: bool = True,
        preference_weights: Optional[tuple[float, float]] = None,
        use_safety_shield: bool = True,
    ):
        super().__init__()
        if throughput_history_length < 0:
            raise ValueError("throughput_history_length cannot be negative")
        self.trace = trace
        self.video = video or VideoModel()
        self.buffer_capacity_seconds = buffer_capacity_seconds
        self.history_length = throughput_history_length
        self.include_previous_bitrate = include_previous_bitrate
        if state_representation not in {"full", "without_buffer", "buffer_change"}:
            raise ValueError(f"unsupported state representation: {state_representation}")
        self.state_representation = state_representation
        self.base_reward_config = reward_config or RewardConfig()
        self.reward_config = self.base_reward_config
        legacy_state = state_representation != "full" or (throughput_history_length == 0 and not include_previous_bitrate)
        self.include_stability_features = include_stability_features and throughput_history_length > 0 and not legacy_state
        self.include_preferences = include_preferences and not legacy_state
        self.preference_weights = preference_weights
        self.use_safety_shield = use_safety_shield
        self.action_space = spaces.Discrete(5)
        state_size = 1 + throughput_history_length + int(include_previous_bitrate) + 2
        if self.include_stability_features:
            state_size += 2
        if self.include_preferences:
            state_size += 2
        low = np.zeros(state_size, dtype=np.float32)
        if state_representation == "buffer_change":
            low[0] = -buffer_capacity_seconds
        if self.include_stability_features:
            stability_index = 1 + throughput_history_length + int(include_previous_bitrate) + 2
            low[stability_index + 1] = -np.finfo(np.float32).max
        self.observation_space = spaces.Box(
            low=low,
            high=np.array(
                [buffer_capacity_seconds]
                + [np.finfo(np.float32).max] * throughput_history_length
                + ([max(self.video.bitrates_mbps)] if include_previous_bitrate else [])
                + [np.finfo(np.float32).max, np.inf]
                + ([np.finfo(np.float32).max] * 2 if self.include_stability_features else [])
                + ([1.0, 1.0] if self.include_preferences else []),
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        self.network = TraceNetworkAdapter(
            trace, packet_loss_retries=network_packet_loss_retries
        )
        self.metrics = EpisodeMetrics()
        self.buffer = BufferState(capacity_seconds=buffer_capacity_seconds)
        self._time = 0.0
        self._segment_index = 0
        self._previous_quality: Optional[int] = None
        self._previous_download = 0.0
        self._previous_buffer_occupancy = 0.0
        self._buffer_change = 0.0
        self._throughputs = [0.0] * throughput_history_length
        self._switch_direction = 0

    def _volatility(self) -> float:
        values = np.asarray(self._throughputs, dtype=np.float32)
        return float(values.std() / (values.mean() + 1e-6)) if len(values) else 0.0

    def _trend(self) -> float:
        if len(self._throughputs) < 3:
            return 0.0
        values = np.asarray(self._throughputs, dtype=np.float32)
        return float((values[-1] - values[-3]) / (values.mean() + 1e-6))

    def _preference_vector(self) -> list[float]:
        wr, ws = self.preference_weights or (self.base_reward_config.rebuffer_penalty, self.base_reward_config.switch_penalty)
        return [float(np.clip((wr - 2.0) / 8.0, 0.0, 1.0)), float(np.clip((ws - 0.2) / 1.8, 0.0, 1.0))]

    def set_preference(self, rebuffer_weight: float, smoothness_weight: float) -> None:
        if rebuffer_weight < 0 or smoothness_weight < 0:
            raise ValueError("preference weights must be non-negative")
        self.preference_weights = (float(rebuffer_weight), float(smoothness_weight))

    def get_safe_action_mask(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        mask = np.ones(self.action_space.n, dtype=bool)
        if not self.use_safety_shield:
            return mask
        values = np.asarray(self._throughputs if state is None else state[1:1 + self.history_length], dtype=np.float32)
        values = values[values > 0]
        estimate = max(float(values.mean() - 0.5 * values.std()) if len(values) else 0.1, 0.1)
        buffer_seconds = self.buffer.occupancy_seconds if state is None else float(state[0])
        for action, bitrate in enumerate(self.video.bitrates_mbps):
            download_time = bitrate * self.video.segment_duration_seconds / (8.0 * estimate)
            if action > 0 and download_time > 0.65 * buffer_seconds:
                mask[action] = False
        mask[0] = True
        return mask

    def _observation(self) -> np.ndarray:
        return np.asarray(
            [
                (
                    self.buffer.occupancy_seconds
                    if self.state_representation == "full"
                    else (
                        0.0
                        if self.state_representation == "without_buffer"
                        else self._buffer_change
                    )
                ),
                *self._throughputs,
                *(
                    [0.0 if self._previous_quality is None
                     else self.video.bitrates_mbps[self._previous_quality]]
                    if self.include_previous_bitrate else []
                ),
                self._previous_download,
                float(self.video.segment_count - self._segment_index),
                *([self._volatility(), self._trend()] if self.include_stability_features else []),
                *(self._preference_vector() if self.include_preferences else []),
            ],
            dtype=np.float32,
        )

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        self.network = TraceNetworkAdapter(
            self.trace, packet_loss_retries=self.network.packet_loss_retries
        )
        self.metrics = EpisodeMetrics()
        self.buffer = BufferState(capacity_seconds=self.buffer_capacity_seconds)
        self._time = 0.0
        self._segment_index = 0
        self._previous_quality = None
        self._previous_download = 0.0
        self._previous_buffer_occupancy = 0.0
        self._buffer_change = 0.0
        self._throughputs = [0.0] * self.history_length
        self._switch_direction = 0
        return self._observation(), {"trace_id": self.trace.trace_id}

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError("action must be an integer from 0 through 4")
        if self._segment_index >= self.video.segment_count:
            raise RuntimeError("episode has terminated; call reset()")
        quality = int(action)
        result = self.network.download(
            self.video.segment_size_megabytes(quality), self._time
        )
        rebuffer = self.buffer.download_and_play(
            result.duration_seconds, self.video.segment_duration_seconds
        )
        current_buffer_occupancy = self.buffer.occupancy_seconds
        self._buffer_change = current_buffer_occupancy - self._previous_buffer_occupancy
        self._previous_buffer_occupancy = current_buffer_occupancy
        previous_bitrate = (
            None if self._previous_quality is None
            else self.video.bitrates_mbps[self._previous_quality]
        )
        active_config = self.reward_config
        if self.preference_weights is not None:
            active_config = replace(active_config, rebuffer_penalty=self.preference_weights[0], switch_penalty=self.preference_weights[1])
        reward = calculate_reward(
            quality,
            rebuffer,
            previous_bitrate,
            self.video.bitrates_mbps[quality],
            active_config,
            self._switch_direction,
        )
        if previous_bitrate is not None:
            self._switch_direction = -1 if self.video.bitrates_mbps[quality] < previous_bitrate else (1 if self.video.bitrates_mbps[quality] > previous_bitrate else 0)
        self._time = result.end_time_seconds
        self._previous_download = result.duration_seconds
        if self.history_length:
            self._throughputs = (
                self._throughputs + [result.throughput_mbps]
            )[-self.history_length:]
        else:
            self._throughputs = []
        self._segment_index += 1
        self._previous_quality = quality
        self.metrics.add(
            SegmentMetric(
                self._segment_index - 1,
                quality,
                self.video.quality_names[quality],
                self.video.bitrates_mbps[quality],
                result.throughput_mbps,
                result.duration_seconds,
                current_buffer_occupancy,
                rebuffer,
                reward,
                result.condition.bandwidth_mbps,
            )
        )
        terminated = self._segment_index >= self.video.segment_count
        info = {"segment_index": self._segment_index - 1, "time_seconds": self._time}
        return self._observation(), reward, terminated, False, info
