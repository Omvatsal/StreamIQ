"""Inference-only adapter from browser metrics to the trained ABR DQN."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from threading import Lock

import numpy as np
import torch

from rl_engine.agents.dqn import DQNAgent


BITRATES_MBPS = (0.3, 0.7, 1.2, 2.5, 5.0)
QUALITY_NAMES = ("240p", "360p", "480p", "720p", "1080p")


@dataclass(frozen=True)
class DecisionRequest:
    buffer_seconds: float
    throughput_history_mbps: tuple[float, ...]
    previous_bitrate_mbps: float
    previous_download_duration_seconds: float
    remaining_segments: float
    preference_mode: Optional[str] = None
    rebuffer_weight: Optional[float] = None
    smoothness_weight: Optional[float] = None

    def state(self) -> np.ndarray:
        if len(self.throughput_history_mbps) != 5:
            raise ValueError("throughput_history_mbps must contain exactly five values")
        values = (
            self.buffer_seconds,
            *self.throughput_history_mbps,
            self.previous_bitrate_mbps,
            self.previous_download_duration_seconds,
            self.remaining_segments,
        )
        # Legacy callers that omit preferences receive the original nine-value
        # state; explicit preference parameters opt into the upgraded state.
        if self.preference_mode is None and self.rebuffer_weight is None and self.smoothness_weight is None:
            return np.asarray(values, dtype=np.float32)
        history = np.asarray(self.throughput_history_mbps, dtype=np.float32)
        volatility = float(history.std() / (history.mean() + 1e-6))
        trend = float((history[-1] - history[-3]) / (history.mean() + 1e-6))
        modes = {"smooth": (8.0, 1.5), "balanced": (4.0, 0.5), "quality": (2.0, 0.2), "quality_first": (2.0, 0.2)}
        wr, ws = modes.get(self.preference_mode or "balanced", (4.0, 0.5))
        if self.rebuffer_weight is not None:
            wr = self.rebuffer_weight
        if self.smoothness_weight is not None:
            ws = self.smoothness_weight
        values = values + (volatility, trend, np.clip((wr - 2.0) / 8.0, 0.0, 1.0), np.clip((ws - 0.2) / 1.8, 0.0, 1.0))
        state = np.asarray(values, dtype=np.float32)
        if not np.isfinite(state).all() or (state[:10] < 0).any() or (state[11:] < 0).any():
            raise ValueError("decision state values must be finite and non-negative except trend")
        return state


class DQNController:
    def __init__(
        self,
        checkpoint_path: str | Path,
        state_size: int = 9,
        fallback_action: int = 0,
    ):
        if not 0 <= fallback_action < len(BITRATES_MBPS):
            raise ValueError("fallback_action is outside the bitrate action range")
        self.checkpoint_path = Path(checkpoint_path)
        self.fallback_action = fallback_action
        self._agent: Optional[DQNAgent] = None
        self._load_lock = Lock()
        self._inference_lock = Lock()
        self.state_size = state_size

    def _load(self) -> DQNAgent:
        if self._agent is None:
            with self._load_lock:
                if self._agent is None:
                    if not self.checkpoint_path.is_file():
                        raise FileNotFoundError(self.checkpoint_path)
                    checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
                    first = next(iter(checkpoint["online"].values()))
                    loaded_state_size = int(first.shape[1]) if getattr(first, "ndim", 0) == 2 else self.state_size
                    agent = DQNAgent(loaded_state_size, action_size=5, epsilon_start=0.0, epsilon_end=0.0)
                    agent.load(self.checkpoint_path)
                    self.state_size = loaded_state_size
                    agent.online_network.eval()
                    self._agent = agent
        return self._agent

    def readiness(self) -> bool:
        try:
            self._load()
            return True
        except (FileNotFoundError, RuntimeError, OSError):
            return False

    def decide(self, request: DecisionRequest) -> dict[str, object]:
        error: Optional[str] = None
        try:
            state = request.state()
            with self._inference_lock:
                agent = self._load()
                if agent.state_size == 13 and state.shape[0] == 9:
                    state = DecisionRequest(
                        request.buffer_seconds,
                        request.throughput_history_mbps,
                        request.previous_bitrate_mbps,
                        request.previous_download_duration_seconds,
                        request.remaining_segments,
                        preference_mode="balanced",
                    ).state()
                action = agent.select_action(state[:agent.state_size], explore=False)
        except (FileNotFoundError, RuntimeError, ValueError, OSError) as exception:
            error = str(exception)
            action = self.fallback_action
        return {
            "action": action,
            "bitrate_mbps": BITRATES_MBPS[action],
            "representation": QUALITY_NAMES[action],
            "fallback": error is not None,
            "error": error,
        }
