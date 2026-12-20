"""Resumable Mininet validation runner.

This validates the trace/replay and telemetry path on live Mininet. It is
deliberately separate from DQN training: the current ABR environment consumes
NetworkTrace objects offline, while Mininet provides measured network data.
Run as root on a Linux host with Mininet, OVS, iperf3, ping, and tc.
"""

import argparse
import json
from pathlib import Path

from network_lab.experiments.run import _replay_in_mininet
from network_lab.traces.generator import generate_trace
from network_lab.traces.models import TraceConfig


def run(episodes: int, duration: float, interval: float, seed: int, output: Path, checkpoint_every: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.json"
    state = json.loads(checkpoint.read_text()) if checkpoint.exists() else {"completed": 0, "episodes": []}
    start = int(state.get("completed", 0))
    log = output / "progress.log"
    with log.open("a", encoding="utf-8") as stream:
        for episode in range(start, episodes):
            episode_seed = seed + episode
            stream.write(f"episode={episode + 1} status=starting seed={episode_seed}\n")
            stream.flush()
            trace = generate_trace("recovery", f"recovery_{episode_seed}", TraceConfig(duration, interval, seed=episode_seed))
            trace.save(output / f"{trace.trace_id}.json")
            telemetry = _replay_in_mininet(trace, interval)
            record = {"episode": episode + 1, "seed": episode_seed, "trace_id": trace.trace_id, "telemetry_csv": str(telemetry)}
            state["episodes"].append(record)
            state["completed"] = episode + 1
            if (episode + 1) % checkpoint_every == 0 or episode + 1 == episodes:
                checkpoint.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            stream.write(f"episode={episode + 1} status=complete telemetry={telemetry}\n")
            stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/mininet_validation_50"))
    parser.add_argument("--checkpoint-every", type=int, default=5)
    args = parser.parse_args()
    run(args.episodes, args.duration, args.interval, args.seed, args.output, args.checkpoint_every)


if __name__ == "__main__":
    main()
