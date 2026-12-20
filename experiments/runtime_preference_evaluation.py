"""Evaluate one upgraded full-model checkpoint under runtime preferences."""
import argparse
import json
from pathlib import Path

from rl_engine.agents.dqn import DQNAgent
from rl_engine.environment.abr_env import ABREnvironment
from rl_engine.evaluation.metrics import summarize
from network_lab.traces.models import NetworkTrace

MODES = {"smooth": (8.0, 1.5), "balanced": (4.0, 0.5), "quality": (2.0, 0.2)}


def evaluate(checkpoint: Path, traces_dir: Path, output: Path) -> None:
    traces = [NetworkTrace.load(p) for p in sorted(traces_dir.glob("*.json"))]
    rows = {}
    for mode, weights in MODES.items():
        agent = DQNAgent(13, epsilon_start=0.0, epsilon_end=0.0, seed=11, use_safety_shield=True)
        agent.load(checkpoint)
        metrics = []
        for trace in traces:
            env = ABREnvironment(trace, preference_weights=weights, use_safety_shield=True)
            state, _ = env.reset(seed=trace.seed)
            done = False
            while not done:
                action = agent.select_action(state, explore=False, safe_action_mask=env.get_safe_action_mask(state))
                state, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
            metrics.append(summarize(env.metrics).__dict__)
        rows[mode] = {key: sum(item[key] for item in metrics) / len(metrics) for key in metrics[0]}
    output.mkdir(parents=True, exist_ok=True)
    (output / "runtime_preference_results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    lines = ["# Runtime Preference Adaptation", "", "| Mode | Rebuffer weight | Smoothness weight | Avg bitrate | Rebuffer (s) | Switches | Variation | QoE |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, weights in MODES.items():
        row = rows[mode]
        lines.append(f"| {mode.title()} | {weights[0]:.1f} | {weights[1]:.1f} | {row['average_bitrate_mbps']:.3f} | {row['rebuffer_seconds']:.3f} | {row['bitrate_switches']:.3f} | {row['total_bitrate_variation_mbps']:.3f} | {row['qoe']:.3f} |")
    (output / "runtime_preference_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output / "runtime_preference_report.md")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.traces, args.output)


if __name__ == "__main__":
    main()
