"""Plot policy and DQN-ablation comparisons from the 200-episode run."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("experiments/results/research_200ep")
DATA = json.loads((ROOT / "metrics/results.json").read_text(encoding="utf-8"))
OUT = ROOT / "plots"
OUT.mkdir(parents=True, exist_ok=True)


def mean_metrics(keys, policy):
    rows = [DATA[k]["policies"][policy] for k in keys]
    return {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in ("average_bitrate_mbps", "rebuffer_seconds", "bitrate_switches", "total_bitrate_variation_mbps", "qoe")
    }


full_keys = [key for key in DATA if key.endswith(":full")]
policies = ["dqn", "throughput", "buffer", "fixed"]
labels = ["DQN", "Throughput", "Buffer", "Fixed 240p"]
full = [mean_metrics(full_keys, policy) for policy in policies]
metrics = [
    ("average_bitrate_mbps", "Average bitrate (Mbps)"),
    ("rebuffer_seconds", "Rebuffering (seconds)"),
    ("bitrate_switches", "Bitrate switches"),
    ("total_bitrate_variation_mbps", "Total bitrate variation (Mbps)"),
    ("qoe", "Independent QoE"),
]

fig, axes = plt.subplots(1, 5, figsize=(19, 4.5))
colors = ["#e3ad52", "#7fb68b", "#79a9d1", "#999999"]
for axis, (metric, title) in zip(axes, metrics):
    values = [item[metric] for item in full]
    axis.bar(labels, values, color=colors, width=0.52)
    axis.set_title(title)
    axis.tick_params(axis="x", rotation=35)
    axis.grid(axis="y", alpha=0.2)
    axis.axhline(0, color="#333333", linewidth=0.8)
fig.suptitle("StreamIQ 200-episode policy comparison", fontsize=15)
fig.tight_layout()
fig.savefig(OUT / "policy_comparison_200ep.png", dpi=180)
plt.close(fig)

ablations = ["full", "without_switch_penalty", "without_rebuffer_penalty", "without_throughput_history", "without_previous_bitrate", "high_switch_penalty"]
ablation_labels = ["Full", "No switch\npenalty", "No rebuffer\npenalty", "No throughput\nhistory", "No previous\nbitrate", "High switch\npenalty"]
ablation_values = {a: mean_metrics([key for key in DATA if key.endswith(":" + a)], "dqn") for a in ablations}
fig, axes = plt.subplots(1, 5, figsize=(19, 4.5))
for axis, (metric, title) in zip(axes, metrics):
    values = [ablation_values[a][metric] for a in ablations]
    axis.bar(ablation_labels, values, color="#e3ad52", width=0.6)
    axis.set_title(title)
    axis.tick_params(axis="x", rotation=35)
    axis.grid(axis="y", alpha=0.2)
    axis.axhline(0, color="#333333", linewidth=0.8)
fig.suptitle("StreamIQ 200-episode DQN ablations", fontsize=15)
fig.tight_layout()
fig.savefig(OUT / "dqn_ablation_comparison_200ep.png", dpi=180)
plt.close(fig)

print(OUT / "policy_comparison_200ep.png")
print(OUT / "dqn_ablation_comparison_200ep.png")
