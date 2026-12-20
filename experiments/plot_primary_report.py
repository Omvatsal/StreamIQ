"""Generate the publication figures for the primary upgraded model report."""
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

UP = Path("experiments/results/research_200ep_upgraded_margin65")
OLD = Path("experiments/results/research_200ep")
OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)

def mean_policy(data, policy, suffix=":full"):
    rows = [v["policies"][policy] for k, v in data.items() if k.endswith(suffix)]
    return {m: float(np.mean([r[m] for r in rows])) for m in ("average_bitrate_mbps", "rebuffer_seconds", "bitrate_switches", "total_bitrate_variation_mbps", "qoe")}

up = json.loads((UP / "metrics/results.json").read_text())
old = json.loads((OLD / "metrics/results.json").read_text())
policies = [("Upgraded StreamIQ DQN", mean_policy(up, "dqn")), ("Baseline DQN (Unconditioned)", mean_policy(old, "dqn")), ("Throughput-based", mean_policy(up, "throughput")), ("Buffer-based", mean_policy(up, "buffer")), ("Fixed 240p", mean_policy(up, "fixed"))]
metrics = [("average_bitrate_mbps", "Average bitrate (Mbps)"), ("rebuffer_seconds", "Rebuffering (s)"), ("bitrate_switches", "Bitrate switches"), ("total_bitrate_variation_mbps", "Bitrate variation (Mbps)"), ("qoe", "Independent QoE")]
fig, axes = plt.subplots(1, 5, figsize=(19, 4.5)); colors=["#e05a47","#65758b","#7fb68b","#79a9d1","#a0a0a0"]
for ax,(metric,title) in zip(axes,metrics):
 ax.bar([x[0] for x in policies],[x[1][metric] for x in policies],color=colors,width=.55); ax.set_title(title); ax.tick_params(axis='x',rotation=42); ax.grid(axis='y',alpha=.2); ax.axhline(0,color='#333',lw=.8)
fig.suptitle('StreamIQ 200-episode policy comparison',fontsize=15); fig.tight_layout(); fig.savefig(OUT/'policy_comparison_200ep.png',dpi=220); plt.close(fig)

for name in ['dqn_average_bitrate_mbps','dqn_rebuffer_seconds','dqn_total_bitrate_variation_mbps']:
 shutil.copy2(UP/'plots'/f'{name}.png', OUT/f'{name}.png')
shutil.copy2(UP/'plots'/'training/11/full.png', OUT/'training_seed11_full.png')
ablations=['full','without_switch_penalty','without_rebuffer_penalty','without_throughput_history','without_previous_bitrate','high_switch_penalty']
ablabels=['Full','No switch\npenalty','No rebuffer\npenalty','No throughput\nhistory','No previous\nbitrate','High switch\npenalty']
fig,axes=plt.subplots(1,5,figsize=(19,4.5))
for ax,(metric,title) in zip(axes,metrics):
 vals=[mean_policy(up,'dqn',':'+a)[metric] for a in ablations]
 ax.bar(ablabels,vals,color='#e3ad52',width=.6); ax.set_title(title); ax.tick_params(axis='x',rotation=35); ax.grid(axis='y',alpha=.2); ax.axhline(0,color='#333',lw=.8)
fig.suptitle('Upgraded StreamIQ DQN ablations',fontsize=15); fig.tight_layout(); fig.savefig(OUT/'dqn_ablation_comparison_200ep.png',dpi=220); plt.close(fig)

runtime=json.loads((UP/'runtime_preferences'/'runtime_preference_results.json').read_text())
mode_names=['smooth','balanced','quality']; labels=['Smooth','Balanced','Quality-first']
fig,axes=plt.subplots(1,4,figsize=(15,4.2)); rmetrics=[('average_bitrate_mbps','Bitrate (Mbps)'),('rebuffer_seconds','Rebuffering (s)'),('total_bitrate_variation_mbps','Variation (Mbps)'),('qoe','Independent QoE')]
for ax,(metric,title) in zip(axes,rmetrics):
 ax.bar(labels,[runtime[m][metric] for m in mode_names],color=['#6f9eae','#e3ad52','#e05a47'],width=.55); ax.set_title(title); ax.grid(axis='y',alpha=.2); ax.tick_params(axis='x',rotation=25); ax.axhline(0,color='#333',lw=.8)
fig.suptitle('Runtime preference adaptation from one upgraded checkpoint',fontsize=15); fig.tight_layout(); fig.savefig(OUT/'runtime_preference_adaptation.png',dpi=220); plt.close(fig)
print('generated', len(list(OUT.glob('*.png'))), 'top-level figures')
