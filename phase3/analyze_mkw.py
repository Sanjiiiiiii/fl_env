"""データ数で重み付けする Multi-Krum (run_mkw_sweep_gpu.sh) の集計。

(a) 攻撃なしの精度: FedAvg / Multi-Krum (均等平均) / Multi-Krum (加重平均) / Local
(b)(c) 攻撃ありの被害: 同じ攻撃者・同じ評価対象の「FedAvg 攻撃なし」との差 (pt) と、採用された悪意の人数 (/4)

  python analyze_mkw.py
"""
import glob
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../outputs/phase3_share_gpu")
R = {}
for p in glob.glob(D + "/fedper_*.json"):
    j = json.load(open(p))
    c = j["config"]
    if c.get("mal_select") != "share":
        continue
    R[(c["aggregator"], c["attack"], c["mal_share"], c.get("report_share", 0.0), c["seed"])] = \
        dict(j["final"], kept=j.get("mal_kept_mean", float("nan")))

SEEDS = [42, 43, 44]


def get(agg, atk, sh, rep, m):
    v = [R[(agg, atk, sh, rep, s)][m] if (agg, atk, sh, rep, s) in R else np.nan for s in SEEDS]
    return np.array(v, dtype=float)


print("(a) 攻撃なしの精度 (seed 平均。seed 別)")
for sh in [0.1, 0.4]:
    for m in ["mean_acc", "global_acc", "probe_acc"]:
        line = f"  評価対象: 攻撃者 {int(sh * 100)}% の組 | {m:10s}"
        for agg in ["fedavg", "multikrum", "multikrum_w", "multikrum_nw", "local"]:
            v = get(agg, "none", sh, 0.0, m)
            line += f" | {agg} {np.nanmean(v):.3f}"
        d1 = get("multikrum", "none", sh, 0.0, m) - get("fedavg", "none", sh, 0.0, m)
        d2 = get("multikrum_w", "none", sh, 0.0, m) - get("fedavg", "none", sh, 0.0, m)
        d3 = get("multikrum_nw", "none", sh, 0.0, m) - get("fedavg", "none", sh, 0.0, m)
        print(line + f" || MK−FedAvg {np.round(d1 * 100, 1)} / MKw−FedAvg {np.round(d2 * 100, 1)}"
              f" / MKnw−FedAvg {np.round(d3 * 100, 1)}")

print("\n(b)(c) 攻撃ありの被害 = FedAvg 攻撃なし − 各条件 (pt, seed 平均 [seed 別]) | 採用された悪意 (/4)")
conds = [("実際 10%", 0.1, 0.0), ("実際 10% + 申告 40%", 0.1, 0.4), ("実際 40%", 0.4, 0.0)]
for atk in ["none", "label_flip", "alie", "ipm"]:
    print(f"--- {atk}")
    for label, sh, rep in conds:
        base = get("fedavg", "none", sh, 0.0, "mean_acc")
        loc = get("local", "none", sh, 0.0, "mean_acc")
        line = f"  {label:20s}"
        for agg in ["fedavg", "multikrum", "multikrum_w", "multikrum_nw"]:
            if agg == "multikrum" and rep > 0:
                continue
            v = get(agg, atk, sh, rep, "mean_acc")
            if np.isnan(v).all():
                continue
            d = (base - v) * 100
            rel = np.nanmean((base - v) / (base - loc)) * 100
            k = get(agg, atk, sh, rep, "kept")
            ks = f" 悪意採用 {np.nanmean(k):.1f}" if not np.isnan(k).all() else ""
            line += f"\n      {agg:13s} {np.nanmean(d):+5.1f} {np.round(d, 1)} 余地比 {rel:+.0f}%{ks}"
        print(line)
