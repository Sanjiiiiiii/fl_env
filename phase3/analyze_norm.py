"""更新ノルムとデータ数の関係 (run_norm_sweep_gpu.sh の記録) の集計。

(1) FedAvg 攻撃なし: ラウンドごとに、データ数と更新ノルムの順位相関 (Spearman) を取る
(2) Multi-Krum 攻撃なし (攻撃者 40% の組): クライアントごとの採用率と、データ数・平均ノルムの関係
(3) 水増し申告 (multikrum_nw): 申告データ数から予想されるノルムと実際のノルムのずれで、水増しが見分けられるか

  python analyze_norm.py
"""
import glob
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../outputs/phase3_share_gpu")


def load(pat):
    return {json.load(open(p))["config"]["seed"]: json.load(open(p)) for p in glob.glob(os.path.join(D, pat))}


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


print("(1) FedAvg 攻撃なし: データ数と更新ノルムの順位相関 (ラウンドごと)")
for s, j in sorted(load("fedper_fedavg_none_a0.5_m4of20_s4?_share0.1.json").items()):
    sz = np.array(j["sizes"], float)
    N = np.array(j["update_norms_per_round"])
    rho = [spearman(sz, n) for n in N]
    logfit = np.polyfit(np.log(sz), np.log(N.mean(0)), 1)
    print(f"  seed {s}: ρ 平均 {np.mean(rho):+.2f} (R1 {rho[0]:+.2f}, R10 {rho[9]:+.2f}, R30 {rho[29]:+.2f}, R60 {rho[-1]:+.2f})"
          f" | ノルム ∝ データ数^{logfit[0]:.2f} | 最大/最小ノルム比 {N.mean(0).max() / N.mean(0).min():.1f}"
          f" (データ数比 {sz.max() / sz.min():.1f})")

print("\n(2) Multi-Krum 攻撃なし (攻撃者 40% の組): 採用率とデータ数・ノルム")
for s, j in sorted(load("fedper_multikrum_none_a0.5_m4of20_s4?_share0.4.json").items()):
    sz = np.array(j["sizes"], float)
    N = np.array(j["update_norms_per_round"]).mean(0)
    sel = np.zeros(len(sz))
    for r in j["selected_per_round"]:
        sel[r] += 1
    rate = sel / len(j["selected_per_round"])
    order = np.argsort(-sz)
    print(f"  seed {s}: ρ(データ数, 採用率) {spearman(sz, rate):+.2f} | ρ(ノルム, 採用率) {spearman(N, rate):+.2f}")
    print("    データの多い順 (データ数: 採用率): " + ", ".join(f"{int(sz[i])}:{rate[i]:.2f}" for i in order[:6])
          + " ... " + ", ".join(f"{int(sz[i])}:{rate[i]:.2f}" for i in order[-3:]))

print("\n(3) 水増し申告: 正直な 16 人で log ノルム ~ log データ数 を当てはめ、申告データ数からのずれ (残差) を見る")
for s, j in sorted(load("fedper_multikrum_nw_none_a0.5_m4of20_s4?_share0.1_rep0.4.json").items()):
    sz = np.array(j["sizes"], float)
    mal = j["mal_ids"]
    k = j["mal_weight"] / (1 - j["mal_weight"]) * (sz.sum() - sz[mal].sum()) / sz[mal].sum()
    rep = sz.copy()
    rep[mal] *= k
    N = np.array(j["update_norms_per_round"])
    ben = [i for i in range(len(sz)) if i not in mal]
    hits = []
    for n in N:
        a, b = np.polyfit(np.log(sz[ben]), np.log(n[ben]), 1)
        res = np.log(n) - (a * np.log(rep) + b)
        hits.append(len(set(np.argsort(res)[:4]) & set(mal)))
    print(f"  seed {s}: 申告 x{k:.1f}。残差が最も小さい (ノルムが申告に比べて小さすぎる) 4 人に攻撃者が入った数: "
          f"平均 {np.mean(hits):.2f}/4 (全ラウンドで 4/4: {np.mean(np.array(hits) == 4) * 100:.0f}%)")
