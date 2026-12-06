"""DEFT-FL とベースラインの比較 (run_compare_gpu.sh) の集計。

  python analyze_compare.py

(1) 手法 × 攻撃ごとの最終値 (seed 3 本の平均 ± 標準偏差)
(2) 攻撃による被害: 同じ手法・同じ seed の「攻撃なし」からの mean_acc の低下 (pt)
(3) 攻撃なしでの、FedAvg (FedPer) との seed 対応差
(4) スコアを使う手法: 悪意側の重み (選別前) と、選別で採用された悪意の人数
"""
import glob
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../outputs/phase4_compare")

LABEL = {
    ("fedper", "local", 0, "size"): "Local",
    ("fedper", "fedavg", 0, "size"): "FedAvg",
    ("gpfl", "fedavg", 0, "size"): "GPFL",
    ("fedper", "multikrum", 0, "size"): "Multi-Krum",
    ("fedper", "fedavg", 1, "score"): "FedKPer",
    ("gpfl", "multikrum_nw", 1, "score"): "DEFT-FL",
    ("fedper", "multikrum_nw", 1, "score"): "DEFT-FL(FedPer)",
    ("gpfl", "multikrum_nw", 0, "score"): "-KD",
    ("gpfl", "multikrum_nw", 1, "size"): "-スコア重み",
    ("gpfl", "multikrum", 1, "score"): "普通のMK",
}
ORDER = list(LABEL.values())
ATTACKS = ["none", "label_flip", "alie", "ipm", "spoof"]
SEEDS = [42, 43, 44]

R = {}
for p in glob.glob(D + "/*.json"):
    j = json.load(open(p))
    c = j["config"]
    lab = LABEL.get((c["algo"], c["aggregator"], c["kd"], c["weighting"]))
    if lab is None:
        continue
    atk = "spoof" if c["score_attack"] == "max" else c["attack"]
    R[(lab, atk, c["seed"])] = dict(j["final"], malw=j.get("mal_weight_mean"), kept=j.get("mal_kept_mean"))


def vals(lab, atk, m):
    return np.array([R[(lab, atk, s)][m] if (lab, atk, s) in R and R[(lab, atk, s)][m] is not None
                     else np.nan for s in SEEDS], dtype=float)


def ms(v, scale=1.0, fmt="{:.3f}"):
    v = v[~np.isnan(v)] * scale
    if len(v) == 0:
        return "-"
    s = fmt.format(v.mean())
    return s + (f" ±{fmt.format(v.std(ddof=1))}" if len(v) > 1 else "") + ("" if len(v) == 3 else f" (n={len(v)})")


for m in ["mean_acc", "worst_acc", "min_recall", "global_acc", "probe_acc"]:
    print(f"\n(1) {m}")
    print(f"{'手法':16s} | " + " | ".join(f"{a:>13s}" for a in ATTACKS))
    for lab in ORDER:
        print(f"{lab:16s} | " + " | ".join(f"{ms(vals(lab, a, m)):>13s}" for a in ATTACKS))

print("\n(2) 攻撃による mean_acc の低下 (同じ手法の攻撃なしとの seed 対応差, pt)")
print(f"{'手法':16s} | " + " | ".join(f"{a:>13s}" for a in ATTACKS[1:]))
for lab in ORDER:
    base = vals(lab, "none", "mean_acc")
    print(f"{lab:16s} | " + " | ".join(
        f"{ms(base - vals(lab, a, 'mean_acc'), 100, '{:+.1f}'):>13s}" for a in ATTACKS[1:]))

print("\n(3) 攻撃なしでの FedAvg との差 (seed 対応差, pt) [seed 別]")
for m in ["mean_acc", "min_recall", "global_acc", "probe_acc"]:
    base = vals("FedAvg", "none", m)
    print(f"  {m}")
    for lab in ORDER:
        d = (vals(lab, "none", m) - base) * 100
        print(f"    {lab:16s} {ms(d / 100, 100, '{:+.1f}'):>12s}  {np.round(d, 1)}")

print("\n(4) 悪意側の重みの合計 (選別前, 平均) / 採用された悪意 (/4)")
for lab in ["FedKPer", "DEFT-FL", "DEFT-FL(FedPer)", "-KD", "普通のMK", "-スコア重み", "Multi-Krum"]:
    print(f"  {lab:16s} " + " | ".join(
        f"{a}: w {ms(vals(lab, a, 'malw'), 1, '{:.2f}')} 採用 {ms(vals(lab, a, 'kept'), 1, '{:.1f}')}"
        for a in ATTACKS))
