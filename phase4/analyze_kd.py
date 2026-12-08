"""KD の強さ (λ の上限) を変えた比較 (run_kd_gpu.sh) の集計と図。

  python analyze_kd.py   → 表を表示、図を ../outputs/phase4_kd/figs/ に保存

λmax 10 (公式) と KD なしは ../outputs/phase4_compare の DEFT-FL / DEFT-FL −KD を使う (どれも GPU)。
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

import plot_compare as pc  # フォントと配色の設定を共有 (読み込むと比較実験の図も作り直される)

HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = [os.path.join(HERE, "../outputs/phase4_compare"), os.path.join(HERE, "../outputs/phase4_kd")]
OUT = os.path.join(HERE, "../outputs/phase4_kd/figs")
os.makedirs(OUT, exist_ok=True)

LEVELS = ["KD なし", "λ≤0.1", "λ≤0.3", "λ≤1", "λ≤10 (公式)"]
ATKS = ["none", "label_flip", "alie", "ipm"]
SEEDS = [42, 43, 44]
METS = ["mean_acc", "worst_acc", "min_recall", "global_acc", "probe_acc"]

R = {}
for d in DIRS:
    for p in glob.glob(d + "/*.json"):
        j = json.load(open(p))
        c = j["config"]
        if not (c["algo"] == "gpfl" and c["aggregator"] == "multikrum_nw" and c["weighting"] == "score"
                and c["score_attack"] == "none"):
            continue
        lm = c.get("kd_lambda_max", 10.0)
        lev = "KD なし" if not c["kd"] else {10.0: "λ≤10 (公式)", 1.0: "λ≤1", 0.3: "λ≤0.3", 0.1: "λ≤0.1"}[lm]
        R[(lev, c["attack"], c["seed"])] = j


def vals(lev, atk, m="mean_acc"):
    return np.array([R[(lev, atk, s)]["final"][m] if (lev, atk, s) in R else np.nan for s in SEEDS], float)


def ms(v, scale=100, fmt="{:.1f}"):
    v = v[~np.isnan(v)] * scale
    if len(v) == 0:
        return "-"
    return fmt.format(v.mean()) + (f" ±{fmt.format(v.std(ddof=1))}" if len(v) > 1 else "") + ("" if len(v) == 3 else f" (n={len(v)})")


def pooled(a, b, m):
    d = np.concatenate([vals(a, k, m) - vals(b, k, m) for k in ATKS]) * 100
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return d, np.nan, np.nan, np.nan
    return d, d.mean(), d.std(ddof=1) / np.sqrt(len(d)), stats.ttest_1samp(d, 0).pvalue


print("件数:", {lev: sum(1 for k in R if k[0] == lev) for lev in LEVELS})
for m in METS:
    print(f"\n(1) {m} (%)")
    print(f"{'':14s} | " + " | ".join(f"{a:>12s}" for a in ATKS))
    for lev in LEVELS:
        print(f"{lev:14s} | " + " | ".join(f"{ms(vals(lev, a, m)):>12s}" for a in ATKS))

print("\n(2) KD なしとの差 (攻撃 4 条件 × seed 3 本の対応差, pt)")
for m in ["mean_acc", "min_recall", "global_acc", "probe_acc"]:
    print(f"  {m}")
    for lev in LEVELS[1:]:
        d, mu, se, p = pooled(lev, "KD なし", m)
        print(f"    {lev:12s} {mu:+.2f} ±{se:.2f}(se)  p={p:.3f}  n={len(d)}")

print("\n(3) λ の平均 (攻撃なし, クライアント・seed の平均): ラウンド 1 / 10 / 30 / 60")
for lev in LEVELS[1:]:
    L = [np.mean([np.mean(R[(lev, 'none', s)]['kd_lambda_per_round'][r]) for s in SEEDS if (lev, 'none', s) in R])
         for r in [0, 9, 29, 59]]
    print(f"  {lev:12s} " + " / ".join(f"{x:.2f}" for x in L))

print("\n(4) 選別を通った悪意 (/4, ラウンド平均)")
for lev in LEVELS:
    print(f"  {lev:12s} " + " | ".join(f"{a}: {ms(np.array([R[(lev, a, s)]['mal_kept_mean'] if (lev, a, s) in R else np.nan for s in SEEDS]), 1)}" for a in ATKS))

# ---------- 図 1: KD なしとの差 (攻撃条件をまとめて) ----------
plt = pc.plt
mets = [("mean_acc", "mean_acc"), ("min_recall", "min_recall (最も悪いクラスの再現率)"), ("global_acc", "global_acc")]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
fig.subplots_adjust(top=0.80)
ys = np.arange(len(LEVELS) - 1)[::-1]
for ax, (m, mt) in zip(axes, mets):
    for y, lev in zip(ys, LEVELS[1:]):
        d, mu, se, p = pooled(lev, "KD なし", m)
        if np.isnan(mu):
            continue
        lo, hi = mu - 1.96 * se, mu + 1.96 * se
        col = pc.C["orange"] if lo > 0 else (pc.C["blue"] if hi < 0 else pc.GRAY)
        ax.errorbar(mu, y, xerr=1.96 * se, fmt="o", ms=8, color=col, ecolor=col, elinewidth=2, mec="white", mew=1.2)
        ax.text(mu, y + 0.25, f"{mu:+.1f}", ha="center", fontsize=8.5, color=pc.TXT)
    ax.axvline(0, color=pc.TXT2, lw=1)
    ax.set_title(mt, loc="left")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(ys, LEVELS[1:])
axes[0].set_ylim(-0.5, len(ys) - 0.3)
fig.supxlabel("KD なしからの差 (pt, 右ほど良い)。棒は 95% 信頼区間。橙 = 有意に良い、青 = 有意に悪い、灰 = 有意差なし",
              fontsize=9, color=pc.TXT2)
fig.suptitle("DEFT-FL: KD の強さの上限 λmax を変えたときの差 (攻撃 4 条件 × seed 3 本の対応差, n=12)",
             x=0.01, ha="left", fontweight="bold")
pc.OUT = OUT
pc.save(fig, "figK1_kd_strength.png")

# ---------- 図 2: 攻撃ごとの mean_acc と λ の推移 ----------
COL = {"KD なし": pc.C["orange"], "λ≤0.1": pc.C["aqua"], "λ≤0.3": pc.C["yellow"], "λ≤1": pc.C["magenta"],
       "λ≤10 (公式)": pc.C["blue"]}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
ax = axes[0]
w = 0.16
for i, lev in enumerate(LEVELS):
    for k, a in enumerate(ATKS):
        v = vals(lev, a) * 100
        if np.isnan(v).all():
            continue
        x = k + (i - 2) * w
        ax.errorbar(x, np.nanmean(v), yerr=np.nanstd(v, ddof=1), fmt="o", ms=7, color=COL[lev], ecolor=COL[lev],
                    elinewidth=1.2, mec="white", mew=1, label=lev if k == 0 else None)
ax.set_xticks(range(len(ATKS)), [pc.ATK[a] for a in ATKS])
ax.set_ylabel("mean_acc (%) (seed 3 本の平均 ± 標準偏差)")
ax.set_title("攻撃ごとの mean_acc", loc="left")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.22))
ax = axes[1]
for lev in LEVELS[1:]:
    L = np.mean([[np.mean(x) for x in R[(lev, "none", s)]["kd_lambda_per_round"]] for s in SEEDS if (lev, "none", s) in R], axis=0)
    ax.plot(np.arange(1, len(L) + 1), L, color=COL[lev], lw=2)
    ax.annotate(lev, (len(L), L[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8.5, va="center")
ax.set_yscale("log")
ax.set_yticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
ax.minorticks_off()
ax.set_title("λ の推移 (攻撃なし, 対数目盛)", loc="left")
ax.set_xlabel("ラウンド")
ax.set_ylabel("λ (クライアント・seed の平均)")
ax.set_xlim(0, 75)
pc.save(fig, "figK2_by_attack_lambda.png")
