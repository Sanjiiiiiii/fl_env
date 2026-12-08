"""DEFT-FL (λ≤0.3) の集約の重みの比較 (run_weight_gpu.sh) の集計と図。

  python analyze_weight.py   → 表を表示、図を ../outputs/phase4_weight/figs/ に保存

スコアのみ (攻撃 4 条件) は ../outputs/phase4_kd の λ≤0.3 の結果を使う。FedAvg は ../outputs/phase4_compare (どれも GPU)。
"""
import glob
import json
import os

import numpy as np
from scipy import stats

import plot_compare as pc  # フォントと配色の設定を共有 (読み込むと比較実験の図も作り直される)

plt = pc.plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../outputs/phase4_weight/figs")
os.makedirs(OUT, exist_ok=True)
pc.OUT = OUT

W = {"score": "スコアのみ (公式)", "score_size": "スコア × データ数", "size": "データ数のみ"}
WS = list(W)
ATKS = ["none", "label_flip", "alie", "ipm", "spoof"]
SEEDS = [42, 43, 44]
METS = ["mean_acc", "worst_acc", "min_recall", "global_acc", "probe_acc"]

R = {}
for d in ["phase4_kd", "phase4_weight"]:
    for p in glob.glob(os.path.join(HERE, "../outputs", d) + "/*.json"):
        j = json.load(open(p))
        c = j["config"]
        if not (c["algo"] == "gpfl" and c["aggregator"] == "multikrum_nw" and c["kd"] and c.get("kd_lambda_max") == 0.3):
            continue
        atk = "spoof" if c["score_attack"] == "max" else c["attack"]
        R[(c["weighting"], atk, c["seed"])] = j


def vals(w, atk, m="mean_acc", key="final"):
    out = []
    for s in SEEDS:
        j = R.get((w, atk, s))
        v = None if j is None else (j[key][m] if key == "final" else j.get(m))
        out.append(np.nan if v is None else v)
    return np.array(out, float)


def ms(v, scale=100, fmt="{:.1f}"):
    v = v[~np.isnan(v)] * scale
    if len(v) == 0:
        return "-"
    return fmt.format(v.mean()) + (f" ±{fmt.format(v.std(ddof=1))}" if len(v) > 1 else "") + ("" if len(v) == 3 else f" (n={len(v)})")


def pooled(a, b, m, atks=ATKS[:4]):
    d = np.concatenate([vals(a, k, m) - vals(b, k, m) for k in atks]) * 100
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return d, np.nan, np.nan, np.nan
    return d, d.mean(), d.std(ddof=1) / np.sqrt(len(d)), stats.ttest_1samp(d, 0).pvalue


print("件数:", {w: sum(1 for k in R if k[0] == w) for w in WS})
for m in METS:
    print(f"\n(1) {m} (%)")
    print(f"{'':18s} | " + " | ".join(f"{a:>12s}" for a in ATKS))
    for w in WS:
        print(f"{W[w]:18s} | " + " | ".join(f"{ms(vals(w, a, m)):>12s}" for a in ATKS))
fa = pc.vals("FedAvg", "none") * 100
print(f"\n参考: FedAvg (攻撃なし) {fa.mean():.1f}, IPM {pc.vals('FedAvg', 'ipm').mean() * 100:.1f}")
for w in WS:
    d = vals(w, "none") * 100 - fa
    print(f"  {W[w]:18s} 攻撃なしで FedAvg との差 {d.mean():+.2f}  {np.round(d, 1)}")

print("\n(2) スコアのみとの差 (攻撃 4 条件 × seed 3 本の対応差, pt)")
for m in ["mean_acc", "min_recall", "global_acc", "probe_acc"]:
    print(f"  {m}")
    for w in WS[1:]:
        d, mu, se, p = pooled(w, "score", m)
        print(f"    {W[w]:18s} {mu:+.2f} ±{se:.2f}(se)  p={p:.3f}  n={len(d)}")
    d, mu, se, p = pooled("score_size", "size", m)
    print(f"    {'スコア×データ数 − データ数のみ':18s} {mu:+.2f} ±{se:.2f}(se)  p={p:.3f}  n={len(d)}")

print("\n(3) 悪意側の重みの合計 (選別前, ラウンド平均) / 選別を通った悪意 (/4)")
for w in WS:
    print(f"  {W[w]:18s} " + " | ".join(
        f"{a}: w {ms(vals(w, a, 'mal_weight_mean', 'top'), 1, '{:.2f}')} 採用 {ms(vals(w, a, 'mal_kept_mean', 'top'), 1, '{:.1f}')}"
        for a in ATKS))

print("\n(4) スコア偽装による低下 (Label-flip との seed 対応差, pt)")
for w in ["score", "score_size"]:
    print(f"  {W[w]:18s} {ms(vals(w, 'label_flip') - vals(w, 'spoof'), 100, '{:+.2f}')}")

# ---------- 図 1: 攻撃ごとの mean_acc / 悪意側の重み ----------
COL = {"score": pc.C["blue"], "score_size": pc.C["orange"], "size": pc.C["aqua"]}
MK = {"score": "o", "score_size": "s", "size": "D"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
ax = axes[0]
wd = 0.2
for i, w in enumerate(WS):
    for k, a in enumerate(ATKS):
        v = vals(w, a) * 100
        if np.isnan(v).all():
            continue
        ax.errorbar(k + (i - 1) * wd, np.nanmean(v), yerr=np.nanstd(v, ddof=1), fmt=MK[w], ms=7, color=COL[w],
                    ecolor=COL[w], elinewidth=1.2, mec="white", mew=1, label=W[w] if k == 0 else None)
ax.axhline(fa.mean(), color=pc.GRAY, lw=1, ls="--")
ax.text(len(ATKS) - 0.55, fa.mean() + 0.1, "FedAvg (攻撃なし)", color=pc.TXT2, fontsize=8.5, ha="right", va="bottom")
ax.set_xticks(range(len(ATKS)), [pc.ATK[a] for a in ATKS])
ax.set_ylabel("mean_acc (%) (seed 3 本の平均 ± 標準偏差)")
ax.set_title("DEFT-FL (λ≤0.3): 集約の重みごとの mean_acc", loc="left")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.27))
ax = axes[1]
labs = [("label_flip", "Label-flip"), ("spoof", "Label-flip\n+スコア偽装")]
for i, w in enumerate(WS):
    for k, (a, _) in enumerate(labs):
        v = vals(w, a, "mal_weight_mean", "top") * 100
        if np.isnan(v).all():
            continue
        x = k + (i - 1) * 0.25
        ax.bar(x, np.nanmean(v), width=0.22, color=COL[w], edgecolor="white", linewidth=2)
        ax.text(x, np.nanmean(v) + 0.6, f"{np.nanmean(v):.0f}", ha="center", fontsize=8.5, color=pc.TXT)
ax.axhline(20, color=pc.GRAY, lw=1, ls=":")
ax.text(1.42, 20.4, "人数比 4/20", color=pc.TXT2, fontsize=8.5, ha="right", va="bottom")
ax.set_xticks(range(len(labs)), [l for _, l in labs])
ax.set_ylabel("悪意側の重みの合計 (%) (選別前, ラウンド平均)")
ax.set_title("悪意側の重み (選別前)", loc="left")
ax.grid(axis="x", visible=False)
pc.save(fig, "figW1_weighting.png")

# ---------- 図 2: スコアのみとの差 ----------
mets = [("mean_acc", "mean_acc"), ("min_recall", "min_recall (最も悪いクラスの再現率)"), ("global_acc", "global_acc")]
comps = [("スコア × データ数", "score_size", "score"), ("データ数のみ", "size", "score")]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.0), sharey=True)
fig.subplots_adjust(top=0.74)
for ax, (m, mt) in zip(axes, mets):
    for y, (name, a, b) in zip([1, 0], comps):
        d, mu, se, p = pooled(a, b, m)
        lo, hi = mu - 1.96 * se, mu + 1.96 * se
        col = pc.C["orange"] if lo > 0 else (pc.C["blue"] if hi < 0 else pc.GRAY)
        ax.errorbar(mu, y, xerr=1.96 * se, fmt="o", ms=8, color=col, ecolor=col, elinewidth=2, mec="white", mew=1.2)
        ax.text(mu, y + 0.25, f"{mu:+.1f}", ha="center", fontsize=8.5, color=pc.TXT)
    ax.axvline(0, color=pc.TXT2, lw=1)
    ax.set_title(mt, loc="left")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks([1, 0], [c[0] for c in comps])
axes[0].set_ylim(-0.5, 1.6)
fig.supxlabel("スコアのみ (公式) からの差 (pt, 右ほど良い)。棒は 95% 信頼区間。橙 = 有意に良い、青 = 有意に悪い、灰 = 有意差なし",
              fontsize=9, color=pc.TXT2, y=-0.08)
fig.suptitle("DEFT-FL (λ≤0.3): 重みを替えたときの差 (攻撃 4 条件 × seed 3 本の対応差, n=12)", x=0.01, ha="left", fontweight="bold")
pc.save(fig, "figW2_vs_score.png")
