"""DEFT-FL 比較実験 (run_compare_gpu.sh) の図を作る。

  python plot_compare.py      → ../outputs/phase4_compare/figs/*.png

fig1_tradeoff   : 攻撃なしの精度 × IPM 下の精度 (堅牢さと平時の精度の両立)
fig2_by_attack  : 攻撃ごとの mean_acc (手法別, seed 3 本の平均 ± 標準偏差)
fig3_ablation   : 部品を外した / 替えたときの差 (seed 対応差, 攻撃条件をまとめて, ±標準誤差)
fig4_curves     : ラウンドごとの mean_acc (攻撃なし / IPM)
fig5_mechanism  : KD の λ の推移、選別を通った悪意の人数 (Label-flip)
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "../outputs/phase4_compare")
OUT = os.path.join(D, "figs")
os.makedirs(OUT, exist_ok=True)

for fp in ["/mnt/c/Windows/Fonts/meiryo.ttc", "/mnt/c/Windows/Fonts/YuGothM.ttc"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break

TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
C = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac", green="#008a17")
GRAY = "#9c9c9c"
plt.rcParams.update({
    "axes.edgecolor": GRAY, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "figure.dpi": 150, "savefig.bbox": "tight",
})

LABEL = {
    ("fedper", "local", 0, "size"): "Local",
    ("fedper", "fedavg", 0, "size"): "FedAvg",
    ("gpfl", "fedavg", 0, "size"): "GPFL",
    ("fedper", "multikrum", 0, "size"): "Multi-Krum",
    ("fedper", "fedavg", 1, "score"): "FedKPer",
    ("gpfl", "multikrum_nw", 1, "score"): "DEFT-FL",
    ("fedper", "multikrum_nw", 1, "score"): "DEFT-FL(FedPer)",
    ("gpfl", "multikrum_nw", 0, "score"): "DEFT-FL −KD",
    ("gpfl", "multikrum_nw", 1, "size"): "DEFT-FL −スコア重み",
    ("gpfl", "multikrum", 1, "score"): "DEFT-FL 普通のMK",
}
ORDER = [l for l in LABEL.values() if l != "Local"]
ATK = {"none": "攻撃なし", "label_flip": "Label-flip", "alie": "ALIE", "ipm": "IPM", "spoof": "Label-flip\n+スコア偽装"}
SEEDS = [42, 43, 44]
# 提案系は色、ベースラインは灰色
COLOR = {"DEFT-FL": C["blue"], "DEFT-FL −KD": C["orange"], "DEFT-FL −スコア重み": C["aqua"],
         "DEFT-FL 普通のMK": C["magenta"], "DEFT-FL(FedPer)": C["yellow"]}
MARK = {"FedAvg": "s", "GPFL": "D", "Multi-Krum": "^", "FedKPer": "v"}

R, H = {}, {}
for p in glob.glob(D + "/*.json"):
    j = json.load(open(p))
    c = j["config"]
    lab = LABEL.get((c["algo"], c["aggregator"], c["kd"], c["weighting"]))
    if lab is None:
        continue
    atk = "spoof" if c["score_attack"] == "max" else c["attack"]
    R[(lab, atk, c["seed"])] = j
    H[(lab, atk, c["seed"])] = pd.read_csv(p[:-5] + ".csv")


def vals(lab, atk, m="mean_acc"):
    return np.array([R[(lab, atk, s)]["final"][m] if (lab, atk, s) in R else np.nan for s in SEEDS], float)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(fig)
    print("saved", name)


# ---------- fig1: 平時の精度 × IPM 下の精度 (縦軸を 2 段に分ける) ----------
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.6, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[2.4, 1], hspace=0.08))
offs = {"FedAvg": (8, 0, "left"), "GPFL": (8, 0, "left"), "FedKPer": (8, 0, "left"), "Multi-Krum": (0, 13, "center"),
        "DEFT-FL": (9, -9, "left"), "DEFT-FL −KD": (9, 7, "left"), "DEFT-FL −スコア重み": (9, -7, "left"),
        "DEFT-FL 普通のMK": (0, 13, "center"), "DEFT-FL(FedPer)": (-9, -9, "right")}
for lab in ORDER:
    x, y = vals(lab, "none") * 100, vals(lab, "ipm") * 100
    col = COLOR.get(lab, GRAY)
    for a_ in (ax, ax2):
        a_.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1), yerr=y.std(ddof=1), fmt=MARK.get(lab, "o"), ms=8,
                    color=col, ecolor=col, elinewidth=1, alpha=1, capsize=0, mec="white", mew=1.5, zorder=3)
    dx, dy, ha = offs[lab]
    (ax if y.mean() > 60 else ax2).annotate(lab, (x.mean(), y.mean()), xytext=(dx, dy), textcoords="offset points",
                                              fontsize=9, color=TXT, ha=ha, va="center")
loc = vals("Local", "none").mean() * 100
ax.axhline(loc, color=GRAY, lw=1, ls="--")
ax.text(88.9, loc + 0.15, "Local (連合なし) の精度", color=TXT2, fontsize=8.5, ha="right", va="bottom")
ax.set_ylim(81.5, 88)
ax2.set_ylim(20, 46)
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="x", length=0)
for a_, yy in ((ax, 0), (ax2, 1)):
    a_.plot([0, 0.015], [yy - 0.015, yy + 0.015], transform=a_.transAxes, color=GRAY, clip_on=False, lw=1)
ax2.set_xlabel("攻撃なしの mean_acc (%)")
fig.supylabel("IPM 攻撃下の mean_acc (%)  (縦軸は途中を省略)", fontsize=10)
ax.set_title("平時の精度と IPM への堅牢さ (右上ほど良い, seed 3 本の平均 ± 標準偏差)", loc="left")
ax.set_xlim(83.2, 89.2)
save(fig, "fig1_tradeoff.png")

# ---------- fig2: 攻撃ごとの mean_acc ----------
atks = ["none", "label_flip", "alie", "ipm", "spoof"]
fig, axes = plt.subplots(1, 5, figsize=(14, 4.6), sharey=True,
                         gridspec_kw=dict(width_ratios=[1, 1, 1, 1.6, 1]))
ypos = np.arange(len(ORDER))[::-1]
for ax, a in zip(axes, atks):
    for yy, lab in zip(ypos, ORDER):
        v = vals(lab, a) * 100
        if np.isnan(v).all():
            continue
        col = COLOR.get(lab, GRAY)
        ax.errorbar(v.mean(), yy, xerr=v.std(ddof=1), fmt=MARK.get(lab, "o"), ms=7, color=col,
                    ecolor=col, elinewidth=1.2, mec="white", mew=1.2)
        ax.text(v.mean(), yy + 0.32, f"{v.mean():.1f}", ha="center", fontsize=7.5, color=TXT2)
    ax.axvline(vals("FedAvg", "none").mean() * 100, color=GRAY, lw=0.8, ls=":")
    ax.set_title(ATK[a].replace("\n", " "), loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim((20, 92) if a == "ipm" else (80, 90))
axes[0].set_yticks(ypos, ORDER)
axes[0].set_ylim(-0.6, len(ORDER) - 0.3)
fig.supxlabel("mean_acc (%)  — 点線は FedAvg の攻撃なし、IPM の欄だけ横軸の範囲が広い", fontsize=9, color=TXT2)
fig.suptitle("攻撃ごとの mean_acc (seed 3 本の平均 ± 標準偏差)", x=0.01, ha="left", fontweight="bold")
save(fig, "fig2_by_attack.png")

# ---------- fig3: アブレーション (seed 対応差) ----------
A4 = ["none", "label_flip", "alie", "ipm"]
COMP = [
    ("KD を外す", "DEFT-FL −KD", "DEFT-FL", A4 + ["spoof"]),
    ("スコア重み → データ数重み", "DEFT-FL −スコア重み", "DEFT-FL", A4),
    ("選別を普通の MK に", "DEFT-FL 普通のMK", "DEFT-FL", A4 + ["spoof"]),
    ("土台を FedPer に", "DEFT-FL(FedPer)", "DEFT-FL", A4 + ["spoof"]),
]
mets = [("mean_acc", "mean_acc"), ("min_recall", "min_recall (最も悪いクラスの再現率)"), ("global_acc", "global_acc")]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
fig.subplots_adjust(top=0.82)
for ax, (m, mt) in zip(axes, mets):
    for i, (name, a, b, at) in enumerate(COMP):
        d = np.concatenate([vals(a, k, m) - vals(b, k, m) for k in at]) * 100
        d = d[~np.isnan(d)]
        mu, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        y = len(COMP) - 1 - i
        col = C["orange"] if mu - 1.96 * se > 0 else (C["blue"] if mu + 1.96 * se < 0 else GRAY)
        ax.errorbar(mu, y, xerr=1.96 * se, fmt="o", ms=8, color=col, ecolor=col, elinewidth=2, mec="white", mew=1.2)
        ax.text(mu, y + 0.25, f"{mu:+.1f}", ha="center", fontsize=8.5, color=TXT)
    ax.axvline(0, color=TXT2, lw=1)
    ax.set_title(mt, loc="left")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(COMP))[::-1], [c[0] for c in COMP])
axes[0].set_ylim(-0.5, len(COMP) - 0.3)
fig.supxlabel("DEFT-FL からの差 (pt, 右ほど良い)。棒は 95% 信頼区間。橙 = 有意に良くなる、青 = 有意に悪くなる、灰 = 有意差なし", fontsize=9, color=TXT2)
fig.suptitle("DEFT-FL の部品を外す / 替えたときの差 (seed と攻撃条件を対応させた差, n=12〜15)", x=0.01, ha="left", fontweight="bold")
save(fig, "fig3_ablation.png")

# ---------- fig4: ラウンドごとの mean_acc ----------
CUR = [("FedAvg", GRAY, "s", "--"), ("GPFL", GRAY, "D", ":"), ("Multi-Krum", "#5a5a5a", "^", "-"),
       ("FedKPer", C["green"], "v", "-"), ("DEFT-FL", C["blue"], "o", "-"), ("DEFT-FL −KD", C["orange"], "o", "-")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
for ax, a in zip(axes, ["none", "ipm"]):
    for lab, col, mk, ls in CUR:
        dfs = [H[(lab, a, s)] for s in SEEDS if (lab, a, s) in H]
        r = dfs[0]["round"].values
        y = np.mean([df["mean_acc"].values for df in dfs], axis=0) * 100
        ax.plot(r, y, color=col, lw=2, ls=ls, marker=mk, ms=5, mec="white", mew=1)
    ax.set_title(ATK[a], loc="left")
    ax.set_xlabel("ラウンド")
    ax.set_xlim(0, 62)
axes[0].set_ylabel("mean_acc (%) (seed 3 本の平均)")
axes[0].set_ylim(55, 92)
axes[1].set_ylim(0, 92)
fig.legend([plt.Line2D([], [], color=c, lw=2, ls=ls, marker=mk) for _, c, mk, ls in CUR], [c[0] for c in CUR],
           loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.05))
fig.suptitle("ラウンドごとの mean_acc", x=0.01, y=1.08, ha="left", fontweight="bold")
save(fig, "fig4_curves.png")

# ---------- fig5: 仕組み (λ の推移, 選別を通った悪意) ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
for lab, col in [("DEFT-FL", C["blue"]), ("FedKPer", C["green"])]:
    L = np.mean([[np.mean(x) for x in R[(lab, "none", s)]["kd_lambda_per_round"]] for s in SEEDS], axis=0)
    ax.plot(np.arange(1, len(L) + 1), L, color=col, lw=2)
    ax.annotate(lab, (len(L), L[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8.5, va="center")
ax.set_title("KD の強さ λ = min(1 / CE(教師), 10) の推移 (攻撃なし)", loc="left")
ax.set_xlabel("ラウンド")
ax.set_ylabel("λ (クライアント・seed の平均)")
ax.set_xlim(0, 70)
ax.set_ylim(0, None)
ax = axes[1]
for lab, col in [("DEFT-FL", C["blue"]), ("DEFT-FL(FedPer)", C["yellow"]), ("DEFT-FL 普通のMK", C["magenta"])]:
    for a, ls in [("label_flip", "-"), ("spoof", "--")]:
        K = np.mean([R[(lab, a, s)]["mal_kept_per_round"] for s in SEEDS], axis=0)
        k = pd.Series(K).rolling(5, min_periods=1).mean().values
        ax.plot(np.arange(1, len(k) + 1), k, color=col, lw=2, ls=ls)
    ax.annotate(lab, (len(k), k[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8.5, va="center")
ax.set_title("選別を通った攻撃者の人数 (Label-flip, 4 人中, 5 ラウンド移動平均)", loc="left")
ax.set_xlabel("ラウンド")
ax.set_ylabel("人数")
ax.set_ylim(0, 4.2)
ax.set_xlim(0, 78)
ax.legend([plt.Line2D([], [], color=TXT2, lw=2, ls="-"), plt.Line2D([], [], color=TXT2, lw=2, ls="--")],
          ["Label-flip", "Label-flip + スコア偽装"], frameon=False, loc="lower left", fontsize=8.5)
save(fig, "fig5_mechanism.png")
