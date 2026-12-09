"""適応的な水増し攻撃とノルムの上限 (run_adaptive_gpu.sh) の集計と図。

  python analyze_adaptive.py   → 表を表示、図を ../outputs/phase4_adaptive/figs/ に保存

すべて DEFT-FL (水増し検出あり)、攻撃者 4 人の実データ 10%。
被害 = 同じ seed (同じ攻撃者) の「検出なし・水増しなし・攻撃なし」(../outputs/phase4_sizecheck) からの mean_acc 低下 (pt)。
適応的でない水増し・上限なしは ../outputs/phase4_sizecheck の結果を使う。
"""
import glob
import json
import os

import numpy as np
from scipy import stats

import plot_compare as pc  # フォントと配色の設定を共有 (読み込むと比較実験の図も作り直される)

plt = pc.plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../outputs/phase4_adaptive/figs")
os.makedirs(OUT, exist_ok=True)
pc.OUT = OUT
SEEDS = [42, 43, 44]
CLIPS = [0.0, 3.0, 2.0]
CLIPN = {0.0: "上限なし", 3.0: "上限 中央値×3", 2.0: "上限 中央値×2"}

R = {}
for d in ["phase4_sizecheck", "phase4_adaptive"]:
    for p in glob.glob(os.path.join(HERE, "../outputs", d) + "/*.json"):
        j = json.load(open(p))
        c = j["config"]
        if not (c["algo"] == "gpfl" and c["aggregator"] == "multikrum_nw" and c.get("kd_lambda_max") == 0.3
                and c["weighting"] == "size" and c["mal_select"] == "share"):
            continue
        R[(c.get("size_check", 0), c.get("adaptive", 0) if c["report_share"] > 0 else 0, c["report_share"],
           c["attack"], c.get("norm_clip", 0.0), c["seed"])] = j


def v(sc, ad, rep, atk, clip, m="mean_acc", top=False):
    out = []
    for s in SEEDS:
        j = R.get((sc, ad, rep, atk, clip, s))
        x = None if j is None else (j.get(m) if top else j["final"].get(m))
        out.append(np.nan if x is None else x)
    return np.array(out, float)


def ms(x, scale=100, fmt="{:.1f}"):
    x = x[~np.isnan(x)] * scale
    if len(x) == 0:
        return "-"
    return fmt.format(x.mean()) + (f" ±{fmt.format(x.std(ddof=1))}" if len(x) > 1 else "")


def clip_stats(sc, ad, rep, atk, clip):
    """ノルムを切られた人数 (ラウンド平均): 悪意 / 正直。"""
    mal, hon = [], []
    for s in SEEDS:
        j = R.get((sc, ad, rep, atk, clip, s))
        if j is None or not j.get("clipped_per_round"):
            continue
        m = set(j["mal_ids"])
        mal.append(np.mean([len([i for i in c if i in m]) for c in j["clipped_per_round"]]))
        hon.append(np.mean([len([i for i in c if i not in m]) for c in j["clipped_per_round"]]))
    return (np.mean(mal), np.mean(hon)) if mal else (np.nan, np.nan)


base = v(0, 0, 0.0, "none", 0.0)
print("件数:", len(R))
print(f"\n被害 = 検出なし・水増しなし・攻撃なし ({ms(base)}) からの mean_acc 低下 (pt)")
print(f"{'更新':10s} {'申告':>4s} {'攻撃者':>6s} {'防御':>14s} | {'mean_acc':>10s} {'被害':>10s} {'global':>10s} {'min_recall':>10s}"
      f" | {'悪意の重み':>8s} {'選別通過/4':>9s} {'上限で切られた 悪意/正直':>22s}")
rows = []
for atk in ["none", "label_flip"]:
    for rep in [0.0, 0.3, 0.4]:
        for ad in ([0] if rep == 0 else [0, 1]):
            for clip in CLIPS:
                x = v(1, ad, rep, atk, clip)
                if np.isnan(x).all():
                    continue
                cm, ch = clip_stats(1, ad, rep, atk, clip)
                name = "水増しなし" if rep == 0 else ("適応的" if ad else "水増しのみ")
                print(f"{atk:10s} {rep:4.1f} {name:>6s} {CLIPN[clip]:>14s} | {ms(x):>10s} {ms(base - x, 100, '{:+.1f}'):>10s}"
                      f" {ms(v(1, ad, rep, atk, clip, 'global_acc')):>10s} {ms(v(1, ad, rep, atk, clip, 'min_recall')):>10s}"
                      f" | {ms(v(1, ad, rep, atk, clip, 'mal_weight_post_mean', True), 100, '{:.0f}'):>8s}"
                      f" {ms(v(1, ad, rep, atk, clip, 'mal_kept_mean', True), 1):>9s}"
                      f" {cm:>10.2f} / {ch:.2f}")

print("\n上限の効果: 適応的な攻撃 (申告 30/40%, 正直・Label-flip) で 上限あり − なし (seed 対応差, pt)")
for clip in [3.0, 2.0]:
    d = np.concatenate([(v(1, 1, r, a, clip) - v(1, 1, r, a, 0.0)) * 100 for r in [0.3, 0.4] for a in ["none", "label_flip"]])
    d = d[~np.isnan(d)]
    print(f"  {CLIPN[clip]}: {d.mean():+.2f} ±{d.std(ddof=1) / np.sqrt(len(d)):.2f}(se) p={stats.ttest_1samp(d, 0).pvalue:.3f} n={len(d)}")
print("上限のコスト: 水増しなし (正直・Label-flip) で 上限あり − なし")
for clip in [3.0, 2.0]:
    for m in ["mean_acc", "global_acc", "min_recall"]:
        d = np.concatenate([(v(1, 0, 0.0, a, clip, m) - v(1, 0, 0.0, a, 0.0, m)) * 100 for a in ["none", "label_flip"]])
        d = d[~np.isnan(d)]
        print(f"  {CLIPN[clip]} {m:10s}: {d.mean():+.2f} ±{d.std(ddof=1) / np.sqrt(len(d)):.2f}(se) p={stats.ttest_1samp(d, 0).pvalue:.3f} n={len(d)}")
print("適応的 − 水増しのみ (上限なし, seed 対応差, pt)")
for atk in ["none", "label_flip"]:
    for rep in [0.3, 0.4]:
        d = (v(1, 0, rep, atk, 0.0) - v(1, 1, rep, atk, 0.0)) * 100
        print(f"  {atk:10s} 申告 {rep}: 被害の増加 {np.nanmean(d):+.2f} {np.round(d, 1)}")

# ---------- 図: 条件ごとの被害 ----------
COL = {0.0: pc.GRAY, 3.0: pc.C["blue"], 2.0: pc.C["orange"]}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
groups = [("水増しなし", 0, 0.0), ("水増しのみ\n申告 30%", 0, 0.3), ("水増しのみ\n申告 40%", 0, 0.4),
          ("適応的\n申告 30%", 1, 0.3), ("適応的\n申告 40%", 1, 0.4)]
for ax, (atk, name) in zip(axes, [("none", "攻撃者の更新: 正直"), ("label_flip", "攻撃者の更新: Label-flip")]):
    for g, (gl, ad, rep) in enumerate(groups):
        for i, clip in enumerate(CLIPS):
            x = (base - v(1, ad, rep, atk, clip)) * 100
            if np.isnan(x).all():
                continue
            xx = g + (i - 1) * 0.24
            ax.errorbar(xx, np.nanmean(x), yerr=np.nanstd(x, ddof=1), fmt="o", ms=7, color=COL[clip], ecolor=COL[clip],
                        elinewidth=1.2, mec="white", mew=1, label=CLIPN[clip] if g == 0 else None)
    ax.axhline(0, color=pc.TXT2, lw=1)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_title(name, loc="left")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("mean_acc の低下 (pt)\n(検出なし・水増しなし・攻撃なしから)")
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("適応的な水増し攻撃とノルムの上限 (DEFT-FL + 水増し検出, 攻撃者の実データ 10%, seed 3 本の平均 ± 標準偏差)",
             x=0.01, ha="left", fontweight="bold")
pc.save(fig, "figA1_adaptive.png")
