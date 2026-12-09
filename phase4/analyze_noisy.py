"""ラベルノイズのある正直なクライアントを混ぜた実験 (run_noisy_gpu.sh) の集計と図。

  python analyze_noisy.py   → 表を表示、図を ../outputs/phase4_noisy/figs/ に保存

ノイズなし (ノイズ率 0) の DEFT-FL は ../outputs/phase4_weight / phase4_kd の攻撃なしの結果を使う。
"""
import glob
import json
import os

import numpy as np
from scipy import stats

import plot_compare as pc  # フォントと配色の設定を共有 (読み込むと比較実験の図も作り直される)

plt = pc.plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../outputs/phase4_noisy/figs")
os.makedirs(OUT, exist_ok=True)
pc.OUT = OUT

W = {"score": "スコアのみ", "score_size": "スコア × データ数", "size": "データ数のみ"}
AGG = {"multikrum_nw": "DEFT-FL (向きで選ぶ MK)", "fedavg": "選別なし (重み付き平均のみ)"}
RATES = [0.0, 0.4, 0.8]
SEEDS = [42, 43, 44]

R = {}
for d in ["phase4_kd", "phase4_weight", "phase4_noisy"]:
    for p in glob.glob(os.path.join(HERE, "../outputs", d) + "/*.json"):
        j = json.load(open(p))
        c = j["config"]
        if not (c["algo"] == "gpfl" and c["kd"] and c.get("kd_lambda_max") == 0.3 and c["attack"] == "none"
                and c["score_attack"] == "none"):
            continue
        rate = c["noise_rate"] if c.get("noisy_clients", 0) > 0 else 0.0
        f = j["final"]
        if rate == 0.0:
            f = dict(f, clean_mean_acc=f["mean_acc"])
        R[(c["aggregator"], c["weighting"], rate, c["seed"])] = dict(j, final=f)


def vals(agg, w, rate, m, top=False):
    out = []
    for s in SEEDS:
        j = R.get((agg, w, rate, s))
        v = None if j is None else (j.get(m) if top else j["final"].get(m))
        out.append(np.nan if v is None else v)
    return np.array(out, float)


def ms(v, scale=100, fmt="{:.1f}"):
    v = v[~np.isnan(v)] * scale
    if len(v) == 0:
        return "-"
    return fmt.format(v.mean()) + (f" ±{fmt.format(v.std(ddof=1))}" if len(v) > 1 else "")


print("件数:", len(R))
for agg in AGG:
    print(f"\n=== {AGG[agg]} ===")
    print(f"{'重み':14s} {'ノイズ率':>6s} | {'mean_acc':>10s} {'clean_mean':>10s} {'noisy_mean':>10s} {'global':>10s} {'probe':>10s}"
          f" | {'ノイズ側の重み':>12s} {'(データ比率)':>10s} {'選別を通過/4':>10s}")
    for w in W:
        for r in RATES:
            if np.isnan(vals(agg, w, r, "mean_acc")).all():
                continue
            print(f"{W[w]:14s} {r:6.1f} | " + " ".join(f"{ms(vals(agg, w, r, m)):>10s}" for m in
                  ["mean_acc", "clean_mean_acc", "noisy_mean_acc", "global_acc", "probe_acc"])
                  + f" | {ms(vals(agg, w, r, 'noisy_weight_mean', True)):>12s} {ms(vals(agg, w, r, 'noisy_share', True)):>10s}"
                  + f" {ms(vals(agg, w, r, 'noisy_kept_mean', True), 1):>10s}")

print("\nスコア × データ数 − データ数のみ (seed 対応差, pt)")
for agg in AGG:
    for m in ["mean_acc", "clean_mean_acc", "noisy_mean_acc", "global_acc", "probe_acc"]:
        parts = []
        allv = []
        for r in [0.4, 0.8]:
            d = (vals(agg, "score_size", r, m) - vals(agg, "size", r, m)) * 100
            allv.append(d)
            parts.append(f"r{r}: {np.nanmean(d):+.2f} {np.round(d, 1)}")
        a = np.concatenate(allv)
        a = a[~np.isnan(a)]
        p = stats.ttest_1samp(a, 0).pvalue if len(a) > 1 else np.nan
        print(f"  {AGG[agg][:10]:12s} {m:15s} " + " | ".join(parts) + f" | まとめて {a.mean():+.2f} (p={p:.3f}, n={len(a)})")

# ---------- 図 1: ノイズ率ごとの精度 (ノイズのない正直なクライアント / 全体) ----------
COL = {"score": pc.C["blue"], "score_size": pc.C["orange"], "size": pc.C["aqua"]}
MK = {"score": "o", "score_size": "s", "size": "D"}
mets = [("clean_mean_acc", "ノイズのない正直なクライアントの mean_acc"), ("global_acc", "global_acc (共通テストデータ)")]
fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True)
for row, (m, mt) in enumerate(mets):
    for col, agg in enumerate(AGG):
        ax = axes[row, col]
        for i, w in enumerate(W):
            xs, ys, es = [], [], []
            for r in RATES:
                v = vals(agg, w, r, m) * 100
                if np.isnan(v).all():
                    continue
                xs.append(r + (i - 1) * 0.015)
                ys.append(np.nanmean(v))
                es.append(np.nanstd(v, ddof=1))
            if not xs:
                continue
            ax.errorbar(xs, ys, yerr=es, color=COL[w], marker=MK[w], ms=7, lw=2, elinewidth=1.2, mec="white", mew=1,
                        label=W[w])
        ax.set_title(f"{AGG[agg]}: {mt}" if row == 0 else mt, loc="left", fontsize=10)
        ax.set_xticks(RATES, ["0 (ノイズなし)", "0.4", "0.8"])
        if col == 0:
            ax.set_ylabel("%")
for ax in axes[1]:
    ax.set_xlabel("ノイズのある 4 人のラベルノイズ率")
axes[0, 0].legend(frameon=False, fontsize=9)
fig.suptitle("ラベルノイズのある正直なクライアントを 4 人混ぜたとき (攻撃なし, seed 3 本の平均 ± 標準偏差)",
             x=0.01, ha="left", fontweight="bold")
fig.text(0.01, -0.01, "選別なしのノイズ率 0 は実験していない", fontsize=8.5, color=pc.TXT2)
pc.save(fig, "figN1_accuracy.png")

# ---------- 図 2: ノイズのあるクライアントの重みと選別 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
labels, k = [], 0
for agg in AGG:
    for r in [0.4, 0.8]:
        for i, w in enumerate(W):
            v = vals(agg, w, r, "noisy_weight_mean", True) * 100
            if np.isnan(v).all():
                continue
            x = k + (i - 1) * 0.26
            ax.bar(x, np.nanmean(v), width=0.24, color=COL[w], edgecolor="white", linewidth=1.5,
                   label=W[w] if k == 0 else None)
        labels.append(f"{'DEFT-FL' if agg == 'multikrum_nw' else '選別なし'}\nノイズ率 {r}")
        k += 1
sh = np.nanmean([vals(a, "size", r, "noisy_share", True) for a in AGG for r in [0.4, 0.8]]) * 100
ax.axhline(sh, color=pc.GRAY, lw=1, ls=":")
ax.text(k - 0.5, sh + 0.5, f"データ比率 {sh:.0f}%", color=pc.TXT2, fontsize=8.5, ha="right", va="bottom")
ax.set_xticks(range(k), labels)
ax.set_ylabel("ノイズのある 4 人の重みの合計 (%) (選別前)")
ax.set_title("ノイズのあるクライアントの重み (選別前)", loc="left")
ax.grid(axis="x", visible=False)
ax.set_ylim(0, 25)
ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
ax = axes[1]
for r, ls in [(0.4, "--"), (0.8, "-")]:
    K = np.nanmean([R[("multikrum_nw", "size", r, s)]["noisy_kept_per_round"] for s in SEEDS
                    if ("multikrum_nw", "size", r, s) in R], axis=0)
    k5 = np.convolve(K, np.ones(5) / 5, mode="valid")
    ax.plot(np.arange(5, len(K) + 1), k5, color=pc.C["blue"], lw=2, ls=ls, label=f"ノイズ率 {r}")
ax.set_ylim(0, 4.2)
ax.set_xlabel("ラウンド")
ax.set_ylabel("人数 (4 人中, 5 ラウンド移動平均)")
ax.set_title("DEFT-FL の選別を通ったノイズクライアント (データ数のみの重み)", loc="left")
ax.legend(frameon=False, fontsize=8.5)
pc.save(fig, "figN2_weight_selection.png")
