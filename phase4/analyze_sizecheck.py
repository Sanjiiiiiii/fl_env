"""水増し検出 (run_sizecheck_gpu.sh) の集計と図。

  python analyze_sizecheck.py   → 表を表示、図を ../outputs/phase4_sizecheck/figs/ に保存

(A) 攻撃者の実データ 10%、申告で重みを 0(水増しなし)/20/30/40% に。検出なし / あり。
    被害 = 同じ seed (同じ攻撃者) の「検出なし・水増しなし・攻撃なし」からの低下 (pt)。
(B) 検出のコスト: 通常の設定で 検出あり vs なし (なしは ../outputs/phase4_weight のデータ数のみの重み)。
"""
import glob
import json
import os

import numpy as np
from scipy import stats

import plot_compare as pc  # フォントと配色の設定を共有 (読み込むと比較実験の図も作り直される)

plt = pc.plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../outputs/phase4_sizecheck/figs")
os.makedirs(OUT, exist_ok=True)
pc.OUT = OUT
SEEDS = [42, 43, 44]
REPS = [0.0, 0.2, 0.3, 0.4]
METS = ["mean_acc", "worst_acc", "min_recall", "global_acc", "probe_acc"]

A, B = {}, {}
for d in ["phase4_weight", "phase4_sizecheck"]:
    for p in glob.glob(os.path.join(HERE, "../outputs", d) + "/*.json"):
        j = json.load(open(p))
        c = j["config"]
        if not (c["algo"] == "gpfl" and c["aggregator"] == "multikrum_nw" and c["kd"] and c.get("kd_lambda_max") == 0.3
                and c["weighting"] == "size" and c["score_attack"] == "none" and c.get("noisy_clients", 0) == 0):
            continue
        sc = c.get("size_check", 0)
        if c["mal_select"] == "share":
            A[(sc, c["report_share"], c["attack"], c["seed"])] = j
        elif c["mal_select"] == "random":
            B[(sc, c["attack"], c["seed"])] = j


def va(sc, rep, atk, m="mean_acc", top=False):
    out = []
    for s in SEEDS:
        j = A.get((sc, rep, atk, s))
        v = None if j is None else (j.get(m) if top else j["final"].get(m))
        out.append(np.nan if v is None else v)
    return np.array(out, float)


def ms(v, scale=100, fmt="{:.1f}"):
    v = v[~np.isnan(v)] * scale
    if len(v) == 0:
        return "-"
    return fmt.format(v.mean()) + (f" ±{fmt.format(v.std(ddof=1))}" if len(v) > 1 else "")


def honest_factor(j):
    F = np.array(j.get("size_check_factor_per_round") or [])
    if F.size == 0:
        return np.nan, np.nan
    h = np.delete(F, j["mal_ids"], axis=1)
    return float(h.mean()), float(h.min(axis=1).mean())


print("件数: A", len(A), "B", len(B))
print("\n(A) 攻撃者の実データ 10%。被害 = 検出なし・水増しなし・攻撃なし からの mean_acc 低下 (pt)")
base = va(0, 0.0, "none")
print(f"{'攻撃':10s} {'申告':>5s} {'検出':>4s} | {'mean_acc':>10s} {'被害 pt':>10s} {'global':>10s} {'min_recall':>10s}"
      f" | {'悪意の重み 前→後':>18s} {'正直の縮小率(平均/最小)':>22s}")
for atk in ["none", "label_flip"]:
    for rep in REPS:
        for sc in [0, 1]:
            v = va(sc, rep, atk)
            if np.isnan(v).all():
                continue
            hf = [honest_factor(A[(sc, rep, atk, s)]) for s in SEEDS if (sc, rep, atk, s) in A]
            hfs = f"{np.nanmean([h[0] for h in hf]):.3f}/{np.nanmean([h[1] for h in hf]):.3f}" if sc else "-"
            print(f"{atk:10s} {rep:5.1f} {('あり' if sc else 'なし'):>4s} | {ms(v):>10s} {ms(base - v, 100, '{:+.1f}'):>10s}"
                  f" {ms(va(sc, rep, atk, 'global_acc')):>10s} {ms(va(sc, rep, atk, 'min_recall')):>10s}"
                  f" | {ms(va(sc, rep, atk, 'mal_weight_mean', True), 100, '{:.0f}'):>8s} → "
                  f"{ms(va(sc, rep, atk, 'mal_weight_post_mean', True), 100, '{:.0f}'):>8s} {hfs:>22s}")

print("\n(A') 検出あり − 検出なし (seed 対応差, pt)")
for atk in ["none", "label_flip"]:
    for rep in REPS:
        d = (va(1, rep, atk) - va(0, rep, atk)) * 100
        print(f"  {atk:10s} 申告 {rep:.1f}: {np.nanmean(d):+.2f}  {np.round(d, 1)}")
allA = np.concatenate([(va(1, r, a) - va(0, r, a)) * 100 for a in ["none", "label_flip"] for r in [0.2, 0.3, 0.4]])
allA = allA[~np.isnan(allA)]
print(f"  水増しあり (20〜40%) をまとめて: {allA.mean():+.2f} ±{allA.std(ddof=1) / np.sqrt(len(allA)):.2f}(se)"
      f"  p={stats.ttest_1samp(allA, 0).pvalue:.4f}  n={len(allA)}")

print("\n(B) 検出のコスト (通常の設定: 攻撃者は無作為, 水増しなし)。検出あり − なし (seed 対応差, pt)")
for m in ["mean_acc", "min_recall", "global_acc", "probe_acc"]:
    ds = []
    parts = []
    for atk in ["none", "label_flip", "alie", "ipm"]:
        a = np.array([B[(1, atk, s)]["final"][m] if (1, atk, s) in B else np.nan for s in SEEDS])
        b = np.array([B[(0, atk, s)]["final"][m] if (0, atk, s) in B else np.nan for s in SEEDS])
        d = (a - b) * 100
        ds.append(d)
        parts.append(f"{atk}: {np.nanmean(d):+.2f}")
    d = np.concatenate(ds)
    d = d[~np.isnan(d)]
    p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else np.nan
    print(f"  {m:12s} " + " | ".join(parts) + f" | まとめて {d.mean():+.2f} (p={p:.3f}, n={len(d)})")
print("  正直なクライアントの縮小率 (平均 / ラウンドごとの最小の平均):")
for atk in ["none", "label_flip", "alie", "ipm"]:
    hf = [honest_factor(B[(1, atk, s)]) for s in SEEDS if (1, atk, s) in B]
    print(f"    {atk:10s} " + ", ".join(f"{h[0]:.3f}/{h[1]:.3f}" for h in hf))

# ---------- 図 1: 申告した重みごとの被害 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
x = np.array([10, 20, 30, 40])
for k, (atk, name) in enumerate([("none", "正直な更新 + 水増し"), ("label_flip", "Label-flip + 水増し")]):
    ax = axes[k]
    for sc, col, mk, lab in [(0, pc.GRAY, "s", "検出なし"), (1, pc.C["blue"], "o", "検出あり")]:
        ys = [base - va(sc, r, atk) for r in REPS]
        mu = [np.nanmean(y) * 100 for y in ys]
        sd = [np.nanstd(y, ddof=1) * 100 for y in ys]
        ax.errorbar(x + (sc - 0.5) * 0.8, mu, yerr=sd, color=col, marker=mk, ms=7, lw=2, elinewidth=1.2,
                    mec="white", mew=1, label=lab)
    ax.axhline(0, color=pc.TXT2, lw=1)
    ax.set_xticks(x, ["10\n(水増しなし)", "20", "30", "40"])
    ax.set_xlabel("申告による悪意側の重み (%) — 実データは 10%")
    ax.set_title(name, loc="left")
    if k == 0:
        ax.set_ylabel("mean_acc の低下 (pt)\n(検出なし・水増しなし・攻撃なしから)")
        ax.legend(frameon=False, fontsize=9)
ax = axes[2]
for sc, col, mk, lab in [(0, pc.GRAY, "s", "検出なし"), (1, pc.C["blue"], "o", "検出あり")]:
    key = "mal_weight_post_mean"
    mu = [np.nanmean(va(sc, r, "none", key, True)) * 100 for r in REPS]
    ax.plot(x + (sc - 0.5) * 0.8, mu, color=col, marker=mk, ms=7, lw=2, mec="white", mew=1, label=lab)
ax.plot([10, 40], [10, 40], color=pc.GRAY, lw=1, ls=":")
ax.axhline(10, color=pc.C["aqua"], lw=1, ls="--")
ax.text(40.5, 10.5, "実データ 10%", color=pc.TXT2, fontsize=8.5, ha="right", va="bottom")
ax.set_xticks(x, ["10", "20", "30", "40"])
ax.set_xlabel("申告による悪意側の重み (%)")
ax.set_ylabel("集約での悪意側の重み (%) (ラウンド平均)")
ax.set_title("検出後に悪意側が持つ重み", loc="left")
ax.set_ylim(0, 44)
fig.suptitle("申告データ数の水増し検出 (DEFT-FL, 攻撃者 4 人・実データ 10%, seed 3 本の平均 ± 標準偏差)",
             x=0.01, ha="left", fontweight="bold")
fig.subplots_adjust(wspace=0.32, top=0.84)
pc.save(fig, "figS1_inflation.png")

# ---------- 図 2: 重みの縮小率の推移 (申告 40%, 攻撃なし) ----------
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for s, ls in zip(SEEDS, ["-", "--", ":"]):
    j = A.get((1, 0.4, "none", s))
    if j is None:
        continue
    F = np.array(j["size_check_factor_per_round"])
    m = j["mal_ids"]
    ax.plot(np.arange(1, len(F) + 1), F[:, m].mean(axis=1), color=pc.C["orange"], lw=2, ls=ls)
    ax.plot(np.arange(1, len(F) + 1), np.delete(F, m, axis=1).min(axis=1), color=pc.C["aqua"], lw=2, ls=ls)
ax.text(61, 0.2, "水増しした 4 人 (平均)", color=pc.TXT, fontsize=8.5, va="center")
ax.text(61, 0.98, "正直な 16 人のうち最小", color=pc.TXT, fontsize=8.5, va="center")
ax.set_xlim(0, 80)
ax.set_ylim(0, 1.05)
ax.set_xlabel("ラウンド")
ax.set_ylabel("重みに掛ける縮小率")
ax.set_title("水増し検出の縮小率 (申告 40% = 約 6 倍の水増し, 攻撃なし)。線種は seed", loc="left", fontsize=10)
pc.save(fig, "figS2_factor.png")
