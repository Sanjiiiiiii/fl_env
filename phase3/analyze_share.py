"""攻撃者のデータ比率の掃引 (run_share_sweep_gpu.sh) の集計。

同じ seed・同じ比率 (= 同じ攻撃者と評価対象) の「FedAvg 攻撃なし」と「Local」を基準にして、
攻撃で失われた量と、壊せる余地 (FedAvg なし − Local) に対する割合を出す。
probe_acc の余地は Local ではなくランダム特徴が基準なので、割合は出さず差だけ示す。

  python analyze_share.py
"""
import csv
import glob
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../outputs/phase3_share_gpu")
R = {}
for p in glob.glob(D + "/*.json"):
    j = json.load(open(p))
    c = j["config"]
    curve = {int(r["round"]): float(r["mean_acc"]) for r in csv.DictReader(open(p[:-5] + ".csv"))}
    R[(c["aggregator"], c["attack"], c["mal_share"], c["seed"])] = dict(j["final"], share=j["mal_share"],
                                                                         curve=curve)

shares = sorted({k[2] for k in R})
seeds = sorted({k[3] for k in R})
print("目標比率 seed 実比率 | 攻撃 | Δmean_acc (余地比) | Δglobal_acc (余地比) | Δprobe_acc | Δmin_recall | 最大Δmean (ラウンド)")
summary = {}
for agg in ["fedavg", "fedavg_eq"]:
  print(f"\n===== {agg} =====")
  for sh in shares:
      for s in seeds:
          n, l = R.get((agg, "none", sh, s)), R.get(("local", "none", sh, s))
          if not n or not l:
              continue
          for atk in ["label_flip", "alie"]:
              a = R.get((agg, atk, sh, s))
              if not a:
                  continue
              dm = n["mean_acc"] - a["mean_acc"]
              dg = n["global_acc"] - a["global_acc"]
              hm = n["mean_acc"] - l["mean_acc"]
              hg = n["global_acc"] - l["global_acc"]
              gap = {r: n["curve"][r] - a["curve"][r] for r in n["curve"] if r in a["curve"]}
              rmax = max(gap, key=gap.get)
              summary.setdefault((agg, atk, sh), []).append((a["share"], dm / hm, dg / hg, n["probe_acc"] - a["probe_acc"]))
              print(f"{sh:.1f} s{s} {a['share']:.3f} | {atk:10s} | {dm:+.3f} ({dm / hm * 100:+.0f}%) | "
                    f"{dg:+.3f} ({dg / hg * 100:+.0f}%) | {n['probe_acc'] - a['probe_acc']:+.3f} | "
                    f"{n['min_recall'] - a['min_recall']:+.3f} | {gap[rmax]:+.3f} (R{rmax})")

print("\n平均 (seed 間): 攻撃 目標比率 | 実比率 | mean_acc 余地比 | global_acc 余地比 | Δprobe_acc")
for (agg, atk, sh), v in sorted(summary.items()):
    v = np.array(v)
    print(f"{agg:9s} {atk:10s} {sh:.1f} | {v[:, 0].mean():.3f} | {v[:, 1].mean() * 100:+.0f}% ±{v[:, 1].std(ddof=1) * 100:.0f} | "
          f"{v[:, 2].mean() * 100:+.0f}% ±{v[:, 2].std(ddof=1) * 100:.0f} | {v[:, 3].mean():+.3f}")

# 実比率と被害 (余地比) の相関
for agg in ["fedavg", "fedavg_eq"]:
  for atk in ["label_flip", "alie"]:
    v = np.array([x for (g, a, _), xs in summary.items() if g == agg and a == atk for x in xs])
    if len(v) > 2:
        print(f"\n{agg} {atk}: 実比率と被害 (mean_acc 余地比) の相関 r = {np.corrcoef(v[:, 0], v[:, 1])[0, 1]:+.2f}, "
              f"global_acc r = {np.corrcoef(v[:, 0], v[:, 2])[0, 1]:+.2f}, probe r = {np.corrcoef(v[:, 0], v[:, 3])[0, 1]:+.2f}")
