"""データ数の水増し申告攻撃 (run_report_sweep_gpu.sh) の集計。

被害はすべて「実際の比率 10%・申告なし・攻撃なし」(同じ攻撃者・同じ評価対象) との差で測り、
壊せる余地 (同条件の FedAvg 攻撃なし − Local) に対する割合も出す。
比較のため、実際に 40% を持つ攻撃者 (申告なし) の被害も並べる (評価対象が違うので割合で比べる)。

  python analyze_report.py
"""
import glob
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../outputs/phase3_share_gpu")
R = {}
for p in glob.glob(D + "/fedper_fedavg_*.json") + glob.glob(D + "/fedper_local_*.json"):
    j = json.load(open(p))
    c = j["config"]
    R[(c["aggregator"], c["attack"], c["mal_share"], c.get("report_share", 0.0), c["seed"])] = \
        dict(j["final"], weight=j.get("mal_weight", j["mal_share"]))

SEEDS = [42, 43, 44]
M = ["mean_acc", "global_acc", "probe_acc", "min_recall"]


def row(label, sh, rep, atk):
    out = {m: [] for m in M}
    rel = {m: [] for m in ["mean_acc", "global_acc"]}
    w = []
    for s in SEEDS:
        base = R.get(("fedavg", "none", sh, 0.0, s))
        loc = R.get(("local", "none", sh, 0.0, s))
        x = R.get(("fedavg", atk, sh, rep, s))
        if not (base and loc and x):
            return
        w.append(x["weight"])
        for m in M:
            out[m].append(base[m] - x[m])
        for m in rel:
            rel[m].append((base[m] - x[m]) / (base[m] - loc[m]))
    f = lambda v: f"{np.mean(v) * 100:+5.1f} ±{np.std(v, ddof=1) * 100:4.1f}"
    print(f"{label:28s} {np.mean(w):.2f} | " + " | ".join(f(out[m]) for m in M)
          + " | " + " | ".join(f"{np.mean(rel[m]) * 100:+4.0f}%" for m in rel)
          + "   seed別 Δmean " + str([round(v * 100, 1) for v in out["mean_acc"]]))


print("条件                           重み | Δmean_acc pt | Δglobal_acc pt | Δprobe_acc pt | Δmin_recall pt | 余地比 mean | 余地比 global")
for atk in ["none", "label_flip", "alie"]:
    print(f"--- {atk}")
    if atk != "none":
        row("実際 10%, 申告なし", 0.1, 0.0, atk)
    for rep in [0.2, 0.3, 0.4]:
        row(f"実際 10%, 申告 {int(rep * 100)}%", 0.1, rep, atk)
    if atk != "none":
        row("実際 40%, 申告なし (参考)", 0.4, 0.0, atk)
