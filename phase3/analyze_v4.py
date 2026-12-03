"""修正版 GPFL と FedPer の比較の集計 (run_gpfl_v4.sh の結果)。seed 対応差も出す。"""
import csv
import glob
import json
import os
import statistics as st

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../outputs/phase3_v4_gpfl")
rows = {}
for p in glob.glob(D + "/*.json"):
    j = json.load(open(p))
    c = j["config"]
    h = {int(r["round"]): r for r in csv.DictReader(open(p[:-5] + ".csv"))}
    for r in sorted({60, c["rounds"]}):
        rows[(c["optimizer"], r, c["algo"], c["aggregator"], c["seed"])] = h[r]


def ms(v):
    v = [x for x in v if x == x]  # 途中ラウンドの global_acc / probe_acc は NaN (未測定)
    if not v:
        return "-"
    return f"{st.mean(v):.3f} ±{st.stdev(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


M = ["mean_acc", "worst_acc", "min_recall", "global_acc", "probe_acc"]
print("optimizer round algo aggregator n |", " | ".join(M))
for k in sorted({k[:4] for k in rows}):
    rs = [v for kk, v in rows.items() if kk[:4] == k]
    print(*k, len(rs), "|", " | ".join(ms([float(r[m]) for r in rs]) for m in M))


def paired(name, sel):
    print("\n" + name)
    for o, r in sorted({k[:2] for k in rows}):
        for label, a, b in sel:
            seeds = sorted({k[4] for k in rows if (o, r, *a, k[4]) in rows and (o, r, *b, k[4]) in rows})
            for m in ["mean_acc", "min_recall", "global_acc", "probe_acc"]:
                d = [float(rows[(o, r, *a, s)][m]) - float(rows[(o, r, *b, s)][m]) for s in seeds]
                if d and d[0] == d[0]:
                    print(f"  {o} R{r} {label} {m}: {ms(d)}  (seed別 {[round(x, 3) for x in d]})")


paired("GPFL - FedPer (seed 対応差)", [(g, ("gpfl", g), ("fedper", g)) for g in ("fedavg", "local")])
paired("FedAvg - Local (seed 対応差)", [(a, (a, "fedavg"), (a, "local")) for a in ("fedper", "gpfl")])
