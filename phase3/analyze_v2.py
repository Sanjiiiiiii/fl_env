"""phase3_v2 (脅威モデル強化) の集計。seed 間の平均 ± 標準偏差を出す。

  python analyze_v2.py [--summary ../outputs/phase3_v2/results_summary_v2.csv]
"""

import argparse

import pandas as pd

METRICS = ["mean_acc", "worst_acc", "min_recall", "asr", "global_acc", "mal_kept_mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="../outputs/phase3_v2/results_summary_v2.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.summary)
    df = df.drop_duplicates(subset=["algo", "aggregator", "attack", "alpha", "seed",
                                    "mal_select"], keep="last")

    g = df.groupby(["algo", "alpha", "aggregator", "attack"])[METRICS]
    tab = g.mean().round(3).astype(str) + " ±" + g.std().round(3).astype(str)
    tab["n_seed"] = g.size()
    order = {"none": 0, "label_flip": 1, "targeted_flip": 2, "alie": 3, "ipm": 4}
    tab = tab.reset_index()
    tab["_o"] = tab["attack"].map(order)
    tab = tab.sort_values(["aggregator", "_o"]).drop(columns="_o")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(tab.to_string(index=False))

    # 攻撃なしとの差 (同じ seed・同じ悪意の顔ぶれで対応をとった差)
    base = df[df.attack == "none"].set_index(["aggregator", "seed"])
    rows = []
    for _, r in df[df.attack != "none"].iterrows():
        key = (r.aggregator, r.seed)
        if key in base.index:
            b = base.loc[key]
            rows.append({"aggregator": r.aggregator, "attack": r.attack, "seed": r.seed,
                         "d_mean_acc": r.mean_acc - b.mean_acc,
                         "d_min_recall": r.min_recall - b.min_recall,
                         "d_global_acc": r.global_acc - b.global_acc})
    if rows:
        d = pd.DataFrame(rows).groupby(["aggregator", "attack"])
        print("\n攻撃なしからの変化 (seed 対応差の平均 ± 標準偏差)")
        dd = d.mean(numeric_only=True).drop(columns="seed").round(3).astype(str) + " ±" + \
            d.std(numeric_only=True).drop(columns="seed").round(3).astype(str)
        print(dd.to_string())


if __name__ == "__main__":
    main()
