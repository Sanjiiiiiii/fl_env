"""複数設定をまとめて回すバッチ実行。

例:
  python run_grid.py --rounds 60 --alpha 0.1 --seeds 42 43 44
  python run_grid.py --rounds 60 --aggregators fedavg multikrum --attacks none label_flip

main.run() をそのまま呼ぶので、個別実行と同じ CSV/JSON が出る。
最後に一覧表を results_summary.csv にまとめる。
"""

import argparse
import csv
import itertools
import os

from main import build_parser, run


def main():
    ap = argparse.ArgumentParser()     # ここでparserを作成する。解析する構造体を作成し、cliに構造体を宣言する
    ap.add_argument("--algos", nargs="+", default=["fedper"])
    ap.add_argument("--lamda", type=float, default=0.01)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--drop_last", action="store_true")
    ap.add_argument("--aggregators", nargs="+",
                    default=["local", "fedavg", "multikrum"])
    ap.add_argument("--attacks", nargs="+", default=["none", "label_flip"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--num_clients", type=int, default=20)
    ap.add_argument("--num_malicious", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--data_root", type=str, default="../data")
    ap.add_argument("--out", type=str, default="../outputs/phase3")
    ap.add_argument("--mal_select", type=str, default="first", choices=["first", "random"])
    ap.add_argument("--src_class", type=int, default=-1)
    ap.add_argument("--tgt_class", type=int, default=-1)
    ap.add_argument("--summary", type=str, default="results_summary_v4.csv",
                    help="一覧ファイル名 (旧形式 results_summary.csv とは列が違う)")
    cli = ap.parse_args()

    rows = []
    combos = itertools.product(cli.algos, cli.aggregators, cli.attacks, cli.seeds)
    for algo, agg, atk, seed in combos:
        args = build_parser().parse_args([])
        args.algo = algo
        args.lamda = cli.lamda
        args.optimizer = cli.optimizer
        args.lr = cli.lr
        args.batch_size = cli.batch_size
        args.drop_last = cli.drop_last
        args.mu = cli.mu
        args.aggregator = agg
        args.attack = atk
        args.seed = seed
        args.alpha = cli.alpha
        args.rounds = cli.rounds
        args.num_clients = cli.num_clients
        # 攻撃なしでも悪意クライアント数は変えない。
        # 変えると評価対象の正常クライアント数がずれて、列同士を比べられなくなる。
        # attack=none のときは、その枠のクライアントが正直に振る舞うだけ。
        args.num_malicious = cli.num_malicious
        args.device = cli.device
        args.data_root = cli.data_root
        args.out = cli.out
        args.mal_select = cli.mal_select
        args.src_class = cli.src_class
        args.tgt_class = cli.tgt_class

        hist = run(args)
        if hist:
            f = hist[-1]
            rows.append([algo, agg, atk, cli.alpha, seed, args.optimizer, args.lr,
                         args.batch_size, args.drop_last, args.lamda, args.mu, cli.mal_select,
                         " ".join(map(str, f["mal_ids"])), f"{args.src_class}->{args.tgt_class}",
                         f["mean_acc"], f["worst_acc"], f["pooled_acc"], f["min_recall"],
                         f["asr"], f["global_acc"], f["probe_acc"], f["probe_min_recall"],
                         f["mal_kept_mean"]])

    os.makedirs(cli.out, exist_ok=True)
    path = os.path.join(cli.out, cli.summary)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        if write_header:
            w.writerow(["algo", "aggregator", "attack", "alpha", "seed", "optimizer", "lr",
                        "batch_size", "drop_last", "lamda", "mu", "mal_select",
                        "mal_ids", "target", "mean_acc", "worst_acc", "pooled_acc",
                        "min_recall", "asr", "global_acc", "probe_acc", "probe_min_recall",
                        "mal_kept_mean"])
        w.writerows(rows)
    print(f"\n一覧: {path}")


if __name__ == "__main__":
    main()
