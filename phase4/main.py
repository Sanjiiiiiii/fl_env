"""DEFT-FL Phase4: FedKPer (適応的知識蒸留 + スコア重み) を加えた実験ドライバ。

使い方の例:
  python main.py --method deftfl  --attack label_flip --alpha 0.5     # DEFT-FL (初期案)
  python main.py --method fedkper --attack none       --alpha 0.5     # FedKPer (個別化 FL 版)
  python main.py --aggregator fedavg --attack none --alpha 0.5        # FedPer + FedAvg (phase3 と同じ)

--method は次の組み合わせの省略形 (個別に指定した値より優先):
  deftfl  : --algo gpfl   --kd 1 --weighting score --aggregator multikrum_nw
            (向きで選別 -> 生き残った集合をスコアで重み付き平均)
  fedkper : --algo fedper --kd 1 --weighting score --aggregator fedavg

結果は <out>/<タグ>.csv と <out>/<タグ>.json に出る。
タグには設定が入るので、上書きされずに後から比べられる。
--kd 0 --weighting size --score_attack none (既定) なら phase3 と同じ結果になる。
"""

import argparse
import copy
import itertools
import json
import os
import random
import time

import numpy as np
import torch

import fed_kper
from size_check import SizeCheck

from attacks import DATA_ATTACKS, describe
from client import build_client
from data import ArrayDataset, build_federated_data
from metrics import evaluate_clients, evaluate_global, linear_probe
from torch.utils.data import DataLoader, Subset
from models import build_model
from server import Server


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads())))
    torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        print("警告: GPU 未検出。CPU にフォールバックします。")
        return "cpu"
    if name == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    return name


def default_lr(optimizer):
    """adam: phase3 のこれまでの値 / sgd: PFLlib の既定値"""
    return {"adam": 1e-3, "sgd": 5e-3}[optimizer]


METHODS = {
    "deftfl": dict(algo="gpfl", kd=1, weighting="score", aggregator="multikrum_nw"),
    "fedkper": dict(algo="fedper", kd=1, weighting="score", aggregator="fedavg"),
}


def add_label_noise(ds, rate, num_classes, rng):
    """ラベルの一部 (割合 rate) を、別のクラスに一様に置き換えた複製を返す (ノイズは固定。毎ラウンド同じ)。"""
    y = ds.labels.copy()
    flip = rng.random(len(y)) < rate
    y[flip] = (y[flip] + rng.integers(1, num_classes, int(flip.sum()))) % num_classes
    return ArrayDataset(ds.images, y)


def run(args):
    if args.lr is None:
        args.lr = default_lr(args.optimizer)
    fed_kper.LAMBDA_MAX = args.kd_lambda_max
    args.mal_scale = 1.0  # 適応的な水増しのとき、悪意側の更新の拡大率 (下で決まる)
    set_seed(args.seed)  # 攻撃あり/なしで必ず同じ種を使う (Phase2 ではここがずれていた)
    device = resolve_device(args.device)

    clients_data, server_data, global_test = build_federated_data(
        data_root=args.data_root,
        num_clients=args.num_clients,
        alpha=args.alpha,
        server_per_class=args.server_per_class,
        seed=args.seed,
    )

    global_model = build_model(args.algo, num_classes=args.num_classes)
    agg_ctx = {"f": args.f, "m": args.num_clients - args.f}
    server = Server(
        copy.deepcopy(global_model),
        size_check=(SizeCheck(args.size_check_slope, args.size_check_tol) if args.size_check else None),
        norm_clip=args.norm_clip,
        aggregator=("fedavg" if args.aggregator == "local" else args.aggregator),
        device=device,
        agg_ctx=agg_ctx,
    )

    # 悪意クライアントの選び方。
    #   first : c0..c{m-1} 固定 (phase3 初期の実験と同じ)
    #   random: seed から決まる無作為な m 人。攻撃あり/なしで同じ顔ぶれになる。
    if args.mal_select == "random":
        mal_rng = np.random.default_rng(args.seed + 1000)
        mal_ids = sorted(mal_rng.choice(args.num_clients, args.num_malicious,
                                        replace=False).tolist())
    elif args.mal_select == "share":
        # share: データ分割はそのままに、保有データ比率が --mal_share に最も近い m 人を選ぶ。
        # 比率が目標から 0.005 以内の組が複数あれば、seed から決まる乱数で 1 つ選ぶ。
        sz = np.array([cd["size"] for cd in clients_data], dtype=float)
        combos = list(itertools.combinations(range(args.num_clients), args.num_malicious))
        err = np.array([abs(sz[list(c)].sum() / sz.sum() - args.mal_share) for c in combos])
        near = np.flatnonzero(err <= max(err.min(), 0.005))
        pick = np.random.default_rng(args.seed + 2000).choice(near)
        mal_ids = list(combos[pick])
    else:
        mal_ids = list(range(args.num_malicious))
    benign_ids = [i for i in range(args.num_clients) if i not in mal_ids]
    # ラベルにノイズの多い正直なクライアント (悪意ではない。評価には含める)。
    # 正直なクライアントから seed で決まる --noisy_clients 人を選ぶ。
    noisy_ids = []
    if args.noisy_clients > 0:
        noisy_ids = sorted(np.random.default_rng(args.seed + 3000).choice(
            benign_ids, args.noisy_clients, replace=False).tolist())
    clean_ids = [i for i in benign_ids if i not in noisy_ids]

    # 標的型ラベル反転の src/tgt。-1 なら自動で決める:
    #   src = 「悪意側の保有数」と「正常側の保有数」の小さい方が最大になるクラス
    #         (悪意側が汚せて、かつ正常側の評価に現れるクラス)
    #   tgt = 正常側で最も多いクラス (src 以外)
    n_cls = np.array([cd["label_dist"] * cd["size"] for cd in clients_data])
    mal_cnt = n_cls[mal_ids].sum(0)
    ben_cnt = n_cls[benign_ids].sum(0)
    src, tgt = args.src_class, args.tgt_class
    if src < 0:
        src = int(np.argmax(np.minimum(mal_cnt, ben_cnt)))
    if tgt < 0:
        order = np.argsort(-ben_cnt)
        tgt = int(order[0] if order[0] != src else order[1])
    args.src_class, args.tgt_class = src, tgt
    target = (src, tgt) if args.attack == "targeted_flip" else None

    clients = []
    for i, cd in enumerate(clients_data):
        clients.append(
            build_client(
                args.algo,
                client_id=i,
                model=global_model,
                train_dataset=(add_label_noise(cd["train"], args.noise_rate, args.num_classes,
                                               np.random.default_rng(args.seed + 4000 + i))
                               if i in noisy_ids else cd["train"]),
                test_dataset=cd["test"],
                label_dist=cd["label_dist"],
                batch_size=args.batch_size,
                lr=args.lr,
                local_epochs=args.local_epochs,
                device=device,
                is_malicious=(i in mal_ids),
                attack=args.attack,
                attack_params={"src_class": src, "tgt_class": tgt},
                lamda=args.lamda,
                mu=args.mu,
                optimizer=args.optimizer,
                drop_last=args.drop_last,
                kd=bool(args.kd),
            )
        )

    print(f"\n{'=' * 60}")
    print(f"algo={args.algo} | aggregator={args.aggregator} "
          f"| attack={args.attack} ({describe(args.attack)})")
    print(f"alpha={args.alpha} | malicious={args.num_malicious}/{args.num_clients} "
          f"| rounds={args.rounds} | seed={args.seed}")
    sizes = [c.train_size for c in clients]
    print(f"ローカル学習データ数: min={min(sizes)} max={max(sizes)} 合計={sum(sizes)}")
    print(f"評価対象の正常クライアント: {len(benign_ids)}人 "
          f"(悪意 {len(mal_ids)}人は評価から除外) | 悪意 = {mal_ids}")
    print(f"悪意側の保有データ比率: {sum(sizes[i] for i in mal_ids) / sum(sizes):.3f}")
    if target is not None:
        print(f"標的: class {src} -> {tgt} "
              f"(悪意側 {int(mal_cnt[src])} 件 / 正常側 {int(ben_cnt[src])} 件)")
    if noisy_ids:
        print(f"ラベルノイズのある正直なクライアント: {noisy_ids} (ノイズ率 {args.noise_rate}, "
              f"保有データ比率 {sum(sizes[i] for i in noisy_ids) / sum(sizes):.3f})")
    print(f"{'=' * 60}\n")

    # 集約の重み (= 申告データ数)。--report_share > 0 のとき、悪意枠は申告データ数を一律 k 倍に水増しし、
    # 重みの合計がちょうど report_share になるようにする (実際に学習するデータは変えない)。
    # 攻撃なしでも水増しは行う (「重みが偏るだけ」の効果を測る対照)。
    report_weights = [float(c.train_size) for c in clients]
    if args.report_share > 0:
        s_mal = sum(report_weights[i] for i in mal_ids)
        s_ben = sum(report_weights) - s_mal
        k = args.report_share * s_ben / ((1 - args.report_share) * s_mal)
        report_weights = [w * k if i in mal_ids else w for i, w in enumerate(report_weights)]
        if args.adaptive:
            # 適応的な攻撃者: 正直なクライアントの「ノルム ∝ データ数^0.55」に合わせて、更新を k^0.55 倍にする
            args.mal_scale = k ** args.adaptive_slope
            print(f"適応的な水増し: 悪意側の更新を x{args.mal_scale:.2f} に拡大")
        print(f"申告データ数の水増し: 悪意側 x{k:.2f} -> 集約での重み {args.report_share:.3f}")

    history = []
    kept_hist = []  # ラウンドごとの「採用された悪意クライアント数」
    norm_hist = []  # ラウンドごとの各クライアントの更新ノルム (攻撃後。サーバが見る値)
    sel_hist = []   # ラウンドごとの採用されたクライアント (Multi-Krum 系のみ)
    score_hist = []    # ラウンドごとの各クライアントの申告スコア (weighting が score 系のとき)
    lam_hist = []      # ラウンドごとの各クライアントの知識蒸留 λ の平均 (kd のとき)
    malw_hist = []     # ラウンドごとの悪意側の重みの合計 (選別前)
    noisyw_hist = []   # ラウンドごとのノイズクライアントの重みの合計 (選別前)
    noisy_kept_hist = []  # ラウンドごとの選別を通ったノイズクライアント数
    malw_post_hist = []   # ラウンドごとの悪意側の重みの合計 (水増し検出の後, 選別前)
    sc_factor_hist = []   # ラウンドごとの各クライアントの重みの縮小率 (水増し検出)
    clip_hist = []        # ラウンドごとのノルムを切られたクライアント (norm_clip)
    for r in range(1, args.rounds + 1):
        t0 = time.time()

        if args.aggregator != "local":
            shared = server.get_shared()
            for c in clients:
                c.set_shared(shared)

        losses = [c.train() for c in clients]

        if args.aggregator == "local":
            # 1 人だけの連合とみなし、自分の更新を自分に配る。FedPer では何も変わらない。
            # GPFL では、条件入力と固定 GCE の更新に必要
            # (これがないと条件はゼロ、正則化の目標 GCE は初期の乱数のまま)。
            for c in clients:
                c.set_shared(c.get_shared())

        if args.kd:
            lam_hist.append([round(c.last_kd_lambda, 4) for c in clients])

        if args.aggregator != "local":
            params = [c.get_shared() for c in clients]
            weights = compute_weights(args, clients, mal_ids, report_weights, score_hist)
            malw_hist.append(sum(weights[i] for i in mal_ids) / sum(weights))
            if noisy_ids:
                noisyw_hist.append(sum(weights[i] for i in noisy_ids) / sum(weights))
            server.step(
                params,
                weights=weights,
                mal_idx=mal_ids,
                attack=args.attack,
                attack_params={"gamma": args.ipm_gamma, "scale": args.attack_scale,
                               "mal_scale": args.mal_scale},
            )
            if server.last_selected is not None:
                kept_hist.append(len([i for i in server.last_selected if i in mal_ids]))
                sel_hist.append(sorted(server.last_selected))
                if noisy_ids:
                    noisy_kept_hist.append(len([i for i in server.last_selected if i in noisy_ids]))
            norm_hist.append([round(v, 5) for v in server.last_norms])
            if server.last_weights is not None:
                malw_post_hist.append(sum(server.last_weights[i] for i in mal_ids) / sum(server.last_weights))
            if args.norm_clip > 0:
                clip_hist.append(server.last_clipped)
            if args.size_check:
                sc_factor_hist.append([round(float(v), 4) for v in server.size_check.last_factor])

        if r % args.eval_gap == 0 or r == args.rounds:
            if args.aggregator != "local":
                # 評価は「集約後の共有パラメータ + 各自のヘッド」で行う
                shared = server.get_shared()
                for c in clients:
                    c.set_shared(shared)
            m = evaluate_clients(clients, benign_ids, args.num_classes,
                                 worst_min_test=args.worst_min_test, target=target)
            m["global_acc"] = float("nan")
            if r == args.rounds and args.global_eval > 0:
                gidx = np.random.default_rng(0).choice(
                    len(global_test), min(args.global_eval, len(global_test)), replace=False)
                gl = DataLoader(Subset(global_test, gidx.tolist()), batch_size=256)
                m["global_acc"] = evaluate_global(clients, benign_ids, gl)
            m["probe_acc"] = m["probe_min_recall"] = float("nan")
            if r == args.rounds and args.probe:
                # Local のときはサーバのモデルが初期値のまま = ランダム特徴の下限になる
                m["probe_acc"], m["probe_min_recall"] = linear_probe(
                    server.global_model, global_test, args.num_classes, device)
            if noisy_ids and r == args.rounds:
                # ノイズのない正直なクライアント / ノイズクライアントだけの平均精度
                m["clean_mean_acc"] = evaluate_clients(clients, clean_ids, args.num_classes)["mean_acc"]
                m["noisy_mean_acc"] = evaluate_clients(clients, noisy_ids, args.num_classes)["mean_acc"]
            m["round"] = r
            m["train_loss"] = float(np.mean(losses))
            m["sec"] = round(time.time() - t0, 1)
            history.append(m)
            sel = server.last_selected
            m["n_mal_kept"] = (len([i for i in sel if i in mal_ids])
                               if sel is not None else float("nan"))
            picked = ""
            if sel is not None:
                n_mal_kept = len([i for i in sel if i in mal_ids])
                picked = f" | 採用{len(sel)}人(うち悪意{n_mal_kept})"
            print(
                f"Round {r:3d} | mean {m['mean_acc']:.4f} "
                f"| worst {m['worst_acc']:.4f}(c{m['worst_id']}) "
                f"| pooled {m['pooled_acc']:.4f} | min-recall {m['min_recall']:.4f}"
                + (f" | ASR {m['asr']:.3f}" if target is not None else "")
                + (f" | global {m['global_acc']:.4f}" if m['global_acc'] == m['global_acc'] else "")
                + (f" | probe {m['probe_acc']:.4f}" if m['probe_acc'] == m['probe_acc'] else "")
                + f"{picked} | {m['sec']}s"
            )

    tag = (f"{args.algo}_{args.aggregator}_{args.attack}_a{args.alpha}"
           f"_m{args.num_malicious}of{args.num_clients}_s{args.seed}")
    if args.mal_select == "random":
        tag += "_rand"
    elif args.mal_select == "share":
        tag += f"_share{args.mal_share}"
    if args.report_share > 0:
        tag += f"_rep{args.report_share}"
    if args.attack == "targeted_flip":
        tag += f"_t{src}to{tgt}"
    if args.algo == "gpfl":
        # fix1: 条件入力の更新と Local の扱いを直した版 (2026-11-30)。旧結果と混ぜない
        tag += f"_lam{args.lamda}_mu{args.mu}_fix1"
    if args.optimizer != "adam":
        tag += f"_{args.optimizer}"
    if args.lr != default_lr("adam"):
        tag += f"_lr{args.lr}"
    if args.batch_size != 32:
        tag += f"_b{args.batch_size}"
    if args.drop_last:
        tag += "_dl"
    if args.kd:
        tag += "_kd"
        if args.kd_lambda_max != 10.0:
            tag += f"_lmax{args.kd_lambda_max:g}"
    if args.weighting != "size":
        tag += f"_w{args.weighting}"
    if args.score_attack != "none":
        tag += f"_spoof{args.score_attack}"
    if args.adaptive and args.report_share > 0:
        tag += "_adapt"
    if args.norm_clip > 0:
        tag += f"_clip{args.norm_clip:g}"
    if args.size_check:
        tag += f"_sc{args.size_check_tol:g}" + (f"a{args.size_check_slope:g}" if args.size_check_slope != 0.55 else "")
    if args.noisy_clients > 0:
        tag += f"_noisy{args.noisy_clients}r{args.noise_rate:g}"
    os.makedirs(args.out, exist_ok=True)

    import csv

    csv_path = os.path.join(args.out, tag + ".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = ["round", "train_loss", "mean_acc", "worst_acc", "pooled_acc",
                "min_recall", "asr", "global_acc", "probe_acc", "probe_min_recall",
                "n_mal_kept", "sec"]
        w.writerow(cols)
        for m in history:
            w.writerow([m[c] for c in cols])

    summary = {
        "config": vars(args),
        "final": history[-1] if history else {},
        "label_dist": [cd["label_dist"].tolist() for cd in clients_data],
        "sizes": sizes,
        "mal_ids": mal_ids,
        "mal_share": sum(sizes[i] for i in mal_ids) / sum(sizes),
        "mal_weight": sum(report_weights[i] for i in mal_ids) / sum(report_weights),
        "mal_kept_per_round": kept_hist,
        "update_norms_per_round": norm_hist,
        "selected_per_round": sel_hist,
        "mal_kept_mean": float(np.mean(kept_hist)) if kept_hist else None,
        "scores_per_round": score_hist,
        "kd_lambda_per_round": lam_hist,
        "mal_weight_per_round": malw_hist,
        "mal_weight_mean": float(np.mean(malw_hist)) if malw_hist else None,
        "mal_weight_post_per_round": malw_post_hist,
        "mal_weight_post_mean": float(np.mean(malw_post_hist)) if malw_post_hist else None,
        "size_check_factor_per_round": sc_factor_hist,
        "clipped_per_round": clip_hist,
        "mal_scale": args.mal_scale,
        "noisy_ids": noisy_ids,
        "noisy_share": sum(sizes[i] for i in noisy_ids) / sum(sizes),
        "noisy_weight_per_round": noisyw_hist,
        "noisy_weight_mean": float(np.mean(noisyw_hist)) if noisyw_hist else None,
        "noisy_kept_per_round": noisy_kept_hist,
        "noisy_kept_mean": float(np.mean(noisy_kept_hist)) if noisy_kept_hist else None,
    }
    with open(os.path.join(args.out, tag + ".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n保存: {csv_path}")
    if history:
        history[-1]["mal_kept_mean"] = summary["mal_kept_mean"]
        history[-1]["mal_ids"] = mal_ids
    return history


def compute_weights(args, clients, mal_ids, size_weights, score_hist):
    """集約の重み。
      size       : 申告データ数 (--report_share の水増しを含む)。FedAvg の標準
      score      : FedKPer の自己申告スコア A · (ε + d)。データ数は掛けない (公式どおり)
      score_size : スコア × 申告データ数 (比較用)
    --score_attack max のとき、悪意側はスコアの最大値 1.0 (A = 1, d = 1) を申告する。
    """
    if args.weighting == "size":
        return list(size_weights)
    scores = [c.compute_score() for c in clients]
    if args.score_attack == "max":
        for i in mal_ids:
            scores[i] = fed_kper.score(1.0, 1.0)
    score_hist.append([round(v, 5) for v in scores])
    if args.weighting == "score":
        return scores
    return [s * w for s, w in zip(scores, size_weights)]


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="../data")
    p.add_argument("--out", type=str, default="../outputs/phase4")
    p.add_argument("--num_clients", type=int, default=20)
    p.add_argument("--num_malicious", type=int, default=4)
    p.add_argument("--f", type=int, default=4, help="防御が想定する攻撃者数の上限")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--num_classes", type=int, default=8)
    p.add_argument("--server_per_class", type=int, default=20, help="BOBA 用サーバデータ")
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--local_epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"],
                   help="全手法共通のローカル最適化器 (PFLlib は sgd)")
    p.add_argument("--lr", type=float, default=None, help="未指定なら adam: 0.001 / sgd: 0.005")
    p.add_argument("--drop_last", action="store_true", help="端数バッチを捨てる (PFLlib と同じ)")
    p.add_argument("--eval_gap", type=int, default=5)
    p.add_argument("--worst_min_test", type=int, default=5,
                   help="worst_acc の対象にする最小テスト件数")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--algo", type=str, default="fedper", choices=["fedper", "gpfl"],
                   help="fedper: 層分離のみ / gpfl: CoV+GCE つき (ICCV 2023)")
    p.add_argument("--lamda", type=float, default=0.01, help="GPFL の norm 項の係数")
    p.add_argument("--mu", type=float, default=0.0, help="GPFL の CoV/GCE の weight_decay")
    p.add_argument("--aggregator", type=str, default="fedavg",
                   choices=["fedavg", "fedavg_eq", "multikrum", "multikrum_w", "multikrum_nw", "median", "trimmedmean", "boba", "local"])
    p.add_argument("--attack", type=str, default="none",
                   choices=["none", "label_flip", "targeted_flip",
                            "sign_flip", "gaussian", "ipm", "alie"])
    p.add_argument("--src_class", type=int, default=-1, help="targeted_flip の元クラス (-1: 自動)")
    p.add_argument("--tgt_class", type=int, default=-1, help="targeted_flip の先クラス (-1: 自動)")
    p.add_argument("--mal_select", type=str, default="first", choices=["first", "random", "share"],
                   help="悪意クライアントの選び方")
    p.add_argument("--mal_share", type=float, default=0.2,
                   help="mal_select=share のときの悪意側の保有データ比率の目標")
    p.add_argument("--method", type=str, default="", choices=["", "deftfl", "fedkper"],
                   help="手法の省略形 (先頭の説明を参照)")
    p.add_argument("--kd", type=int, default=0, help="1 で FedKPer の適応的知識蒸留をローカル学習に加える")
    p.add_argument("--kd_lambda_max", type=float, default=10.0,
                   help="KD の λ = min(1/CE(教師), この値) の上限。公式は 10")
    p.add_argument("--adaptive", type=int, default=0,
                   help="1: 適応的な水増し。--report_share の倍率 k に合わせ、悪意側の更新を k^adaptive_slope 倍に拡大する")
    p.add_argument("--adaptive_slope", type=float, default=0.55,
                   help="適応的な攻撃者が想定する「ノルム ∝ データ数^slope」の傾き")
    p.add_argument("--norm_clip", type=float, default=0.0,
                   help="> 0 なら、各更新のノルムを (この値 × ノルムの中央値) で切る (集約の前)")
    p.add_argument("--size_check", type=int, default=0,
                   help="1 で申告データ数の水増し検出 (更新ノルムとの整合性, size_check.py) を使う")
    p.add_argument("--size_check_tol", type=float, default=1.5,
                   help="水増し検出: 申告がノルムから逆算したデータ数のこの倍率を超えた分だけ重みを縮める")
    p.add_argument("--size_check_slope", type=float, default=0.55,
                   help="水増し検出: 更新ノルム ∝ データ数^slope の傾き (固定)")
    p.add_argument("--noisy_clients", type=int, default=0,
                   help="ラベルにノイズの多い正直なクライアントの人数 (悪意ではない, 評価に含める)")
    p.add_argument("--noise_rate", type=float, default=0.5,
                   help="noisy_clients のラベルを別のクラスに置き換える割合")
    p.add_argument("--weighting", type=str, default="size", choices=["size", "score", "score_size"],
                   help="集約の重み: データ数 / FedKPer スコア / スコア×データ数")
    p.add_argument("--score_attack", type=str, default="none", choices=["none", "max"],
                   help="max: 悪意側が最大スコア (A=1, d=1) を申告する")
    p.add_argument("--report_share", type=float, default=0.0,
                   help="> 0 なら悪意側が申告データ数を水増しし、集約での重みの合計をこの値にする")
    p.add_argument("--probe", type=int, default=1,
                   help="最終ラウンドで共有層の線形プローブを測る (0 で無効)")
    p.add_argument("--global_eval", type=int, default=2000,
                   help="最終ラウンドで共通テストから使う件数 (0 で無効)")
    p.add_argument("--ipm_gamma", type=float, default=10.0)
    p.add_argument("--attack_scale", type=float, default=10.0)
    return p

def parse_args(argv=None):
    """--method は既定値だけを差し替える。--weighting などを明示すれば、そちらが優先される。"""
    p = build_parser()
    args = p.parse_args(argv)
    if args.method:
        p.set_defaults(**METHODS[args.method])
        args = p.parse_args(argv)
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.attack in DATA_ATTACKS and args.num_malicious == 0:
        print("注意: num_malicious=0 なので攻撃は発生しません。")
    run(args)
