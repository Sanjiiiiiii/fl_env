"""BOBA の前提を安く確かめる (BOBA 論文 Fig.1 と同じ確認)。

攻撃なし・FedAvg で学習しながら、指定ラウンドで正常クライアントの共有更新行列 X (n, d) を取り、
中心化した X の特異値から「上位 k 成分の累積寄与率」を出す。
BOBA の仮定 (ラベル偏りのみの非 IID では、正常更新は c-1 次元のアフィン部分空間にほぼ乗る)
が成り立つなら、k = c-1 = 7 で累積寄与率が 1 に近く、それ以降はほぼ増えないはず。

比較のため、ラベル比率行列 P (n, c) から最小二乗で X を当てはめたときの決定係数 R^2 も出す。
BOBA の線形モデル X ≈ P G (G: クラス別の勾配) が成り立つなら R^2 は大きい。

使い方:
  python boba_premise.py --alpha 0.5 --rounds 30 --dump 1 5 10 20 30

切り分け (どこで「肘」が消えるかを見る):
  (a) FedSGD + モデル全体共有  : --share full  --opt sgd  --batch 0 --steps 1   (BOBA そのまま)
  (b) 多ステップ SGD           : --share full  --opt sgd  --batch 32 --steps 0  (1 エポック)
  (c) Adam                     : --share full  --opt adam --batch 32 --steps 0
  (d) 個別ヘッド               : --share split --opt adam --batch 32 --steps 0  (phase3 の設定)
  (e) 個別ヘッドだけ           : --share split --opt sgd  --batch 0 --steps 1   ((a) との差 = ヘッドの効果のみ)
  --batch 0 はローカルデータ全体で 1 バッチ、--steps 0 は 1 エポック。
"""

import argparse
import copy
import json
import os

import numpy as np
import torch

from client import build_client
from data import build_federated_data
from main import set_seed
from models import SplitCNN, build_model
from torch.utils.data import DataLoader
from server import Server


def analyze(X, P):
    """X: (n, d) 更新, P: (n, c) ラベル比率。"""
    Xc = X - X.mean(0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    var = s ** 2
    cum = np.cumsum(var) / var.sum()
    # X ≈ P G をクラス数 c の自由度で最小二乗 (P の行和は 1 なので切片は不要)
    G, *_ = np.linalg.lstsq(P, X, rcond=None)
    resid = X - P @ G
    r2 = 1.0 - (resid ** 2).sum() / (Xc ** 2).sum()
    # 対照: P の行をクライアント間でシャッフルした場合の R^2 (n=20 に対し c=8 なので
    #       偶然でもある程度当てはまる。その底上げ分を差し引いて読むため)
    rng = np.random.default_rng(0)
    r2_null = []
    for _ in range(50):
        Ps = P[rng.permutation(len(P))]
        Gs, *_ = np.linalg.lstsq(Ps, X, rcond=None)
        r2_null.append(1.0 - ((X - Ps @ Gs) ** 2).sum() / (Xc ** 2).sum())
    return cum, float(r2), float(np.mean(r2_null))


def local_update(c, opt, batch, steps):
    """クライアント c のローカル更新。Client.train の代わりに最適化器・ステップ数を差し替える。"""
    c.model.train()
    ds = c.train_loader.dataset
    bs = len(ds) if batch == 0 else batch
    loader = DataLoader(ds, batch_size=bs, shuffle=True)
    done = 0
    while True:
        for x, y in loader:
            opt.zero_grad()
            c.criterion(c.model(x), y).backward()
            opt.step()
            done += 1
            if steps > 0 and done >= steps:
                return
        if steps == 0:
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--num_clients", type=int, default=20)
    ap.add_argument("--num_classes", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--dump", type=int, nargs="+", default=[1, 5, 10, 20, 30])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--algo", type=str, default="fedper")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data_root", type=str, default="../data")
    ap.add_argument("--out", type=str, default="../outputs/phase3_v2/boba_premise")
    ap.add_argument("--share", choices=["split", "full"], default="split",
                    help="full: ヘッドも共有 (全員が同じモデルで勾配を計算) / split: FedPer")
    ap.add_argument("--opt", choices=["sgd", "adam"], default="adam")
    ap.add_argument("--batch", type=int, default=32, help="0 = ローカルデータ全体")
    ap.add_argument("--steps", type=int, default=0, help="0 = 1 エポック")
    ap.add_argument("--label", type=str, default="")
    a = ap.parse_args()

    if a.algo != "fedper":
        raise SystemExit("切り分けは fedper のみ対応")
    if a.share == "full":
        # このプロセス内だけ、ヘッドも共有対象にする
        SplitCNN.shared_keys = lambda self: list(self.state_dict().keys())
    set_seed(a.seed)
    clients_data, _, _ = build_federated_data(a.data_root, a.num_clients, a.alpha,
                                              seed=a.seed)
    gm = build_model(a.algo, num_classes=a.num_classes)
    server = Server(copy.deepcopy(gm), aggregator="fedavg", device="cpu")
    clients = [build_client(a.algo, client_id=i, model=gm, train_dataset=cd["train"],
                            test_dataset=cd["test"], label_dist=cd["label_dist"],
                            lr=a.lr, device="cpu", lamda=0.001, mu=0.0)
               for i, cd in enumerate(clients_data)]
    P = np.array([cd["label_dist"] for cd in clients_data])
    # 最適化器はクライアントごとにラウンドをまたいで持つ (phase3 の Client と同じ扱い)
    opts = [torch.optim.SGD(c.model.parameters(), lr=a.lr) if a.opt == "sgd"
            else torch.optim.Adam(c.model.parameters(), lr=a.lr) for c in clients]

    os.makedirs(a.out, exist_ok=True)
    report = {}
    for r in range(1, a.rounds + 1):
        shared = server.get_shared()
        for c in clients:
            c.set_shared(shared)
        for c, o in zip(clients, opts):
            local_update(c, o, a.batch, a.steps)
        X = server.step([c.get_shared() for c in clients],
                        weights=[c.train_size for c in clients], mal_idx=[])
        if r in a.dump:
            Xn = X.cpu().numpy().astype(np.float64)
            cum, r2, r2_null = analyze(Xn, P)
            k = a.num_classes - 1
            report[r] = {"excess_r2": r2 - r2_null, "cum_var": cum.tolist(), "r2_PG": r2, "r2_null": r2_null}
            print(f"round {r:3d} | 上位{k}成分の累積寄与 {cum[k-1]:.3f} "
                  f"| 上位1..10: {np.round(cum[:10], 3).tolist()} | R^2(X≈PG) {r2:.3f} (シャッフル対照 {r2_null:.3f})")
    tag = a.label or f"{a.algo}_{a.share}_{a.opt}_b{a.batch}_st{a.steps}_a{a.alpha}_s{a.seed}"
    with open(os.path.join(a.out, tag + ".json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
