"""評価指標。

  mean_acc   : 正常クライアントのローカル精度の単純平均
  worst_acc  : 正常クライアントの最低精度。ただしテスト件数が
               worst_min_test 未満のクライアントは除く。
               テスト 2 件のクライアントの精度は 0/0.5/1 しか取らず、
               最低値がそのノイズに支配されてしまうため。
  pooled_acc : 全正常クライアントの予測をまとめたサンプル加重精度
  recall     : まとめた予測でのクラス別再現率
  min_recall : その最小値 (どれか 1 クラスが捨てられていないか)
  asr        : 標的型攻撃の成功率。正常クライアントのテストで、真のラベルが src の
               サンプルのうち tgt と予測された割合 (target=(src, tgt) のときだけ)
  global_acc : 公式テストセット (全クラス均等ではないが共通) での正常クライアント平均精度。
               共有表現の汎化を見るため。個別ヘッドなので Local では低く出るのが普通。
"""

import numpy as np
import torch


def evaluate_clients(clients, benign_ids, num_classes, worst_min_test=5, target=None):
    records, preds, trues = [], [], []
    for i in benign_ids:
        p, t = clients[i].predict()
        if len(t) == 0:
            continue
        acc = (p == t).float().mean().item()
        records.append({"id": i, "acc": acc, "n": int(len(t))})
        preds.append(p)
        trues.append(t)

    if not preds:
        return {
            "mean_acc": 0.0, "worst_acc": 0.0, "pooled_acc": 0.0,
            "min_recall": 0.0, "recall": [0.0] * num_classes,
            "worst_id": -1, "n_small": 0, "asr": float("nan"),
        }

    p = torch.cat(preds).numpy()
    t = torch.cat(trues).numpy()

    recall = []
    for c in range(num_classes):
        mask = t == c
        recall.append(float((p[mask] == c).mean()) if mask.sum() > 0 else float("nan"))
    valid = [r for r in recall if not np.isnan(r)]

    asr = float("nan")
    if target is not None:
        src, tgt = target
        mask = t == src
        if mask.sum() > 0:
            asr = float((p[mask] == tgt).mean())

    big = [r for r in records if r["n"] >= worst_min_test] or records
    worst = min(big, key=lambda r: r["acc"])

    return {
        "mean_acc": float(np.mean([r["acc"] for r in records])),
        "worst_acc": float(worst["acc"]),
        "worst_id": int(worst["id"]),
        "n_small": int(len(records) - len(big)),
        "pooled_acc": float((p == t).mean()),
        "min_recall": float(np.min(valid)) if valid else 0.0,
        "recall": recall,
        "asr": asr,
    }


def evaluate_global(clients, benign_ids, loader):
    """各正常クライアント (共有部 + 自分のヘッド) を共通テストで測り、平均する。"""
    accs = [clients[i].evaluate(loader) for i in benign_ids]
    return float(np.mean(accs)) if accs else 0.0


def shared_features(model, x):
    """共有部だけを通した特徴。SplitCNN: neck(base(x)) / GPFLNet: base(x)。"""
    h = model.base(x)
    if hasattr(model, "neck") and getattr(model, "share_neck", False):
        h = model.neck(h)
    return h


@torch.no_grad()
def _extract(model, dataset, idx, device):
    xs, ys = [], []
    for i in range(0, len(idx), 512):
        batch = [dataset[j] for j in idx[i:i + 512]]
        x = torch.stack([b[0] for b in batch]).to(device)
        xs.append(shared_features(model, x).cpu())
        ys.append(torch.tensor([b[1] for b in batch]))
    return torch.cat(xs), torch.cat(ys)


def linear_probe(model, dataset, num_classes, device="cpu", epochs=300, seed=0):
    """共有部を固定し、新しい線形ヘッドを全クラスを含む共通データで学習して測る。

    個別ヘッドを一切通さないので「共有層そのものがどれだけ壊れたか」を直接見られる。
    データは公式テストセットを固定シードで半分に分け、前半で学習・後半で評価する
    (公式テストはクラス均等ではない。1 クラス 243〜666 件)。
    返り値: (probe_acc, probe_min_recall)
    """
    model.eval()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(dataset))
    half = len(perm) // 2
    Xtr, ytr = _extract(model, dataset, perm[:half].tolist(), device)
    Xte, yte = _extract(model, dataset, perm[half:].tolist(), device)
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd

    g = torch.Generator().manual_seed(seed)
    lin = torch.nn.Linear(Xtr.shape[1], num_classes)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.01)
        lin.bias.zero_()
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(Xtr), ytr).backward()
        opt.step()
    with torch.no_grad():
        p = lin(Xte).argmax(1)
    acc = float((p == yte).float().mean())
    rec = [float((p[yte == c] == c).float().mean()) for c in range(num_classes) if (yte == c).any()]
    return acc, float(min(rec))
