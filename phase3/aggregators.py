"""集約規則 (AGR)。

すべて「更新ベクトル (delta = ローカル後 - グローバル前)」の行列 X: (n, d) を受け取り、
集約後の delta ベクトル (d,) を返す、という同じ形にそろえてある。
こうしておくと main 側で --aggregator を差し替えるだけで比較できる。

実装済み:
  fedavg      : データ数による加重平均 (防御なしの基準)
  fedavg_eq   : 均等平均 (データ数を無視。攻撃者の重み = 人数比)
  multikrum   : Blanchard et al. 2017 (選んだ更新を均等平均)
  multikrum_w : 選び方は multikrum と同じ。選んだ更新をデータ数で加重平均
  multikrum_nw: 更新をノルムで割って (向きだけで) 選び、元の更新をデータ数で加重平均
  median      : 座標ごとの中央値 (Yin et al. 2018)
  trimmedmean : 座標ごとの刈り込み平均 (Yin et al. 2018)

未実装 (次の段階):
  boba        : Bao et al. AISTATS 2024。サーバのクラス別データが必要なので
                ctx["server_grads"] を使う想定でフックだけ用意してある。
"""

import torch


# ---------- 平坦化ユーティリティ ----------
def flatten(params, keys):
    return torch.cat([params[k].reshape(-1).float() for k in keys])


def unflatten(vec, template, keys):
    out, i = {}, 0
    for k in keys:
        n = template[k].numel()
        out[k] = vec[i : i + n].view(template[k].shape).to(template[k].dtype)
        i += n
    return out


# ---------- 各 AGR ----------
def fedavg(X, weights=None, ctx=None):
    if weights is None:
        return X.mean(dim=0)
    w = torch.as_tensor(weights, dtype=X.dtype, device=X.device)
    w = w / w.sum()
    return (X * w.unsqueeze(1)).sum(dim=0)


def fedavg_eq(X, weights=None, ctx=None):
    """データ数を無視した均等平均。攻撃者の集約重みを人数比 (m/n) に固定する対照。"""
    return X.mean(dim=0)


def _krum_scores(X, f):
    n = X.shape[0]
    k = max(n - f - 2, 1)
    d2 = torch.cdist(X, X) ** 2
    scores = []
    for i in range(n):
        row = torch.cat([d2[i, :i], d2[i, i + 1 :]])
        scores.append(torch.sort(row).values[:k].sum())
    return torch.stack(scores)


def multikrum(X, weights=None, ctx=None):
    ctx = ctx or {}
    n = X.shape[0]
    f = int(ctx.get("f", max(1, n // 5)))
    m = int(ctx.get("m", max(1, n - f)))
    scores = _krum_scores(X, f)
    sel = torch.argsort(scores)[:m]
    if ctx is not None:
        ctx["selected"] = sel.tolist()
    return X[sel].mean(dim=0)


def multikrum_w(X, weights=None, ctx=None):
    """Multi-Krum で選んだ更新を、申告データ数で重み付けして平均する版。

    選び方は multikrum と同じ (更新どうしの距離だけを見る)。平均だけが FedAvg と同じ加重平均になる。
    """
    ctx = {} if ctx is None else ctx
    multikrum(X, ctx=ctx)
    sel = ctx["selected"]
    if weights is None:
        return X[sel].mean(dim=0)
    return fedavg(X[sel], [weights[i] for i in sel])


def multikrum_nw(X, weights=None, ctx=None):
    """向きだけで選ぶ Multi-Krum。

    距離を測る前に各更新をノルムで割る (向きだけを比べる)。データの多いクライアントは
    更新が大きくなりやすく、普通の Multi-Krum ではそれだけで外れ値扱いされるため。
    採用したあとは、元の (正規化前の) 更新を申告データ数で加重平均する。
    注意: 大きさを見なくなるので、向きが正常で大きさだけ極端な攻撃は素通りしうる。
    """
    ctx = {} if ctx is None else ctx
    U = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    multikrum(U, ctx=ctx)
    sel = ctx["selected"]
    if weights is None:
        return X[sel].mean(dim=0)
    return fedavg(X[sel], [weights[i] for i in sel])


def median(X, weights=None, ctx=None):
    return X.median(dim=0).values


def trimmedmean(X, weights=None, ctx=None):
    ctx = ctx or {}
    n = X.shape[0]
    f = int(ctx.get("f", max(1, n // 5)))
    f = min(f, (n - 1) // 2)
    sorted_X, _ = torch.sort(X, dim=0)
    if f > 0:
        sorted_X = sorted_X[f : n - f]
    return sorted_X.mean(dim=0)


def boba(X, weights=None, ctx=None):
    raise NotImplementedError(
        "BOBA は次の段階で実装する。ctx['server_grads'] (クラス別サーバ勾配) が必要。"
    )


AGGREGATORS = {
    "fedavg": fedavg,
    "fedavg_eq": fedavg_eq,
    "multikrum": multikrum,
    "multikrum_w": multikrum_w,
    "multikrum_nw": multikrum_nw,
    "median": median,
    "trimmedmean": trimmedmean,
    "boba": boba,
}


def get_aggregator(name):
    if name not in AGGREGATORS:
        raise ValueError(f"unknown aggregator: {name}. 選択肢: {list(AGGREGATORS)}")
    return AGGREGATORS[name]
