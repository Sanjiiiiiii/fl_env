"""申告データ数の水増し検出 (更新ノルムと申告データ数の整合性)。

phase3 の観察: 正直なクライアントの更新ノルムはデータ数のほぼ 0.55 乗に比例する
(`outputs/phase3_share_gpu/研究メモ_2026-12-06_ノルムと正規化MultiKrum.md`)。
申告データ数を水増ししたクライアントは、申告に比べて更新が小さすぎるので、この関係からずれる。

毎ラウンド:
  x_i = log(申告データ数),  y_i = log(更新ノルム)
  y = a·x + b を当てはめる。傾き a は固定 (既定 0.55)、切片 b は median(y - a·x) (半数近くまで外れ値に強い)
  ノルムから逆算したデータ数との差  r_i = x_i - (y_i - b) / a   (> 0 なら申告が大きすぎる)
  r_i をラウンドをまたいで平均した r̄_i が log(tol) を超えた分だけ、重みを縮める:
    w_i ← w_i · exp(-max(0, r̄_i - log tol))
  (水増しの実効倍率がおよそ tol 倍で頭打ちになる)

傾きを当てはめで推定しないのは、水増ししたクライアントに引っ張られて傾きが小さくなり
(0.55 → 0.35)、正直なクライアントとの区別がつかなくなるため (2026-12-08 に記録済みのノルムで確認)。
傾きはデータとモデルによって変わりうるので、`--size_check_slope` で指定する。

ノルムが申告より大きすぎる (r̄ < 0) 方向は何もしない (重みを増やすことはしない)。
IPM のように更新を大きくする攻撃は、ここではなく選別 (向きで選ぶ Multi-Krum) で扱う。
"""

import math

import numpy as np


class SizeCheck:
    def __init__(self, slope=0.55, tol=1.5):
        self.slope = slope
        self.log_tol = math.log(tol)
        self.sum_r = None
        self.rounds = 0
        self.last_rbar = None
        self.last_factor = None

    def adjust(self, norms, weights):
        x = np.log(np.maximum(np.asarray(weights, dtype=float), 1e-12))
        y = np.log(np.maximum(np.asarray(norms, dtype=float), 1e-12))
        b = np.median(y - self.slope * x)
        r = x - (y - b) / self.slope
        self.sum_r = r if self.sum_r is None else self.sum_r + r
        self.rounds += 1
        rbar = self.sum_r / self.rounds
        factor = np.exp(-np.maximum(0.0, rbar - self.log_tol))
        self.last_rbar = rbar
        self.last_factor = factor
        return [float(w * f) for w, f in zip(weights, factor)]
