"""FedKPer の部品 (適応的知識蒸留・スコア)。

公式実装 (github.com/olivesgatech/FedKPer, algorithms/fedkper/loss.py と ClientTrainer.py) に合わせてある。

  損失   : l = CE(q_k, y) + λ · KD(q_g, q_k)
           KD = τ² · KL(q_g || q_k)  (τ = 1, batchmean)
           λ  = min(1 / (CE(q_g, y) + 1e-8), 10)   ミニバッチごと、学習データで計算。勾配は流さない
  多様性 : d_k = -Σ_c π_c log(π_c + 1e-12) / log(C + 1e-12)   (0〜1 に収める)
  スコア : p̄_k = A_k · (ε + d_k)    ε = 1e-6
           A_k = 学習後のローカルモデルの、自分の学習データでの精度
  重み   : p_k = p̄_k / Σ_j p̄_j    (データ数は掛けない)

注意 (公式との違い):
  - 公式はモデル全体を集約し、教師は「受け取ったグローバルモデル」そのもの。
    ここは個別化 FL (FedPer / GPFL) なので、教師は「受け取った共有部 + 自分のヘッド」を
    ラウンド開始時に凍結したもの (個別ヘッドはサーバにないため)。
  - メモの画像の式 (A^ε + d) は読み違いで、公式・論文とも A · (ε + d) の積。
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

LAMBDA_MAX = 10.0
TAU = 1.0
SCORE_EPS = 1e-6


def kd_term(student_logits, teacher_logits, y):
    """λ · KD を返す。teacher_logits は no_grad で計算済みのもの。"""
    with torch.no_grad():
        lam = (1.0 / (F.cross_entropy(teacher_logits, y) + 1e-8)).clamp(max=LAMBDA_MAX)
        q_g = torch.softmax(teacher_logits / TAU, dim=1)
    log_q_k = F.log_softmax(student_logits / TAU, dim=1)
    kl = F.kl_div(log_q_k, q_g, reduction="batchmean") * TAU ** 2
    return lam * kl, float(lam)


def label_diversity(label_dist, eps=1e-12):
    """正規化ラベルエントロピー d_k (0〜1)。label_dist は比率でも件数でもよい。"""
    p = np.asarray(label_dist, dtype=float)
    p = p / (p.sum() + eps)
    h = -(p * np.log(p + eps)).sum()
    return float(np.clip(h / math.log(len(p) + eps), 0.0, 1.0))


def score(acc, diversity, eps=SCORE_EPS):
    """非正規化スコア p̄_k = A · (ε + d)。"""
    return max(float(acc), 0.0) * (eps + float(diversity))
