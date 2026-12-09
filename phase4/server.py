"""サーバ。

やること:
  1. 共有パラメータを配る
  2. 集めた更新を行列 X (n, d) にする
  3. 更新汚染型の攻撃を適用する
  4. 差し替え可能な集約規則で 1 本の更新にまとめる
  5. 共有パラメータへ反映する
"""

import torch

from aggregators import flatten, get_aggregator, unflatten
from attacks import poison_updates


class Server:
    def __init__(self, global_model, aggregator="fedavg", device="cpu", agg_ctx=None, size_check=None,
                 norm_clip=0.0):
        self.device = device
        self.global_model = global_model.to(device)
        self.aggregator_name = aggregator
        self.aggregator = get_aggregator(aggregator)
        self.keys = self.global_model.shared_keys()
        self.agg_ctx = agg_ctx or {}
        self.last_selected = None
        self.size_check = size_check  # size_check.SizeCheck: 申告データ数の水増し検出 (None なら使わない)
        self.last_weights = None
        self.norm_clip = norm_clip  # > 0 なら、各更新のノルムを (この値 × 全員のノルムの中央値) で切る
        self.last_clipped = None

    def get_shared(self):
        return self.global_model.get_shared()

    def step(self, client_params_list, weights, mal_idx, attack="none", attack_params=None):
        """1 ラウンド分の集約。"""
        template = self.get_shared()
        g = flatten(template, self.keys).to(self.device)

        X = torch.stack(
            [flatten(p, self.keys).to(self.device) - g for p in client_params_list]
        )
        X = poison_updates(X, mal_idx, attack, attack_params)
        # 適応的な水増し: 悪意側は申告データ数の水増しに見合うよう、更新を mal_scale 倍に拡大する
        mal_scale = (attack_params or {}).get("mal_scale", 1.0)
        if mal_scale != 1.0 and len(mal_idx) > 0:
            X = X.clone()
            X[list(mal_idx)] *= mal_scale
        self.last_norms = X.norm(dim=1).tolist()
        if self.size_check is not None and weights is not None:
            weights = self.size_check.adjust(self.last_norms, weights)
        self.last_weights = weights
        if self.norm_clip > 0:
            norms = X.norm(dim=1)
            cap = self.norm_clip * norms.median()
            factor = (cap / norms.clamp_min(1e-12)).clamp(max=1.0)
            self.last_clipped = (factor < 1.0).nonzero().flatten().tolist()
            X = X * factor.unsqueeze(1)

        ctx = dict(self.agg_ctx)
        delta = self.aggregator(X, weights=weights, ctx=ctx)
        self.last_selected = ctx.get("selected")

        new_flat = g + delta
        self.global_model.set_shared(unflatten(new_flat, template, self.keys))
        return X
