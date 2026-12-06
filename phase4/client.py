"""クライアント。

Client     : 共有パラメータを受け取り、ローカル学習し、更新を返す (FedPer 相当)
GPFLClient : GPFL の学習手順。PFLlib の clientgpfl.py に合わせてある。

kd=True で FedKPer の適応的知識蒸留を加える (fed_kper.py)。
教師は「ラウンド開始時に受け取った共有部 + 自分のヘッド」を凍結したもの。
compute_score() で FedKPer の自己申告スコア A · (ε + d) を出す。

悪意クライアントのデータ汚染 (label_flip) はここで行う。
更新汚染 (sign_flip など) はサーバ側でまとめて行う (attacks.poison_updates)。
"""

import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import fed_kper
from attacks import poison_labels


class Client:
    def __init__(
        self,
        client_id,
        model,
        train_dataset,
        test_dataset,
        label_dist,
        batch_size=32,
        lr=1e-3,
        local_epochs=1,
        device="cpu",
        is_malicious=False,
        attack="none",
        attack_params=None,
        optimizer="adam",
        drop_last=False,
        kd=False,
        **kwargs,
    ):
        self.id = client_id
        self.device = device
        self.local_epochs = local_epochs
        self.is_malicious = is_malicious
        self.attack = attack
        self.attack_params = attack_params or {}
        self.label_dist = label_dist  # 真のラベル比率 (解析用)
        self.kd = kd
        self.teacher = None
        self.last_kd_lambda = float("nan")  # 直近ラウンドの λ の平均 (解析用)

        self.model = copy.deepcopy(model).to(device)
        # drop_last=True (PFLlib と同じ) でも、1 バッチに満たない極小クライアントが
        # 一度も学習しなくなるのは避ける
        self.train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            drop_last=drop_last and len(train_dataset) >= batch_size,
        )
        self.test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
        self.train_size = len(train_dataset)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer_name = optimizer
        self.optimizer = self._build_optimizer(lr)

    def _optimizer_class(self):
        # SGD は momentum なし (PFLlib と同じ)
        return {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}[self.optimizer_name]

    def _build_optimizer(self, lr):
        return self._optimizer_class()(self.model.parameters(), lr=lr)

    def set_shared(self, params):
        self.model.set_shared({k: v.to(self.device) for k, v in params.items()})

    def get_shared(self):
        return self.model.get_shared()

    # --- 学習 ---
    def compute_loss(self, x, y):
        """(損失, 生徒の予測 logits) を返す。logits は知識蒸留に使う。"""
        out = self.model(x)
        return self.criterion(out, y), out

    # --- FedKPer: 教師 (ラウンド開始時の自分のモデルを凍結) ---
    def _make_teacher(self):
        self.teacher = copy.deepcopy(self.model).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def teacher_logits(self, x):
        return self.teacher(x)

    def train(self):
        if self.kd:
            self._make_teacher()
        self.model.train()
        total, nb, lams = 0.0, 0, []
        num_classes = self.model.num_classes
        for _ in range(self.local_epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                if self.is_malicious:
                    y = poison_labels(y, num_classes, self.attack, self.attack_params)
                self.optimizer.zero_grad()
                loss, out = self.compute_loss(x, y)
                if self.kd:
                    kd, lam = fed_kper.kd_term(out, self.teacher_logits(x), y)
                    loss = loss + kd
                    lams.append(lam)
                loss.backward()
                self.optimizer.step()
                total += loss.item()
                nb += 1
        self.last_kd_lambda = sum(lams) / len(lams) if lams else float("nan")
        return total / max(nb, 1)

    @torch.no_grad()
    def compute_score(self):
        """FedKPer のスコア A · (ε + d)。A は学習後のモデルの、自分の学習データでの精度
        (悪意クライアントは自分が学習に使ったラベルで測る)。"""
        self.model.eval()
        correct, n = 0, 0
        for x, y in self.train_loader:
            x, y = x.to(self.device), y.to(self.device)
            if self.is_malicious:
                y = poison_labels(y, self.model.num_classes, self.attack, self.attack_params)
            correct += (self.logits(x).argmax(dim=1) == y).sum().item()
            n += len(y)
        self.last_acc = correct / max(n, 1)
        self.last_div = fed_kper.label_diversity(self.label_dist)
        return fed_kper.score(self.last_acc, self.last_div)

    # --- 推論 ---
    def logits(self, x):
        return self.model(x)

    @torch.no_grad()
    def predict(self, loader=None):
        self.model.eval()
        loader = loader or self.test_loader
        preds, trues = [], []
        for x, y in loader:
            x = x.to(self.device)
            preds.append(self.logits(x).argmax(dim=1).cpu())
            trues.append(y)
        if not preds:
            return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)
        return torch.cat(preds), torch.cat(trues)

    def evaluate(self, loader=None):
        preds, trues = self.predict(loader)
        if len(trues) == 0:
            return 0.0
        return (preds == trues).float().mean().item()


class GPFLClient(Client):
    """GPFL のクライアント。

    optimizer="sgd" なら PFLlib の clientGPFL と同じ更新になる
    (3 つの SGD を 1 つにまとめているが、パラメータ群が別なので等価)。
    著者の CNN 用設定は optimizer=sgd, lr=0.005, batch=10, lamda=0.01, mu=0.1。

    既定は Adam のまま (phase3 の FedPer と最適化器をそろえるため)。
      - Adam の weight_decay は SGD と効き方が違うので、mu=0.1 をそのまま移しても等価ではない。
      - norm 項はバッチ全体の Frobenius ノルムなので、バッチサイズの平方根におよそ比例する。
        lamda を決めるときはバッチサイズと組で考える。

    条件入力は「最後に学習した自分の GCE (集約で上書きされる前)」から、学習 1 回につき 1 度だけ作る。
    配布は評価前と次ラウンド開始時の 2 回起きるので、2 回目に集約後の GCE から作り直さないこと。
    第 1 ラウンドは PFLlib と同じく条件入力ゼロ。
    """

    def __init__(self, *args, lamda=0.01, mu=0.0, **kwargs):
        self.lamda = lamda
        self.mu = mu
        self._cond_stale = False  # 学習後、まだ条件入力を作り直していないか
        super().__init__(*args, **kwargs)

        d = self.model.feature_dim
        self.generic_cond = torch.zeros(d, device=self.device)
        self.personal_cond = torch.zeros(d, device=self.device)

        # 自分のラベル比率。PFLlib の sample_per_class に相当。
        # 注意: これはクライアントの自己申告にあたる量で、
        #       FedKPer のスコアや BOBA の推定ラベル比率と突き合わせる対象になる。
        self.sample_per_class = torch.tensor(
            self.label_dist, dtype=torch.float32, device=self.device
        )
        self.gce_frozen = copy.deepcopy(self.model.gce).to(self.device)

    def _build_optimizer(self, lr):
        main, sub = [], []
        for name, p in self.model.named_parameters():
            (sub if name.startswith(("cov.", "gce.")) else main).append(p)
        return self._optimizer_class()(
            [{"params": main, "weight_decay": 0.0},
             {"params": sub, "weight_decay": self.mu}],
            lr=lr,
        )

    # --- 条件入力の更新 ---
    @torch.no_grad()
    def _refresh_conditional_inputs(self):
        """PFLlib の set_GCE と同じく、上書き前のローカル GCE から条件入力を作る。"""
        emb = self.model.gce.all_embeddings(self.device)  # (C, D)
        self.generic_cond = emb.mean(dim=0).detach().clone()
        self.personal_cond = (
            emb * self.sample_per_class.unsqueeze(1)
        ).sum(dim=0).detach().clone()

    def train(self):
        loss = super().train()
        self._cond_stale = True
        return loss

    def set_shared(self, params):
        if self._cond_stale:
            self._refresh_conditional_inputs()   # 上書き前
            self._cond_stale = False
        super().set_shared(params)
        self.gce_frozen = copy.deepcopy(self.model.gce).to(self.device)

    # --- 学習・推論 ---
    def compute_loss(self, x, y):
        feat = self.model.base(x)

        feat_P = self.model.cov(feat, self.personal_cond)
        output = self.model.head(feat_P)

        feat_G = self.model.cov(feat, self.generic_cond)

        loss = self.criterion(output, y)
        loss = loss + self.model.gce(feat_G, y)

        with torch.no_grad():
            emb = self.gce_frozen.embedding(y).detach()
        loss = loss + torch.norm(feat_G - emb, 2) * self.lamda
        return loss, output

    @torch.no_grad()
    def teacher_logits(self, x):
        return self.teacher(x, self.personal_cond)

    def logits(self, x):
        return self.model(x, self.personal_cond)


def build_client(algo, **kwargs):
    if algo in ("fedper", "splitcnn"):
        kwargs.pop("lamda", None)
        kwargs.pop("mu", None)
        return Client(**kwargs)
    if algo == "gpfl":
        return GPFLClient(**kwargs)
    raise ValueError(f"unknown algo: {algo}")
