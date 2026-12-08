# Phase4: FedKPer の追加と DEFT-FL (初期案) の組み立て

phase3 のコード (`main.py` `client.py` `aggregators.py` など) を複製し、FedKPer を加えたもの。
phase3 のコードと結果はそのまま残してある。

**既定の設定 (`--kd 0 --weighting size --score_attack none`) では phase3 とまったく同じ結果になる**
(CPU は `check_repro.py`、GPU は GPFL + `multikrum_nw` + Label-flip の 5 ラウンドで一致を確認済み, 2026-12-06)。

## DEFT-FL (初期案) の構成

```
クライアント: GPFL のローカル学習 + FedKPer の適応的知識蒸留
              学習後、自己申告スコア p̄ = A · (ε + d) を計算して、共有パラメータと一緒に送る
サーバ    : (1) 向きだけで Multi-Krum の選別 (multikrum_nw)  … スコアは使わない
            (2) 生き残った集合の中で、スコアを正規化して重み付き平均
```

- 設計仕様 (`設計仕様 DEFT-FL.md` 3.3 節) の「Multi-Krum で選別 → 生き残った集合をスコアで重み付き平均」の順序どおり。
- 仕様との違い (2026-12-06 決定):
  - Step 1 の選別は普通の Multi-Krum ではなく「向きだけで選ぶ Multi-Krum」。
    phase3 の実験 (`outputs/phase3_share_gpu/研究メモ_2026-12-06_ノルムと正規化MultiKrum.md`) で、
    普通の Multi-Krum は更新ノルム (∝ データ数^0.55) が大きい、データの多い正直なクライアントを排除し、
    攻撃なしでも 3.2 pt 精度を落とすと分かったため。普通の Multi-Krum は比較用に残す。
  - 重みは公式の FedKPer どおりスコアのみ (データ数は掛けない)。スコア × データ数は `--weighting score_size` で比較できる。
- クライアント側の堅牢化ペナルティ (β1〜β3、推論時の敵対的攻撃対策) は、仕様の優先順位 4 のとおり今回は入れていない。

## FedKPer の実装 (`fed_kper.py`)

公式実装 (github.com/olivesgatech/FedKPer) に合わせた。

| 項目 | 内容 |
|---|---|
| 損失 | CE(q_k, y) + λ · KL(q_g ‖ q_k)。温度 1、batchmean |
| 教師 q_g | ラウンド開始時に受け取った共有部 + 自分のヘッドを凍結したもの (公式はモデル全体。個別化 FL なのでヘッドは自分のもの) |
| λ | min(1 / CE(q_g, y), 10)。ミニバッチごと、学習データで計算。勾配は流さない |
| 多様性 d | 自分のラベル比率の正規化エントロピー (0〜1) |
| スコア | A · (1e-6 + d)。A は学習後のモデルの、自分の学習データでの精度 |
| 重み | スコア / スコアの合計 (選別後の集合の中で正規化) |

注意: 研究メモの画像の式 `(A)^ε + d` は読み違いで、公式・論文とも `A · (ε + d)` の積。

## 使い方

```bash
cd phase4
# DEFT-FL (GPFL + KD + 向きで選別 + スコア重み)
python main.py --method deftfl --lamda 0.001 --alpha 0.5 --rounds 60 --attack label_flip --mal_select random
# FedKPer (個別化 FL 版: FedPer + KD + スコア重み, 防御なし)
python main.py --method fedkper --alpha 0.5 --rounds 60 --attack none --mal_select random
# スコア偽装攻撃 (悪意側が最大スコア 1.0 を申告)
python main.py --method deftfl --lamda 0.001 --attack label_flip --score_attack max
# 部品ごとに組み合わせる (アブレーション)
python main.py --algo gpfl --lamda 0.001 --kd 1 --weighting score --aggregator multikrum   # 普通の Multi-Krum 版
python main.py --algo gpfl --lamda 0.001 --kd 0 --weighting size  --aggregator multikrum_nw # KD・スコアなし
```

`--method` は `--algo --kd --weighting --aggregator` の既定値をまとめて差し替える。これらを明示すれば、明示した値が優先される (2026-12-07 修正。以前は明示しても上書きされていた)。
GPFL の `--lamda` は phase3 の Adam 組と同じ 0.001 を明示すること (既定値は 0.01)。

## 新しいオプション

| オプション | 値 | 意味 |
|---|---|---|
| `--method` | `deftfl` / `fedkper` | 手法の省略形 |
| `--kd` | 0 / 1 | FedKPer の適応的知識蒸留 |
| `--kd_lambda_max` | 実数 (既定 10) | λ の上限。0.3 が現時点で最良 (`outputs/phase4_kd/研究メモ_2026-12-07_KDの強さ.md`) |
| `--weighting` | `size` / `score` / `score_size` | 集約の重み |
| `--score_attack` | `none` / `max` | スコア偽装攻撃 (悪意側が最大スコアを申告) |

## 追加で記録されるもの (結果の .json)

| キー | 内容 |
|---|---|
| `scores_per_round` | 各クライアントの申告スコア (ラウンドごと) |
| `kd_lambda_per_round` | 各クライアントの λ の平均 (ラウンドごと) |
| `mal_weight_per_round` / `mal_weight_mean` | 悪意側の重みの合計 (選別前) |

## 動作確認で分かったこと (seed 42, 10 ラウンド, 攻撃者は実データ 10%)

- 正直なクライアントのスコアは 0.14〜0.63 (主にラベルの多様性 d で決まる)。
- スコアはデータ数を使わないので、攻撃者 (実データ 10%) が正直に申告しても重みは 19% になる。
- 最大スコアを偽装すると、選別前の重みは 40% まで上がる。
- λ は学習初期は 0.4〜0.5、10 ラウンドで約 1 (教師の精度が上がるほど大きくなる)。

## 次にやること

- 比較実験: FedAvg / GPFL 単体 / Multi-Krum 単体 / FedKPer / DEFT-FL を、攻撃 {なし, Label-flip, ALIE, IPM, スコア偽装} × seed 3 本で回す。
- アブレーション: DEFT-FL から KD を外す / スコア重みを外す / 選別を普通の Multi-Krum にする。
