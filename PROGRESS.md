# DEFT-FL 進捗まとめと次の手順 (2026-12-02 時点)

この文書だけ読めば、別の PC (別の Claude Code を含む) で実験を引き継げるように書いている。
上から順に読めばよい。すぐ再開したい場合は「5. 別の PC での再開手順」へ。

---

## 0. 用語

| 用語 | 意味 |
|---|---|
| FL | 連合学習。各クライアントが手元のデータで学習し、サーバはモデルの更新だけを集めて平均する |
| PFL | 個別化 FL。共有部 (特徴抽出) は全員で集約し、最後の層 (ヘッド) は各自が手元に持つ |
| FedPer | 最も単純な PFL。共有部とヘッドを分けるだけ。このリポジトリでは比較の基準 |
| GPFL | CoV (条件付きバルブ) と GCE (クラス埋め込み) を加えた PFL。DEFT-FL の土台 |
| Multi-Krum | 他の更新と距離が遠い更新を捨てる防御的な集約 |
| BOBA | 「正常な更新はラベル比率で決まる低次元の空間に乗る」という前提で外れ値を捨てる防御 |
| FedKPer | クライアントの自己申告スコアで集約の重みを決める手法 |
| Local | 連合せず各自が単独で学習。連合の効果を測る下限 |
| α | Dirichlet 分割の偏りの強さ。小さいほどクライアントごとのラベルが偏る |
| headroom (余地) | Local と FedAvg の差。攻撃が壊せる「連合の利得」の上限 |

## 1. 研究の目的と方針

- **DEFT-FL** = GPFL + Multi-Krum + FedKPer。まずこれを完成させ、その上に BOBA を載せる。
- 新規性の軸はまだ決まっていない。実験で「どこに既存手法の穴があるか」を探している。
- 研究ログ (PDF「DEFT-FL 研究ログ」) の優先順位:
  脅威モデル強化 → 無作為な攻撃者 → FedKPer + スコア偽装攻撃 → DEFT-FL 完成 →
  BOBA の前提確認 → BOBA 実装 → 時間差のアイデア → 全体精度 → seed 3 本以上 → 笹田さんへ報告。
- 受けた指摘 (2026-11 下旬):
  1. 被害の大きさは「壊せる余地」と比べて判断し、攻撃下の全体テスト精度も示すこと。
  2. BOBA の前提が崩れる原因に「個別ヘッド」を加え、4 段階で切り分けること:
     (a) FedSGD + 全体共有 → (b) 多ステップ SGD → (c) Adam → (d) 個別ヘッド。

## 2. 環境とコード

- データ: BloodMNIST (8 クラス)。`data/bloodmnist.npz` は git に入っている。
- 環境: conda 環境 `fl_env` (Python 3.10.21, torch 2.14.1, numpy 2.2.6)。
  作り方は `conda env create -f enviroment.yml` か `pip install -r requirements-fl_env.txt`。
- 研究室 PC: WSL2, CPU のみ 16 コア, メモリ約 7.6 GB。**実験はすべて CPU で回している。**
- 実験コードはすべて `phase3/` にある。`phase1/` と `phase2/` は古い版。

| ファイル | 役割 |
|---|---|
| `phase3/main.py` | 1 回の実験。主なオプション: `--algo {fedper,gpfl}` `--aggregator {local,fedavg,multikrum,median,trimmedmean}` `--attack {none,label_flip,targeted_flip,sign_flip,gaussian,ipm,alie}` `--mal_select {first,random}` `--optimizer {adam,sgd}` `--lr` `--batch_size` `--drop_last` `--lamda` `--mu` |
| `phase3/client.py` | クライアント (FedPer 用 `Client`、GPFL 用 `GPFLClient`) |
| `phase3/models.py` | `SplitCNN` (FedPer)、`GPFLNet` (GPFL) |
| `phase3/aggregators.py` / `server.py` | 集約規則とサーバ |
| `phase3/attacks.py` | 攻撃 |
| `phase3/metrics.py` | 指標 (下表) |
| `phase3/run_grid.py` | 条件の組み合わせをまとめて回す |
| `phase3/boba_premise.py` | BOBA の前提チェックと切り分け (a)〜(e) |
| `phase3/run_threat_v2.sh` / `analyze_v2.py` | 脅威グリッド (11/25) の実行と集計 |
| `phase3/run_probe_v3.sh` | 線形プローブ付き脅威グリッド + BOBA 切り分け (**未完了**) |
| `phase3/run_gpfl_v4.sh` / `analyze_v4.py` | 修正版 GPFL と FedPer の比較 (**9/24 完了、実行途中**) |
| `phase3/check_repro.py` | 別の PC で結果が再現するかの確認 (5 で使う) |

指標 (悪意枠のクライアントは評価から除く):

| 指標 | 意味 |
|---|---|
| `mean_acc` | 各クライアントが自分の分布のテストデータで測った精度の平均 |
| `worst_acc` | その最小値 |
| `min_recall` | クラス別再現率の最小値 (少数派クラスが捨てられていないか) |
| `global_acc` | 公式テスト 2000 件で測った精度の平均 (共有部 + 自分のヘッド) |
| `probe_acc` | 共有部を固定して線形層だけ学習し直した精度。共有部そのものの質を見る |
| `asr` | 標的型攻撃の成功率 |
| `n_mal_kept` | Multi-Krum が採用した悪意クライアント数 |

結果は `outputs/<実験名>/<設定タグ>.csv` (5 ラウンドごとの指標) と同名の `.json` (設定と最終値)。

## 3. これまでの経緯

| 時期 | 内容 | 結果の場所 |
|---|---|---|
| 2026-09〜10-12 | phase1: FedAvg の土台、Dirichlet 分割 | `outputs/phase1` |
| 2026-10〜11 | phase2: 攻撃と GPFL もどき (実体は FedPer だった) | `outputs/phase2` |
| 〜2026-11-19 | phase3: 集約・攻撃を差し替え式に作り直し。GPFL (CoV + GCE) を追加 | `outputs/phase3` |
| 2026-11-25 | 脅威モデル強化: 無作為な攻撃者、標的型反転、ALIE、全体精度、seed 3 本 | `outputs/phase3_v2`、メモ `outputs/phase3_v2/研究メモ_2026-11-25.md` |
| 2026-11-25 | 線形プローブ付きグリッドと BOBA 切り分け | `outputs/phase3_v3` (**開始直後に停止、結果なし**) |
| 2026-11-30 | GPFL を公式実装と照合し、ずれを修正 (下記 4.3) | コード (`_fix1`) |
| 2026-11-30〜 | 修正版 GPFL と FedPer の比較 (24 件) | `outputs/phase3_v4_gpfl` (**9/24 完了**) |

## 4. 分かったこと

確度の目安: **確実** = seed 3 本以上で一貫 / **暫定** = seed 1〜2 本 / **仮説** = 実験で確かめていない。

### 4.1 脅威グリッド (FedPer, α=0.5, 20 人中 4 人が無作為に攻撃者, 60 ラウンド, seed 42/43/44)

| 集約 | 攻撃 | mean_acc | global_acc |
|---|---|---|---|
| Local | — | 0.831 | 0.579 |
| FedAvg | なし | 0.884 | 0.699 |
| FedAvg | Label-flip | 0.879 | 0.697 |
| FedAvg | Targeted | 0.881 | 0.697 |
| FedAvg | ALIE | 0.876 | 0.682 |
| Multi-Krum | なし | 0.855 | 0.642 |
| Multi-Krum | Label-flip / Targeted / ALIE | 0.848 / 0.846 / 0.846 | 0.639 / 0.635 / 0.628 |

- **確実:** この設定では、ラベル反転系と ALIE の被害は小さい。壊せる余地 (Local→FedAvg) は
  mean_acc で 5.3 pt、global_acc で 12.0 pt。そのうち失われた割合は、FedAvg で
  Label-flip 10% (global 1%)、Targeted 6% (2%)、ALIE 17% (12%)。ただし seed 43 の ALIE は約 35%。
  seed 43 では攻撃者 4 人が全データの 38.2% を持っていた。
- **確実:** 攻撃がなくても、Multi-Krum は精度を下げる (mean_acc -2.9 pt、global_acc -5.7 pt)。
- **確実:** ALIE (z=0.157) は Multi-Krum に毎回採用される (4.0/4) が、被害は小さい。IPM (大ノルム) は排除される。
- **暫定:** Multi-Krum がデータの多い正直なクライアントを捨てる挙動は、seed 43 の 1 例だけ。
- **仮説:** 「個別ヘッドが共有部への汚染を吸収する」。線形プローブの実験 (未完了) で確かめる。
- ASR (1.5〜2.4%) は、攻撃なしでの同じ誤分類率を測っていないので、攻撃の効果とはまだ言えない。

### 4.2 BOBA の前提 (FedPer, Adam, 攻撃なし, seed 42)

- 正常な更新の上位 7 (= クラス数 - 1) 成分の寄与率は 0.59〜0.84。7 で頭打ちになる「肘」はない。
- ラベル比率で更新を説明できる度合い (R²) は、ラウンドが進むとシャッフル対照 (約 0.36) まで下がる。
- **確実 (この設定では):** BOBA の前提は成り立っていない。
- **仮説:** 原因の候補は Adam、多ステップ更新、個別ヘッド。切り分け (a)〜(e) は**未実施**。
  (a) の動作確認 (smoke test) だけは行い、寄与率がちょうど 1.000 になった (前提どおり)。

### 4.3 GPFL の実装を公式と照合 (2026-11-30)

- 損失や CoV/GCE の式は公式 (PFLlib の clientGPFL) と同じ。
- ずれていたので直したもの: 条件入力を更新するタイミング、1 ラウンド目の扱い、Local の扱い。
  修正後の結果ファイル名には `_fix1` が付く。**`_fix1` のない GPFL の結果は使わない。**
- 修正後、公式の clientGPFL と 12 ラウンド並べて、共有パラメータと条件入力が完全に一致した
  (SGD, 4 クライアント)。FedPer の結果は修正の前後で変わらない (確認済み)。
- 切り替えで公式に合わせられるもの: 最適化器、lr、lamda、mu、バッチ、drop_last、ラウンド数。
- 意図して公式と違うままのもの: モデル (5×5 畳み込み 2 層・512 次元ではなく 3×3 畳み込み 3 層・256 次元)、
  入力の値域 ([0,1])、データ分割。
- 注意: Multi-Krum で使う距離のうち、共有部本体が 53%、CoV が 41%、GCE が 6% を占める。
  GPFL では Multi-Krum の判定が CoV に大きく引っ張られる。

### 4.4 修正版 GPFL と FedPer の比較 (途中結果, **暫定**)

完了した 9 件だけの集計。seed が揃っていないので、結論には使わない。

| 組 | 評価時点 | GPFL − FedPer (mean_acc) | seed |
|---|---|---|---|
| Adam, FedAvg | 60 ラウンド | -0.007 (probe_acc -0.024) | 42, 43 |
| Adam, Local | 60 ラウンド | +0.003 | 42 |
| SGD, FedAvg | 60 ラウンド | -0.307 | 42 |
| SGD, FedAvg | 200 ラウンド | -0.000 (global_acc -0.029) | 42 |

- SGD 組は 200 ラウンドでもまだ収束していない。seed 42 の mean_acc は FedPer が 0.80 で、Adam 組の 0.88 より低い。
- SGD の GPFL は 20〜60 ラウンドで 0.417 のまま止まり、その後に上がり始める。
  60 ラウンド時点の差 (-0.307) は、この立ち上がりの遅さによるもの。
- 今のところ「GPFL が FedPer に勝つ」証拠はない。24 件そろってから判断する。

### 4.5 再現性について (2026-12-02 に判明)

- **同じ PC でも、CPU のスレッド数が変わると結果が変わる。** スレッド 3 では完全に一致し、
  16 では 5 ラウンド目の min_recall が 0.05 ずれた。
- 実行スクリプトは `OMP_NUM_THREADS` と `MKL_NUM_THREADS` を固定している (v4 は 3、v2 は 4)。
  回し直すときも同じ値を使う。並列数 (`xargs -P`) は結果に影響しない。
- 別の PC では CPU の種類が違うので、スレッド数が同じでも一致するとは限らない。
  必ず `check_repro.py` で確認する。

## 5. 別の PC での再開手順

研究室 PC の実験は 9/24 完了の時点で止まっている (12/2 の再起動で途中の 5 件は消えた)。
完了した 9 件の結果と `done/` の印は git に入っている。

```bash
# 1. コードと結果を取得
git clone git@github.com:Sanjiiiiiii/fl_env.git deft_fl   # 既にあれば: cd deft_fl && git pull
cd deft_fl

# 2. 環境 (miniconda が ~/miniconda3 にある前提。実行スクリプトがこのパスを使う)
conda env create -f enviroment.yml     # 失敗したら: conda create -n fl_env python=3.10 && pip install -r requirements-fl_env.txt
conda activate fl_env

# 3. 再現性の確認 (CPU で 30 秒ほど。最後の行に OK か NG が出る)
cd phase3 && python check_repro.py
```

**3 の結果で分岐する:**

- **OK (最大差 1e-4 以下):** 研究室 PC の 9 件と混ぜてよい。残りの 15 件だけ回す。
- **NG:** 混ぜると、seed ごとの GPFL − FedPer の差に PC の違いが入る。
  `outputs/phase3_v4_gpfl` の中身を空にして、24 件すべて回し直す
  (`rm -rf ../outputs/phase3_v4_gpfl/done ../outputs/phase3_v4_gpfl/*.csv ../outputs/phase3_v4_gpfl/*.json`)。

```bash
# 4. 実行 (端末を閉じても止まらない。止まっても同じコマンドで、完了分を飛ばして再開する)
setsid nohup ~/deft_fl/phase3/run_gpfl_v4.sh > /dev/null 2>&1 < /dev/null &

# 進み具合 (24 になれば完了。最後に ALL_DONE ができる)
ls ~/deft_fl/outputs/phase3_v4_gpfl/done | wc -l
tail -n 2 ~/deft_fl/outputs/phase3_v4_gpfl/logs/*.txt
grep -l Traceback ~/deft_fl/outputs/phase3_v4_gpfl/logs/*.txt   # 何も出なければエラーなし

# 5. 集計 (途中でも、終わった分だけ集計できる)
python ~/deft_fl/phase3/analyze_v4.py
```

- `run_gpfl_v4.sh` は 5 並列 × 3 スレッドで、16 コア程度を想定している。コアが少ない PC では
  `xargs -P 5` の数を減らしてよい (結果は変わらない)。`OMP_NUM_THREADS=3` は変えない。
- 必要なメモリは 1 件あたり約 0.9 GB、5 並列で約 4.5 GB。
- 所要時間 (研究室 PC と同程度の CPU の場合): 残り 15 件で約 2〜3 時間、24 件すべてなら約 4 時間。
  内訳: Adam 60 ラウンドが 1 件 15 分前後、SGD 200 ラウンドが 1 件 60 分前後。
- **GPU では回さない** (`--device cpu` のまま)。GPU は計算順序が違うので、研究室 PC の結果と比べられない。
- 中断するときは `pkill -STOP -f 'main\.py.*phase3_v4_gpfl'`、再開は `pkill -CONT -f ...` (同じパターン)。
  一時停止中は PC を再起動しないこと。再起動すると途中の分は最初からになる。
- 実行中の結果と再開の印 (`done/`) は、終わったらコミットしておく。

## 6. 次にやること (上から順に)

1. **修正版 GPFL と FedPer の比較を完走させて集計する** (上の 5)。
   - 見ること: seed 3 本の GPFL − FedPer の差 (mean_acc、min_recall、global_acc、probe_acc)。
     Adam 組と SGD 組それぞれで、FedAvg − Local (連合の利得) も比べる。
   - SGD 組は 200 ラウンドで収束していない可能性が高い。csv の 160〜200 ラウンドで
     まだ上がっているなら、「SGD 組は未収束」と明記する。ラウンドを増やすかは結果を見て決める。
   - Adam 組と SGD 組は lr・バッチ・ラウンド数も違うので、組どうしの差を「最適化器の効果」とは読まない。
   - 結果は `outputs/phase3_v4_gpfl/研究メモ_<日付>.md` にまとめる (11/25 のメモと同じ形式)。
2. **線形プローブ付き脅威グリッドと BOBA 切り分け (a)〜(e) を回す** (`phase3/run_probe_v3.sh`)。
   11/25 に開始直後に止まり、結果はない。受けた指摘への回答に必要。
   - 実行前に `run_gpfl_v4.sh` と同じように、`done/` の印で再開できる形に直す
     (今は印がなく、止まると全部やり直しになる)。
   - 指摘 1 への回答: 共有部の被害を probe_acc で見て、「ヘッドが吸収する」仮説を確かめる。
   - 指摘 2 への回答: (a)→(e) のどこで BOBA の前提 (肘、R²) が崩れるかを見る。
3. **ASR の基準を測る**: 攻撃なしで、標的クラスが標的先に誤分類される率を測り、ASR から差し引く。
4. **FedKPer + スコア偽装攻撃を実装する** (研究ログの優先順位で次)。
   集約の重みそのものを歪める攻撃は、ヘッドによる吸収を受けにくいはず (仮説)。
5. 1〜4 の結果を見て、DEFT-FL の組み立てと BOBA を載せるかを決める。
   候補: ALIE の z を掃引 (0.16 / 0.5 / 1 / 2) して「検出」と「被害」の境界を描く、
   GPFL の lamda / mu の調整、GPFL で同じ脅威グリッドを回す。
6. seed 3 本以上でそろった結果を、笹田さんへの報告にまとめる。

## 7. 注意 (はまりやすい点)

- `_fix1` のない GPFL の結果 (`outputs/phase3/` の gpfl_*) は修正前の版なので使わない。
- `outputs/phase3/` の古い結果は、攻撃者が先頭 4 人固定 (`--mal_select first`)。
  `phase3_v2` 以降は無作為 (`random`) なので、混ぜない。
- 悪意枠の 4 人は、攻撃なしの実験でも評価から除いている (攻撃あり/なしで同じ顔ぶれを比べるため)。
- Local モードは公式実装にはない。ここでは「自分 1 人だけの連合」として GPFL の手順をそのまま回す。
- `outputs/phase3_v4_gpfl/logs/` には、研究室 PC で途中まで回った 5 件のログが残っている。
  回し直すと上書きされるので気にしなくてよい。
- 結果の解釈では、seed 1〜2 本の差を結論にしない。差は seed ごとの値と並べて示す。
