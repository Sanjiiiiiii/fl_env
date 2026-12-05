#!/bin/bash
# データ数の水増し申告攻撃 (2026-12-05, GPU)。
#   FedPer, Adam, FedAvg, α=0.5, 20 人中 4 人が攻撃者, 60 ラウンド, seed 42/43/44。
#   攻撃者は実際には全データの 10% を持つ (--mal_select share --mal_share 0.1)。
#   申告データ数を水増しして、集約での重みを 20/30/40% にする (--report_share)。
#   {なし, Label-flip, ALIE} × 申告 3 段階 × seed 3 本 = 27 件。
#   「なし」は、正直なクライアントが重みだけ偏る対照 (毒なしで重みが偏る効果)。
# 比較の基準 (同じ出力先にある run_share_sweep_gpu.sh の結果):
#   申告なし (重み = 実際の 10%) と、実際に 40% を持つ攻撃者。
# GPU の結果は CPU と混ぜない。止まったら同じコマンドで続きから再開できる。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase3_share_gpu
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock_report; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --algo fedper --alpha 0.5 --rounds 60 --optimizer adam \
    --aggregator fedavg --mal_select share --mal_share 0.1 --out $OUT "$@" \
    > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
for rep in 0.4 0.2 0.3; do for s in 42 43 44; do for atk in alie label_flip none; do
  echo "job report_${atk}_sh0.1_rep${rep}_s$s --attack $atk --report_share $rep --seed $s"
done; done; done | xargs -P ${PARALLEL:-4} -I{} bash -c "{}"
touch $OUT/ALL_DONE_report
