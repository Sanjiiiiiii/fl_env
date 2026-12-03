#!/bin/bash
# 修正版 GPFL と FedPer の比較 (2026-11-30)。攻撃なし, α=0.5, 悪意枠 4 人は無作為 (正直に振る舞う)。
#   adam: lr 0.001, batch 32, 60 ラウンド。GPFL は lamda 0.001, mu 0 (これまでの設定)
#   sgd : lr 0.005, batch 10, drop_last, 200 ラウンド。GPFL は lamda 0.01, mu 0.1 (著者の CNN 用設定)
# 終わったものは done/ に印が残る。止まったら同じコマンドで続きから再開できる。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export OUT=../outputs/phase3_v4_gpfl
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cpu --alpha 0.5 --attack none --mal_select random --out $OUT "$@" \
    > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
for s in 42 43 44; do for agg in fedavg local; do
  for algo in fedper gpfl; do
    echo "job adam_${algo}_${agg}_s$s --algo $algo --aggregator $agg --seed $s --rounds 60 --optimizer adam --lamda 0.001 --mu 0.0"
    echo "job sgd_${algo}_${agg}_s$s --algo $algo --aggregator $agg --seed $s --rounds 200 --optimizer sgd --lr 0.005 --batch_size 10 --drop_last --lamda 0.01 --mu 0.1"
  done; done; done | xargs -P 5 -I{} bash -c "{}"
touch $OUT/ALL_DONE
