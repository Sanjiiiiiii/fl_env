#!/bin/bash
# データ数で重み付けする Multi-Krum (multikrum_w) の検証 (2026-12-05, GPU)。
#   FedPer, Adam, α=0.5, 20 人中 4 人が攻撃者, 60 ラウンド, seed 42/43/44, f=4 (16 人を採用)。
#   (a) 攻撃なしで、均等平均の Multi-Krum の精度低下が加重平均で戻るか
#   (b) 正直な更新 + 水増し申告 (実際 10% -> 重み 40%) が Multi-Krum を素通りするか
#   (c) データの多い攻撃者 (実際 40%) を Multi-Krum が排除できるか
#   攻撃者 = {実際 10% (申告なし / 申告 40%), 実際 40%} × 集約 {multikrum, multikrum_w}
#     × 攻撃 {なし, Label-flip, ALIE} × seed 3 本。multikrum は申告を使わないので申告 40% は回さない。計 45 件。
# FedAvg と Local の基準は run_share_sweep_gpu.sh / run_report_sweep_gpu.sh の結果 (同じ出力先) を使う。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase3_share_gpu
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock_mkw; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --algo fedper --alpha 0.5 --rounds 60 --optimizer adam \
    --mal_select share --out $OUT "$@" \
    > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
for s in 42 43 44; do for atk in none label_flip alie; do
  for agg in multikrum multikrum_w; do
    echo "job ${agg}_${atk}_sh0.1_s$s --aggregator $agg --attack $atk --mal_share 0.1 --seed $s"
    echo "job ${agg}_${atk}_sh0.4_s$s --aggregator $agg --attack $atk --mal_share 0.4 --seed $s"
  done
  echo "job multikrum_w_${atk}_sh0.1_rep0.4_s$s --aggregator multikrum_w --attack $atk --mal_share 0.1 --report_share 0.4 --seed $s"
done; done | xargs -P ${PARALLEL:-4} -I{} bash -c "{}"
touch $OUT/ALL_DONE_mkw
