#!/bin/bash
# DEFT-FL (λ≤0.3) の集約の重みを比べる (2026-12-07, GPU)。
#   score      : スコアのみ (公式 FedKPer)。攻撃 4 条件は ../outputs/phase4_kd にあるので、ここではスコア偽装だけ回す
#   score_size : スコア × データ数
#   size       : データ数のみ
#   攻撃: なし / Label-flip / ALIE / IPM。スコアを使う重みには Label-flip + スコア偽装 (最大スコア申告) も。
#   設定は run_compare_gpu.sh と同じ (α=0.5, 20 人中 4 人, 60 ラウンド, Adam, seed 42/43/44)。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase4_weight
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --alpha 0.5 --rounds 60 --optimizer adam --lamda 0.001 --mu 0.0 \
    --mal_select random --method deftfl --kd_lambda_max 0.3 --out $OUT "$@" \
    > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
{
for s in 42 43 44; do
  for w in score_size size; do
    for atk in none label_flip alie ipm; do
      echo "job ${w}_${atk}_s$s --weighting $w --attack $atk --seed $s"
    done
  done
  for w in score score_size; do
    echo "job ${w}_spoof_s$s --weighting $w --attack label_flip --score_attack max --seed $s"
  done
done
} | xargs -P ${PARALLEL:-4} -I{} bash -c "{}"
touch $OUT/ALL_DONE
