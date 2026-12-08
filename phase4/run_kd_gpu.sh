#!/bin/bash
# DEFT-FL の KD を弱めたときの比較 (2026-12-07, GPU)。
#   λ = min(1/CE(教師), λmax) の上限 λmax を 10 (公式, 比較実験済み) → 1 / 0.3 / 0.1 に下げる。
#   λ は学習初期で 0.4〜0.5、後半は 3 前後なので、λmax 0.3 と 0.1 はほぼ「λ 固定」と同じ。
#   設定は run_compare_gpu.sh と同じ (α=0.5, 20 人中 4 人, 60 ラウンド, Adam, seed 42/43/44)。
#   λmax 10 と KD なし は ../outputs/phase4_compare の結果を使う (GPU どうしなので比べてよい)。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase4_kd
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --alpha 0.5 --rounds 60 --optimizer adam --lamda 0.001 --mu 0.0 \
    --mal_select random --out $OUT "$@" \
    > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
{
for s in 42 43 44; do
  for lm in 1 0.3 0.1; do
    for atk in none label_flip alie ipm; do
      echo "job deftfl_lmax${lm}_${atk}_s$s --method deftfl --kd_lambda_max $lm --attack $atk --seed $s"
    done
  done
done
} | xargs -P ${PARALLEL:-4} -I{} bash -c "{}"
touch $OUT/ALL_DONE
