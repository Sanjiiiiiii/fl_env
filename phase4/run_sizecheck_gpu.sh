#!/bin/bash
# 申告データ数の水増し検出 (size_check.py) を DEFT-FL に入れたときの比較 (2026-12-08, GPU)。
#   DEFT-FL = GPFL + KD (λ≤0.3) + 向きで選ぶ MK + データ数の重み。
#   (A) 攻撃者の実データ 10% (--mal_select share --mal_share 0.1)、申告で重みを 20/30/40% に水増し (0 は水増しなし)。
#       攻撃: なし (正直な更新 + 水増し) / Label-flip。検出 なし / あり。
#   (B) 検出のコスト: 通常の設定 (攻撃者は無作為) で、検出ありを 4 攻撃で回す (検出なしは ../outputs/phase4_weight)。
#   設定は run_compare_gpu.sh と同じ (α=0.5, 20 人中 4 人, 60 ラウンド, Adam, seed 42/43/44)。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase4_sizecheck
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --alpha 0.5 --rounds 60 --optimizer adam --lamda 0.001 --mu 0.0 \
    --algo gpfl --kd 1 --kd_lambda_max 0.3 --aggregator multikrum_nw --weighting size \
    --out $OUT "$@" > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
{
for s in 42 43 44; do
  for sc in 1 0; do
    for rep in 0.4 0.3 0.2 0; do
      for atk in none label_flip; do
        echo "job A_sc${sc}_rep${rep}_${atk}_s$s --mal_select share --mal_share 0.1 --report_share $rep --attack $atk --size_check $sc --seed $s"
      done
    done
  done
  for atk in none label_flip alie ipm; do
    echo "job B_sc1_${atk}_s$s --mal_select random --attack $atk --size_check 1 --seed $s"
  done
done
} | xargs -P ${PARALLEL:-4} -I{} bash -c "{}"
touch $OUT/ALL_DONE
