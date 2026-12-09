#!/bin/bash
# 適応的な水増し攻撃とノルムの上限 (2026-12-08, GPU)。
#   DEFT-FL = GPFL + KD (λ≤0.3) + 向きで選ぶ MK + データ数の重み + 水増し検出 (size_check)。
#   攻撃者 4 人の実データ 10% (--mal_select share --mal_share 0.1)。
#   適応的な攻撃者: 申告で重みを 30/40% に水増し (k 倍) し、更新も k^0.55 倍に拡大して検出をすり抜ける。
#   送る更新: 正直 (拡大のみ) / Label-flip。防御: ノルムの上限 なし / 中央値の 3 倍 / 2 倍。
#   上限のコスト: 水増しなし (申告 0) で上限 2 倍 / 3 倍 (上限なしは ../outputs/phase4_sizecheck)。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase4_adaptive
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --alpha 0.5 --rounds 60 --optimizer adam --lamda 0.001 --mu 0.0 \
    --algo gpfl --kd 1 --kd_lambda_max 0.3 --aggregator multikrum_nw --weighting size --size_check 1 \
    --mal_select share --mal_share 0.1 --out $OUT "$@" > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
{
for s in 42 43 44; do
  for clip in 0 3 2; do
    for rep in 0.4 0.3; do
      for atk in none label_flip; do
        echo "job adapt_rep${rep}_${atk}_clip${clip}_s$s --adaptive 1 --report_share $rep --attack $atk --norm_clip $clip --seed $s"
      done
    done
  done
  for clip in 3 2; do
    for atk in none label_flip; do
      echo "job rep0_${atk}_clip${clip}_s$s --report_share 0 --attack $atk --norm_clip $clip --seed $s"
    done
  done
done
} | xargs -P ${PARALLEL:-4} -I{} bash -c "{}"
touch $OUT/ALL_DONE
