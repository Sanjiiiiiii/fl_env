#!/bin/bash
# 攻撃者のデータ比率の掃引 (2026-12-02, GPU)。
#   FedPer, Adam, α=0.5, 20 人中 4 人が攻撃者, 60 ラウンド, seed 42/43/44。
#   攻撃者は --mal_select share で「保有データ比率が目標に最も近い 4 人」を選ぶ (データ分割は seed のまま)。
#   目標 10/20/30/40% × {FedAvg と均等重み FedAvg: なし, Label-flip, ALIE / Local: なし} = 84 件。
#   seed 44 は 4 人で最大 35.5% までしか作れないので、目標 40% は 35.5% になる。
# 比率ごとに評価対象 (正常クライアント) が変わるので、比べるときは同じ比率の「なし」「Local」との差で見る。
# GPU の結果は CPU と混ぜない。止まったら同じコマンドで続きから再開できる。
cd "$(dirname "$0")"
for d in ~/miniconda3 ~/anaconda3; do [ -f $d/etc/profile.d/conda.sh ] && source $d/etc/profile.d/conda.sh && break; done
conda activate fl_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT=../outputs/phase3_share_gpu
mkdir -p $OUT/done $OUT/logs
exec 9>$OUT/.lock; flock -n 9 || { echo "すでに実行中"; exit 1; }
job() {
  name=$1; shift
  [ -f $OUT/done/$name ] && return
  python -u main.py --device cuda --algo fedper --alpha 0.5 --rounds 60 --optimizer adam \
    --mal_select share --out $OUT "$@" \
    > $OUT/logs/$name.txt 2>&1 9>&- && touch $OUT/done/$name
}
export -f job
# fedavg_eq (均等重み, 2026-12-02 追加): 攻撃者の重みを人数比 4/20 = 20% に固定した対照。Local は共通。
for sh in 0.4 0.1 0.3 0.2; do for s in 42 43 44; do
  for agg in fedavg fedavg_eq; do for atk in alie none label_flip; do
    echo "job ${agg}_${atk}_sh${sh}_s$s --aggregator $agg --attack $atk --mal_share $sh --seed $s"
  done; done
  echo "job local_none_sh${sh}_s$s --aggregator local --attack none --mal_share $sh --seed $s"
done; done | xargs -P ${PARALLEL:-4} -I{} bash -c "{}"
touch $OUT/ALL_DONE
