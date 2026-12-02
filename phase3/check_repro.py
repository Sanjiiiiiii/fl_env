"""別の PC で phase3_v4_gpfl の続きを回してよいかの確認。

研究室 PC で完了済みの 1 件 (Adam, FedPer, FedAvg, seed 42) を 5 ラウンドだけ回し直し、
コミット済み CSV の 5 ラウンド目と比べる。差が 1e-4 以下なら、残りだけ回して混ぜてよい。
大きければ、done/ を空にして 24 件すべてを回し直す (PROGRESS.md 参照)。

  cd phase3 && python check_repro.py        (CPU で 30 秒ほど)
"""
import csv
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "../outputs/phase3_v4_gpfl/fedper_fedavg_none_a0.5_m4of20_s42_rand.csv")
KEYS = ["mean_acc", "worst_acc", "min_recall"]


def row5(path):
    for r in csv.DictReader(open(path)):
        if int(r["round"]) == 5:
            return r
    raise SystemExit(f"5 ラウンド目がない: {path}")


with tempfile.TemporaryDirectory() as out:
    cmd = [sys.executable, "-u", "main.py", "--device", "cpu", "--alpha", "0.5", "--attack", "none",
           "--mal_select", "random", "--algo", "fedper", "--aggregator", "fedavg", "--seed", "42",
           "--rounds", "5", "--optimizer", "adam", "--lamda", "0.001", "--mu", "0.0",
           "--out", out]
    # スレッド数が違うと結果が変わる (研究室 PC でも 16 スレッドだと min_recall が 0.05 ずれた)。
    # run_gpfl_v4.sh と同じ 3 に固定する。
    env = dict(os.environ, OMP_NUM_THREADS="3", MKL_NUM_THREADS="3")
    subprocess.run(cmd, cwd=HERE, check=True, stdout=subprocess.DEVNULL, env=env)
    new = row5(os.path.join(out, "fedper_fedavg_none_a0.5_m4of20_s42_rand.csv"))
ref = row5(REF)
diff = max(abs(float(new[k]) - float(ref[k])) for k in KEYS)
for k in KEYS:
    print(f"{k:11s} 研究室PC {float(ref[k]):.6f} / この PC {float(new[k]):.6f}")
print(f"最大差 {diff:.2e} ->", "OK: 残りだけ回して混ぜてよい" if diff <= 1e-4
      else "NG: 24 件すべて回し直す")
