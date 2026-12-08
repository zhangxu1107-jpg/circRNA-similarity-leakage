#!/bin/bash
# Run from GraphCDA-main/code.  Needs ../otherdatasets (GraphCDA's raw Excel files).
#   bash run_other.sh build            # make the five datasets' matrices (seconds)
#   bash run_other.sh test             # 5-epoch check, seed 1, all five datasets, one after another
#   bash run_other.sh run 1            # real run (400 epochs), seed 1, five datasets in parallel
set -e
DATASETS="circRNA-disease circ2Disease circAtlas circFunBase circR2Disease2.0"
case "$1" in
  build)
    python build_other_datasets.py ../otherdatasets ../otherdatasets_built ;;
  test)
    for d in $DATASETS; do
      python graphcda_ladder.py --data "../otherdatasets_built/$d" --name "$d" \
        --out ../audit_test --protocols leaky,clean --seeds 1 --epochs 5
    done ;;
  run)
    for d in $DATASETS; do
      OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nohup python graphcda_ladder.py \
        --data "../otherdatasets_built/$d" --name "$d" --out ../audit_other \
        --protocols leaky,clean --seeds "$2" > "log_other_${d}_seed$2.txt" 2>&1 &
    done
    sleep 2; ps aux | grep graphcda_ladder | grep -v grep | wc -l ;;
  *) echo "usage: bash run_other.sh build|test|run <seeds>" ;;
esac
