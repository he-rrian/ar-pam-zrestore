cd /d/tmp/work
for cfg in "20 strat" "50 strat" "100 strat" "200 strat" "50 front"; do
  set -- $cfg
  KMP_DUPLICATE_LIB_OK=TRUE /f/Working/deeplearning/anaconda3/envs/wk/python.exe Z3_smalllabel.py --n $1 --sampling $2 --steps 3000 --tag ${2}${1} > Z3_${2}${1}.log 2>&1
  tail -4 Z3_${2}${1}.log
done
echo ALL_DONE
