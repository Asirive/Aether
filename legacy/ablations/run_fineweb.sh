#!/bin/bash
# FineWeb-Edu component study. Resumable: rerun the same command and finished arms are skipped,
# an interrupted arm resumes from its checkpoint (ablations/results/23_fineweb/ckpt/, not committed).
# Usage: ablations/run_fineweb.sh <A|B> [seeds]
cd "$(dirname "$0")/.."
Q=$1; SEEDS=${2:-0}
V2="conv-pm2-conv-attn-conv-pm2-conv-attn"
case $Q in
A) SPECS="attn/attn/none,P:$V2/none,fsa/pm/mod,fsa/attn/none,P:pm2-pm2-pm2-attn-pm2-pm2-pm2-attn/none,P:$V2/mod2" ;;
B) SPECS="attn/pm/none,attn/attn/mod,P:conv-conv-conv-attn-conv-conv-conv-attn/none,P:conv-pm2-conv-pm2-conv-pm2-conv-pm2/none,P:conv-pm2-conv-fsa2-conv-pm2-conv-fsa2/none" ;;
esac
exec python3 ablations/lab.py --specs "$SPECS" --seeds "$SEEDS" --steps 1000 --data fineweb --threads 2 \
  --out ablations/results/23_fineweb/fw_$Q.json
