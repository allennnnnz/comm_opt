#!/bin/bash
# Wait until no other compute process is on any GPU (R13: never share), then run the phase-1 unit tests.
cd /home/rogerlee/comm_opt
BUILD=/tmp/commopt-e04-build-20261201
LOG=exp/E04_B_batch_invariant/dev_tests
idle=0
while [ $idle -lt 2 ]; do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then idle=$((idle+1)); else idle=0; fi
  sleep 120
done
export CUDA_DEVICE_MAX_CONNECTIONS=8
for mode in "" "--control"; do
  tag=${mode:-fixed}; tag=${tag#--}
  .venv-vllm/bin/torchrun --nproc-per-node 8 --master-port 29611 exp/E04_B_batch_invariant/test_bitwise.py --build $BUILD $mode \
     > $LOG/test_bitwise_$tag.log 2>&1
  echo "done $tag rc=$?" >> $LOG/status.txt
done
