#!/bin/bash

# Debug script with debugpy support
# Only rank 0 will attach debugger, other ranks will wait

NUM_GPUS=1  # Use single GPU for debugging
NUM_NODES=1

# NCCL Configuration (for multi-GPU, but using 1 GPU for debug)
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
unset NCCL_DEBUG_SUBSYS
export TORCH_NCCL_TRACE_BUFFER_SIZE=100000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128
export TORCH_FLOAT32_MATMUL_PRECISION=high

# Debugpy port
export DEBUGPY_PORT=27678

# NOTE: Do NOT set ENABLE_DEBUGPY=1 when using 'python -m debugpy'
# The -m debugpy handles listen() automatically

# Run with debugpy
python -m debugpy --listen 0.0.0.0:${DEBUGPY_PORT} --wait-for-client main_new.py \
    --base configs/hycom_debug.yaml \
    --name /inspire/hdd/project/earthsimulation/public/huangqiusheng/exps/vae/hycom_debug \
    --seed 23

echo "Debugpy attached on port ${DEBUGPY_PORT}"
echo "Connect your debugger to 0.0.0.0:${DEBUGPY_PORT}"
