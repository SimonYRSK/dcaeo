#!/bin/bash

NUM_GPUS=8
NUM_NODES=1

# NCCL Configuration
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
unset NCCL_DEBUG_SUBSYS
export TORCH_NCCL_TRACE_BUFFER_SIZE=100000
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128
export TORCH_FLOAT32_MATMUL_PRECISION=high

torchrun --nproc_per_node=${NUM_GPUS} --nnodes=${NUM_NODES} main.py \
    --base configs/hycom_dc.yaml \
    --name /inspire/hdd/project/earthsimulation/public/huangqiusheng/exps/vae/hycom_dc \
    --seed 23
