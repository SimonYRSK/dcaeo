#!/usr/bin/env bash

# 获取第一个参数作为脚本路径，如果没有参数则使用默认路径
SCRIPT_PATH=${1:-"run.sh"}

source ~/.bashrc
conda init
source activate /inspire/hdd/global_user/huangqiusheng-240108540146/envs/vae
unset NCCL_SOCKET_IFNAME
unset GLOO_SOCKET_IFNAME
bash "$SCRIPT_PATH"
