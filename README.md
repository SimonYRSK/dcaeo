# DC-Ocean

深度学习海洋数据压缩与重建项目，使用变分自编码器（VAE）对海洋观测数据进行编码与解码。

## 项目简介

本项目实现了基于 AutoencoderKL 的海洋数据压缩模型，支持：
- 多通道海洋数据（温度、盐度、海流等）的高效压缩
- 分布式训练（DDP/FSDP）
- 混合精度训练（BF16）
- 自定义 Trainer 用于灵活的训练控制

## 环境要求

- Python >= 3.8
- CUDA >= 11.8 (推荐)
- PyTorch >= 2.0.0

## 安装

```bash
# 克隆仓库
git clone <repository_url>
cd DC-Ocean

# 安装依赖
pip install -r requirements.txt
```

## 数据格式

项目使用 Zarr 格式存储海洋数据，数据结构：
- 维度：`(time, channel, lat, lon)`
- 支持的数据：HYCOM、ERA5 等
- 需要配置：`mean.nc`、`std.nc`、`mask.nc` 用于归一化

## 训练

### 单机多卡训练

```bash
bash run_hycom.sh
```

### 自定义训练

```bash
torchrun --nproc_per_node=8 main.py \
    --base configs/hycom.yaml \
    --name /path/to/experiment \
    --seed 23
```

## 配置文件

配置文件位于 `configs/` 目录：
- `hycom.yaml`: HYCOM 数据训练配置
- `autoencoder_kl_32x32x4.yaml`: 标准 VAE 配置
- `strategy/ddp.yaml`: DDP 分布式策略
- `strategy/fsdp.yaml`: FSDP 分布式策略

## 项目结构

```
DC-Ocean/
├── configs/           # 配置文件
├── sgm/              # 核心模块
│   ├── data/         # 数据加载器
│   ├── modules/      # 模型模块
│   └── autoencoder.py
├── main.py           # 训练入口
├── trainer.py        # 自定义 Trainer
└── requirements.txt  # 依赖列表
```

## 关键参数

### 模型参数
- `embed_dim`: 潜在空间维度（默认：4）
- `ch_mult`: 通道倍增因子
- `disc_start_iter`: 判别器启动步数

### 训练参数
- `train_batch_size`: 训练批次大小
- `val_batch_size`: 验证批次大小
- `max_steps`: 最大训练步数
- `val_every_n_steps`: 验证频率

### 分布式参数
- `precision`: 训练精度（bf16/fp32）
- `devices`: GPU 设备列表
- `accumulate_grad_batches`: 梯度累积步数

## 监控

训练日志保存在实验目录：
- TensorBoard: `{logdir}/tensorboard/`
- 训练日志: `{logdir}/train.log`
- 检查点: `{logdir}/checkpoints/`

启动 TensorBoard：
```bash
tensorboard --logdir /path/to/experiment/tensorboard
```

## 注意事项

1. 确保数据路径正确配置在 YAML 文件中
2. BF16 训练需要 Ampere 架构及以上 GPU（如 A100）
3. 分布式训练需要设置正确的 NCCL 环境变量
4. 建议使用 SSD 存储数据以提高 I/O 性能

## 引用

如果使用本项目，请引用相关论文。

## 许可证

[待补充]
