"""Simplified main.py without PyTorch Lightning."""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from sgm.util import instantiate_from_config
from trainer import Trainer

# Debugpy support for distributed training
# Only attach debugger to rank 0 process
if os.environ.get('ENABLE_DEBUGPY', '0') == '1':
    import debugpy
    # Get rank from environment variables
    rank = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', 0)))
    if rank == 0:
        debugpy_port = int(os.environ.get('DEBUGPY_PORT', 27678))
        print(f"[Rank {rank}] Starting debugpy on port {debugpy_port}...")
        debugpy.listen(('0.0.0.0', debugpy_port))
        print(f"[Rank {rank}] Waiting for debugger to attach...")
        debugpy.wait_for_client()
        print(f"[Rank {rank}] Debugger attached!")
    else:
        print(f"[Rank {rank}] Skipping debugpy (only rank 0 uses debugger)")


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-n", "--name",
        type=str,
        default="/inspire/hdd/project/earthsimulation/public/huangqiusheng/exps/vae/",
        help="experiment name/directory",
    )
    parser.add_argument(
        "-r", "--resume",
        type=str,
        default="",
        help="resume from checkpoint",
    )
    parser.add_argument(
        "-b", "--base",
        nargs="*",
        metavar="base_config.yaml",
        help="paths to base configs",
        default=list(),
    )
    parser.add_argument(
        "-s", "--seed",
        type=int,
        default=23,
        help="random seed",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="scale base learning rate by ngpu * batch_size * accumulate_grad_batches",
    )
    return parser


def setup_distributed():
    """Setup distributed training."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        print("Not using distributed mode")
        return False
    
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    
    print(f"Distributed training: rank={rank}/{world_size}, local_rank={local_rank}")
    return True


def main():
    # Parse arguments
    parser = get_parser()
    opt = parser.parse_args()
    
    # Setup distributed
    is_distributed = setup_distributed()
    rank = dist.get_rank() if is_distributed else 0
    is_master = (rank == 0)
    
    # Set random seed
    torch.manual_seed(opt.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(opt.seed)
    
    # Load config
    configs = [OmegaConf.load(cfg) for cfg in opt.base]
    config = OmegaConf.merge(*configs)
    
    # Setup log directory
    logdir = Path(opt.name)
    if is_master:
        logdir.mkdir(parents=True, exist_ok=True)
        print(f"Logdir: {logdir}")
    
    # Setup checkpoint resume path
    ckpt_resume_path = None
    if opt.resume:
        if os.path.isdir(opt.resume):
            # Find latest checkpoint in directory
            ckpt_dir = Path(opt.resume) / "checkpoints"
            if ckpt_dir.exists():
                ckpts = list(ckpt_dir.glob("*.pt"))
                if ckpts:
                    ckpt_resume_path = str(sorted(ckpts)[-1])
        else:
            ckpt_resume_path = opt.resume
        
        if ckpt_resume_path and is_master:
            print(f"Resuming from checkpoint: {ckpt_resume_path}")
    
    # Instantiate model
    if is_master:
        print("Instantiating model...")
    model = instantiate_from_config(config.model)
    
    # Instantiate data
    if is_master:
        print("Instantiating data...")
    data = instantiate_from_config(config.data)
    data.prepare_data()
    
    # Get dataloaders
    train_dataloader = data.train_dataloader()
    val_dataloader = data.val_dataloader()
    
    if is_master:
        print(f"Train batches: {len(train_dataloader)}")
        print(f"Val batches: {len(val_dataloader)}")
    
    # Configure learning rate scaling
    # Support both old (batch_size) and new (train_batch_size) API
    if "train_batch_size" in config.data.params:
        bs = config.data.params.train_batch_size
    elif "batch_size" in config.data.params:
        bs = config.data.params.batch_size
    else:
        raise ValueError("Must specify either 'batch_size' or 'train_batch_size' in config.data.params")
    
    base_lr = config.model.base_learning_rate
    
    # Get number of GPUs
    trainer_config = config.get("lightning", {}).get("trainer", {})
    devices = trainer_config.get("devices", 1)
    if isinstance(devices, int):
        ngpu = devices
    elif isinstance(devices, str):
        ngpu = len(devices.strip(",").split(","))
    elif isinstance(devices, (list, tuple)):
        ngpu = len(devices)
    else:
        ngpu = 1
    
    accumulate_grad_batches = trainer_config.get("accumulate_grad_batches", 1)
    
    if opt.scale_lr:
        scaled_lr = accumulate_grad_batches * ngpu * bs * base_lr
        config.model.base_learning_rate = scaled_lr
        if is_master:
            print(f"Scaled learning rate: {scaled_lr:.2e} = {accumulate_grad_batches} (accum) * {ngpu} (gpus) * {bs} (bs) * {base_lr:.2e} (base_lr)")
    else:
        if is_master:
            print(f"Using base learning rate: {base_lr:.2e}")
    
    # Create trainer
    if is_master:
        print("Creating trainer...")
    trainer = Trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        logdir=str(logdir),
        ckpt_path=ckpt_resume_path,
    )
    
    # Train
    if is_master:
        print("Starting training...")
    try:
        trainer.fit()
    except KeyboardInterrupt:
        if is_master:
            print("Training interrupted by user")
            trainer.save_checkpoint("interrupted.pt")
    except Exception as e:
        if is_master:
            print(f"Training failed with error: {e}")
            trainer.save_checkpoint("error.pt")
        raise
    finally:
        trainer.cleanup()
    
    if is_master:
        print("Training completed!")


if __name__ == "__main__":
    main()
