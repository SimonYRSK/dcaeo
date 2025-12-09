"""Custom Trainer for Autoencoder training with DDP support and TensorBoard logging."""

import os
import sys
import time
import json
import shutil
from typing import Any, Optional, Dict
from pathlib import Path

import xarray as xr
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from omegaconf import OmegaConf

from sgm.util import instantiate_from_config


class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class Trainer:
    """Custom trainer for AutoencoderKL with DDP support."""
    
    def __init__(
        self,
        model: nn.Module,
        train_dataloader,
        val_dataloader,
        config: Dict,
        logdir: str,
        ckpt_path: Optional[str] = None,
    ):
        self.config = config
        self.logdir = Path(logdir)
        self.logdir.mkdir(parents=True, exist_ok=True)
        
        # lat weight
        self.weight_lat = torch.from_numpy(xr.open_dataarray(config.model.params.lossconfig.params.latitude_weight_path).values).float().reshape(1, 1, -1, 1)
        
        # Distributed training setup
        self.is_distributed = dist.is_initialized()
        if self.is_distributed:
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        else:
            self.rank = 0
            self.world_size = 1
            self.local_rank = 0
        
        self.is_master = (self.rank == 0)
        
        # Model setup
        self.device = torch.device(f"cuda:{self.local_rank}")
        self.model = model.to(self.device)
        
        # Store use_bf16 flag (will convert model later after log_file is initialized)
        self.use_bf16 = config.get("model", {}).get("params", {}).get("use_bf16", False)
        
        # Wrap model with DDP
        if self.is_distributed:
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=config.get("lightning", {}).get("strategy", {}).get("params", {}).get("find_unused_parameters", True)
            )
        
        # Data loaders
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        
        # TensorBoard logger and log file (initialize early for setup_optimizers)
        if self.is_master:
            self.writer = SummaryWriter(log_dir=str(self.logdir / "tensorboard"))
            self.log_file = open(self.logdir / "train.log", "a")
        else:
            self.writer = None
            self.log_file = None
        
        # Convert model parameters to BF16 if enabled (after log_file is initialized)
        if self.use_bf16:
            unwrapped_model = self.model.module if self.is_distributed else self.model
            unwrapped_model = unwrapped_model.to(dtype=torch.bfloat16)
            if self.is_distributed:
                self.model.module = unwrapped_model
            else:
                self.model = unwrapped_model
            self.log("Model parameters converted to BF16")
        
        # Training config (step-based, not epoch-based)
        trainer_config = config.get("lightning", {}).get("trainer", {})
        self.max_steps = trainer_config.get("max_steps", 100000)
        self.val_every_n_steps = trainer_config.get("val_every_n_steps", 5000)
        self.precision = trainer_config.get("precision", "bf16")
        self.accumulate_grad_batches = trainer_config.get("accumulate_grad_batches", 1)
        self.gradient_clip_val = trainer_config.get("gradient_clip_val", None)
        self.limit_val_batches = trainer_config.get("limit_val_batches", None)
        
        # Setup optimizers (requires log_file to be initialized)
        self.setup_optimizers()
        
        # Mixed precision training
        self.use_amp = self.precision in ["bf16", "16"]
        self.amp_dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        self.scaler = torch.cuda.amp.GradScaler() if self.precision == "16" else None
        
        # Checkpoint config (step-based only)
        checkpoint_config = config.get("lightning", {}).get("callbacks", {})
        self.save_checkpoint_every_n_steps = checkpoint_config.get("metrics_over_trainsteps_checkpoint", {}).get("params", {}).get("every_n_train_steps", 10000)
        
        # Image logger config
        image_logger_config = checkpoint_config.get("image_logger", {}).get("params", {})
        self.log_images_every_n_steps = image_logger_config.get("batch_frequency", 1000)
        self.max_log_images = image_logger_config.get("max_images", 8)
        
        # Logging config
        self.log_every_n_steps = config.get("lightning", {}).get("trainer", {}).get("log_every_n_steps", 10)
        
        # Training state (step-based only, no epoch tracking)
        self.global_step = 0
        
        # Load mean, std, and mask (multi-channel)
        self.load_normalization_and_mask()
        
        # Resume from checkpoint
        if ckpt_path:
            self.load_checkpoint(ckpt_path)
        
        # Save config
        if self.is_master:
            OmegaConf.save(config, self.logdir / "config.yaml")
            self.log(f"Trainer initialized. Logdir: {self.logdir}")
            self.log(f"DDP: rank={self.rank}/{self.world_size}, device={self.device}")
    
    def load_normalization_and_mask(self):
        """Load multi-channel mean, std, and mask."""
        data_params = self.config.get("data", {}).get("params", {})
        mean_path = data_params.get("mean_path", None)
        mean_data = xr.open_dataarray(mean_path).values  # [C, H, W]
        self.mean = torch.from_numpy(mean_data).float().to(self.device)
        std_path = data_params.get("std_path", None)
        std_data = xr.open_dataarray(std_path).values  # [C, H, W]
        self.std = torch.from_numpy(std_data).float().to(self.device)
        
        # Load global mask (multi-channel: [C, H, W])
        mask_path = data_params.get("mask_path", None)
        mask_data = xr.open_dataarray(mask_path).values  # [C, H, W]
        assert mask_data.ndim == 3
        mask_data = np.concatenate([mask_data, mask_data, mask_data, mask_data, mask_data[:1]], axis=0)
        self.global_mask = torch.from_numpy(mask_data).float().to(self.device)
    
    def get_batch_mask_mean_std(self, batch):
        """Get mask, mean, std for current batch based on channel indices.
        
        Args:
            batch: Batch dict containing 'channel' [B] and optionally 'position' [B, 4]
        
        Returns:
            tuple: (mask, mean, std) each of shape [B, 1, H, W] or None
        """
        if 'channel' not in batch:
            return None, None, None
        
        channel_indices = batch['channel']  # [B]
        B = len(channel_indices)
        
        # Get image shape from batch
        images = batch.get('image', None)
        if images is None:
            return None, None, None
        _, _, H, W = images.shape
        
        # Initialize outputs
        batch_mask = None
        batch_mean = None
        batch_std = None
        
        # Process mask
        if self.global_mask is not None:
            masks = []
            for i in range(B):
                c_idx = channel_indices[i].item()
                # Select channel: [C, H, W] -> [H, W]
                mask_c = self.global_mask[c_idx]  # [H, W]
                
                # Crop if position is available
                if 'position' in batch:
                    pos = batch['position'][i]  # [4]: [h_start, h_end, w_start, w_end]
                    h_start, h_end, w_start, w_end = pos[0].item(), pos[1].item(), pos[2].item(), pos[3].item()
                    mask_c = mask_c[h_start:h_end, w_start:w_end]
                
                # Reshape to [1, 1, H, W]
                masks.append(mask_c.unsqueeze(0).unsqueeze(0))
            batch_mask = torch.cat(masks, dim=0)  # [B, 1, H, W]
        
        # Process mean
        if self.mean is not None:
            means = []
            for i in range(B):
                c_idx = channel_indices[i].item()
                mean_c = self.mean[c_idx]  # [H, W]
                
                # Crop if position is available
                if 'position' in batch:
                    pos = batch['position'][i]
                    h_start, h_end, w_start, w_end = pos[0].item(), pos[1].item(), pos[2].item(), pos[3].item()
                    mean_c = mean_c[h_start:h_end, w_start:w_end]
                
                means.append(mean_c.unsqueeze(0).unsqueeze(0))
            batch_mean = torch.cat(means, dim=0)  # [B, 1, H, W]
        
        # Process std
        if self.std is not None:
            stds = []
            for i in range(B):
                c_idx = channel_indices[i].item()
                std_c = self.std[c_idx]  # [H, W]
                
                # Crop if position is available
                if 'position' in batch:
                    pos = batch['position'][i]
                    h_start, h_end, w_start, w_end = pos[0].item(), pos[1].item(), pos[2].item(), pos[3].item()
                    std_c = std_c[h_start:h_end, w_start:w_end]
                
                stds.append(std_c.unsqueeze(0).unsqueeze(0))
            batch_std = torch.cat(stds, dim=0)  # [B, 1, H, W]
        
        return batch_mask, batch_mean, batch_std
    
    def compute_rmse(self, x, xrec, mask=None, mean=None, std=None, channel_indices=None, per_channel=False):
        """
        Compute RMSE between target and reconstruction with optional mask.
        
        Args:
            x: Target tensor (normalized) [B, 1, H, W]
            xrec: Reconstruction tensor (normalized) [B, 1, H, W]
            mask: Optional mask tensor [B, 1, H, W]
            mean: Optional mean tensor [B, 1, H, W] for denormalization
            std: Optional std tensor [B, 1, H, W] for denormalization
            channel_indices: Channel indices for each sample [B]
            per_channel: If True, compute RMSE per channel separately
        
        Returns:
            If per_channel=False: scalar RMSE averaged over all samples
            If per_channel=True: dict {channel_idx: rmse_value}
        """
        if x.dtype != torch.float32:
            x = x.float()
        if xrec.dtype != torch.float32:
            xrec = xrec.float()
        
        # 反归一化
        if mean is not None and std is not None:
            mean = mean.to(x.device)
            std = std.to(x.device)
            x_denorm = x * std + mean
            xrec_denorm = xrec * std + mean
        else:
            # 如果没有提供 mean/std，直接使用归一化后的值
            x_denorm = x
            xrec_denorm = xrec
        
        # 计算差异
        diff = x_denorm - xrec_denorm
        squared_diff = diff ** 2
        
        # Per-channel RMSE
        if per_channel and channel_indices is not None:
            channel_rmse = {}
            for i in range(x.shape[0]):
                c_idx = channel_indices[i].item()
                
                # Get data for this sample
                sq_diff_i = squared_diff[i:i+1]  # [1, 1, H, W]
                
                # Apply mask if available
                if mask is not None:
                    mask_i = mask[i:i+1].to(sq_diff_i.device)
                    sq_diff_i = sq_diff_i * mask_i * self.weight_lat.to(sq_diff_i.device)
                    mse_i = sq_diff_i.sum() / (mask_i.sum() + 1e-12)
                else:
                    mse_i = sq_diff_i.mean()
                
                rmse_i = torch.sqrt(mse_i).item()
                
                # Accumulate per channel
                if c_idx not in channel_rmse:
                    channel_rmse[c_idx] = []
                channel_rmse[c_idx].append(rmse_i)
            
            # Average RMSE for each channel
            channel_rmse_avg = {c: np.mean(values) for c, values in channel_rmse.items()}
            return channel_rmse_avg
        
        # Overall RMSE
        else:
            # 应用 mask
            if mask is not None:
                mask = mask.to(squared_diff.device)
                squared_diff = squared_diff * mask * self.weight_lat.to(squared_diff.device)
                # 计算有效点的平均值
                mse = squared_diff.sum() / (mask.sum() + 1e-12)
            else:
                mse = torch.mean(squared_diff)
            
            rmse = torch.sqrt(mse)
            return rmse
    
    def setup_optimizers(self):
        """Setup optimizers for generator and discriminator."""
        model = self.model.module if self.is_distributed else self.model
        
        # Handle frozen parameters (optional)
        frozen_modules = self.config.get("model", {}).get("params", {}).get("frozen_modules", [])
        if frozen_modules:
            self.log(f"Freezing modules: {frozen_modules}")
            for module_name in frozen_modules:
                if hasattr(model, module_name):
                    module = getattr(model, module_name)
                    for param in module.parameters():
                        param.requires_grad = False
                    self.log(f"  - Frozen: {module_name}")
        
        # Get trainable parameters from model
        params_g = model.get_autoencoder_params()
        params_d = list(model.loss.get_trainable_parameters())
        
        # Check if discriminator is used
        self.use_discriminator = hasattr(model.loss, 'use_discriminator') and model.loss.use_discriminator
        
        if self.use_discriminator and params_d:
            # Verify parameter independence
            params_g_ids = {id(p) for p in params_g}
            params_d_ids = {id(p) for p in params_d}
            overlap = params_g_ids & params_d_ids
            
            if overlap:
                self.log(f"WARNING: {len(overlap)} parameters shared between generator and discriminator!")
            else:
                self.log(f"✓ Generator and Discriminator parameters are independent")
            
            self.log(f"Generator parameters: {sum(p.numel() for p in params_g if p.requires_grad):,}")
            self.log(f"Discriminator parameters: {sum(p.numel() for p in params_d if p.requires_grad):,}")
        else:
            self.log(f"Discriminator is disabled")
            self.log(f"Generator parameters: {sum(p.numel() for p in params_g if p.requires_grad):,}")
            params_d = []  # Empty list
        
        # Learning rates
        lr_g = self.config["model"].get("base_learning_rate", 4.5e-6)
        lr_d = lr_g * self.config["model"].get("params", {}).get("lr_g_factor", 1.0)
        
        # Optimizer config - default to AdamW
        opt_config = self.config["model"].get("params", {}).get("optimizer_config", None)
        if opt_config:
            opt_type = opt_config.get("target", "torch.optim.AdamW")
            if "Adam" in opt_type and "AdamW" not in opt_type:
                self.log(f"Warning: Using {opt_type}. Consider using AdamW for better weight decay.")
            opt_config_obj = instantiate_from_config(opt_config)
            opt_g = opt_config_obj(params_g, lr=lr_g)
            if self.use_discriminator and params_d:
                opt_d = opt_config_obj(params_d, lr=lr_d)
            else:
                opt_d = None
        else:
            # Default: AdamW with weight decay
            opt_g = torch.optim.AdamW(params_g, lr=lr_g, betas=(0.5, 0.9), weight_decay=0.01)
            if self.use_discriminator and params_d:
                opt_d = torch.optim.AdamW(params_d, lr=lr_d, betas=(0.5, 0.9), weight_decay=0.01)
            else:
                opt_d = None
            self.log("Using default AdamW optimizer with weight_decay=0.01")
        
        self.optimizers = [opt_g, opt_d] if opt_d is not None else [opt_g]
        
        # Learning rate schedulers
        self.schedulers = []
        scheduler_config = self.config.get("scheduler", None)
        
        if scheduler_config:
            scheduler_type = scheduler_config.get("type", "cosine")
            warmup_steps = scheduler_config.get("warmup_steps", 1000)
            warmup_lr = scheduler_config.get("warmup_lr", 1e-6)
            max_steps = scheduler_config.get("max_steps", 100000)
            
            if scheduler_type == "cosine":
                from sgm.modules.efficientvit.apps.utils.lr import CosineLRwithWarmup
                scheduler_g = CosineLRwithWarmup(
                    opt_g,
                    warmup_steps=warmup_steps,
                    warmup_lr=warmup_lr,
                    decay_steps=[max_steps],
                )
                self.schedulers.append(scheduler_g)
                
                if opt_d is not None:
                    scheduler_d = CosineLRwithWarmup(
                        opt_d,
                        warmup_steps=warmup_steps,
                        warmup_lr=warmup_lr,
                        decay_steps=[max_steps],
                    )
                    self.schedulers.append(scheduler_d)
                
                self.log(f"Using CosineLRwithWarmup: warmup_steps={warmup_steps}, max_steps={max_steps}")
            elif scheduler_type == "constant":
                from sgm.modules.efficientvit.apps.utils.lr import ConstantLRwithWarmup
                scheduler_g = ConstantLRwithWarmup(
                    opt_g,
                    warmup_steps=warmup_steps,
                    warmup_lr=warmup_lr,
                )
                self.schedulers.append(scheduler_g)
                
                if opt_d is not None:
                    scheduler_d = ConstantLRwithWarmup(
                        opt_d,
                        warmup_steps=warmup_steps,
                        warmup_lr=warmup_lr,
                    )
                    self.schedulers.append(scheduler_d)
                
                self.log(f"Using ConstantLRwithWarmup: warmup_steps={warmup_steps}")
            else:
                self.log(f"Unknown scheduler type: {scheduler_type}, using no scheduler")
        else:
            self.log("No LR scheduler configured")
    
    def log(self, message: str, to_file: bool = True):
        """Print and log message."""
        if not self.is_master:
            return
        print(message, flush=True)
        if to_file and self.log_file:
            self.log_file.write(message + "\n")
            self.log_file.flush()
    
    def save_checkpoint(self, filename: str = "checkpoint.pt"):
        """Save checkpoint."""
        if not self.is_master:
            return
        
        model = self.model.module if self.is_distributed else self.model
        
        checkpoint = {
            "global_step": self.global_step,
            "state_dict": model.state_dict(),
            "optimizer_g": self.optimizers[0].state_dict(),
            "optimizer_d": self.optimizers[1].state_dict(),
        }
        
        if self.scaler:
            checkpoint["scaler"] = self.scaler.state_dict()
        
        for i, scheduler in enumerate(self.schedulers):
            checkpoint[f"scheduler_{i}"] = scheduler.state_dict()
        
        filepath = self.logdir / "checkpoints" / filename
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save to temp file first to avoid corruption
        temp_path = filepath.with_suffix(".tmp")
        torch.save(checkpoint, temp_path)
        shutil.move(str(temp_path), str(filepath))
        
        self.log(f"Checkpoint saved: {filepath}")
    
    def load_checkpoint(self, ckpt_path: str):
        """Load checkpoint."""
        self.log(f"Loading checkpoint from {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        
        model = self.model.module if self.is_distributed else self.model
        model.load_state_dict(checkpoint["state_dict"], strict=False)
        
        if "optimizer_g" in checkpoint:
            self.optimizers[0].load_state_dict(checkpoint["optimizer_g"])
        if "optimizer_d" in checkpoint:
            self.optimizers[1].load_state_dict(checkpoint["optimizer_d"])
        
        if self.scaler and "scaler" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler"])
        
        self.global_step = checkpoint.get("global_step", 0)
        
        self.log(f"Resumed from step {self.global_step}")
    
    def train_step(self, batch, batch_idx):
        """Single training step."""
        model = self.model.module if self.is_distributed else self.model
        
        # Move entire batch to device and convert to bf16 if needed
        if isinstance(batch, dict):
            if self.use_bf16:
                batch = {k: v.to(self.device, dtype=torch.bfloat16) if isinstance(v, torch.Tensor) and v.dtype == torch.float32 else v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            else:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        else:
            if self.use_bf16:
                batch = batch.to(self.device, dtype=torch.bfloat16) if batch.dtype == torch.float32 else batch.to(self.device)
            else:
                batch = batch.to(self.device)
        
        # Get mask, mean, std for current batch based on channel indices
        batch_mask, batch_mean, batch_std = self.get_batch_mask_mean_std(batch)
        if batch_mask is not None:
            batch['mask'] = batch_mask
        if batch_mean is not None:
            batch['mean'] = batch_mean
        if batch_std is not None:
            batch['std'] = batch_std
        
        # Get input
        x = model.get_input(batch)
        additional_decode_kwargs = {
            key: batch[key] for key in model.additional_decode_keys.intersection(batch)
        }
        
        # Generator step
        self.optimizers[0].zero_grad()
        
        # Forward pass
        if self.use_bf16:
            z, xrec, regularization_log = model(x, **additional_decode_kwargs)
        else:
            with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                z, xrec, regularization_log = model(x, **additional_decode_kwargs)
        
        # Prepare extra_info for loss
        if hasattr(model.loss, "forward_keys"):
            extra_info = {
                "z": z,
                "optimizer_idx": 0,
                "global_step": self.global_step,
                "last_layer": model.get_last_layer(),
                "split": "train",
                "regularization_log": regularization_log,
                "autoencoder": model,
                "batch": batch,
            }
            extra_info = {k: extra_info[k] for k in model.loss.forward_keys}
        else:
            extra_info = dict()
        
        # Compute generator loss
        if self.use_bf16:
            out_loss = model.loss(x, xrec, **extra_info)
        else:
            with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                out_loss = model.loss(x, xrec, **extra_info)
        
        if isinstance(out_loss, tuple):
            loss_g, log_dict_g = out_loss
        else:
            loss_g = out_loss
            log_dict_g = {"train/loss/rec": loss_g.detach()}
        
        log_dict_g["train/loss/total"] = loss_g.mean().detach()
        
        # Backward and optimize
        if self.scaler:
            self.scaler.scale(loss_g).backward()
            if self.gradient_clip_val:
                self.scaler.unscale_(self.optimizers[0])
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip_val)
            self.scaler.step(self.optimizers[0])
            self.scaler.update()
        else:
            loss_g.backward()
            if self.gradient_clip_val:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip_val)
            self.optimizers[0].step()
        
        # Release loss tensor immediately
        del loss_g
        
        # Discriminator step (only if discriminator is used)
        if self.use_discriminator and len(self.optimizers) > 1:
            self.optimizers[1].zero_grad()
            
            # Update extra_info for discriminator
            if hasattr(model.loss, "forward_keys"):
                extra_info["optimizer_idx"] = 1
            
            # Compute discriminator loss
            if self.use_bf16:
                discloss, log_dict_d = model.loss(x, xrec.detach(), **extra_info)
            else:
                with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                    discloss, log_dict_d = model.loss(x, xrec.detach(), **extra_info)
            
            # Backward and optimize
            if self.scaler:
                self.scaler.scale(discloss).backward()
                if self.gradient_clip_val:
                    self.scaler.unscale_(self.optimizers[1])
                    torch.nn.utils.clip_grad_norm_(model.loss.discriminator.parameters(), self.gradient_clip_val)
                self.scaler.step(self.optimizers[1])
                self.scaler.update()
            else:
                discloss.backward()
                if self.gradient_clip_val:
                    torch.nn.utils.clip_grad_norm_(model.loss.discriminator.parameters(), self.gradient_clip_val)
                self.optimizers[1].step()
            
            # Release loss tensor immediately
            del discloss
        else:
            # No discriminator: use empty log_dict_d
            log_dict_d = {}
        
        # Update EMA after both optimizers
        model = self.model.module if self.is_distributed else self.model
        if hasattr(model, 'use_ema') and model.use_ema:
            model.model_ema(model)
        
        # Merge log dicts and convert all tensors to Python scalars to prevent memory leak
        log_dict = {}
        for key, value in {**log_dict_g, **log_dict_d}.items():
            if isinstance(value, torch.Tensor):
                # Convert to Python scalar immediately to release GPU memory
                log_dict[key] = value.detach().item() if value.numel() == 1 else value.detach().cpu().numpy()
            else:
                log_dict[key] = value
        
        # Clean up intermediate variables
        del log_dict_g, log_dict_d
        
        return log_dict
    
    def validation_step(self, batch, batch_idx):
        """Single validation step."""
        model = self.model.module if self.is_distributed else self.model
        
        # Move batch to device and convert to bf16 if needed
        if isinstance(batch, dict):
            if self.use_bf16:
                batch = {k: v.to(self.device, dtype=torch.bfloat16) if isinstance(v, torch.Tensor) and v.dtype == torch.float32 else v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            else:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        elif isinstance(batch, torch.Tensor):
            if self.use_bf16 and batch.dtype == torch.float32:
                batch = batch.to(self.device, dtype=torch.bfloat16)
            else:
                batch = batch.to(self.device)
        
        # Get mask, mean, std for current batch based on channel indices
        batch_mask, batch_mean, batch_std = self.get_batch_mask_mean_std(batch)
        if batch_mask is not None:
            batch['mask'] = batch_mask
        if batch_mean is not None:
            batch['mean'] = batch_mean
        if batch_std is not None:
            batch['std'] = batch_std
        
        with torch.no_grad():
            # Run validation step (normal + EMA if available)
            log_dict = self._run_validation_step(model, batch, batch_idx, postfix="")
            
            if hasattr(model, 'use_ema') and model.use_ema:
                with model.ema_scope():
                    log_dict_ema = self._run_validation_step(model, batch, batch_idx, postfix="_ema")
                    log_dict.update(log_dict_ema)
        
        return log_dict
    
    def _run_validation_step(self, model, batch, batch_idx, postfix=""):
        """Run a single validation step."""
        # Get input
        x = model.get_input(batch)
        
        # Forward pass
        if self.use_bf16:
            z, xrec, regularization_log = model(x)
        else:
            with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                z, xrec, regularization_log = model(x)
        
        # Prepare extra_info for loss
        if hasattr(model.loss, "forward_keys"):
            extra_info = {
                "z": z,
                "optimizer_idx": 0,
                "global_step": self.global_step,
                "last_layer": model.get_last_layer(),
                "split": "val" + postfix,
                "regularization_log": regularization_log,
                "autoencoder": model,
                "batch": batch,
            }
            extra_info = {k: extra_info[k] for k in model.loss.forward_keys}
        else:
            extra_info = dict()
        
        # Compute loss
        if self.use_bf16:
            out_loss = model.loss(x, xrec, **extra_info)
        else:
            with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                out_loss = model.loss(x, xrec, **extra_info)
        
        if isinstance(out_loss, tuple):
            aeloss, log_dict_ae = out_loss
        else:
            aeloss = out_loss
            log_dict_ae = {f"val{postfix}/loss/rec": aeloss.detach()}
        
        # Compute RMSE with mask, mean, std
        mask = batch.get('mask', None)
        mean = batch.get('mean', None)
        std = batch.get('std', None)
        channel_indices = batch.get('channel', None)
        
        # Compute per-channel RMSE for validation
        if channel_indices is not None and not model.training:
            rmse_per_channel = self.compute_rmse(
                x, xrec, mask=mask, mean=mean, std=std, 
                channel_indices=channel_indices, per_channel=True
            )
            # Log per-channel RMSE
            for c_idx, rmse_val in rmse_per_channel.items():
                log_dict_ae[f"val{postfix}/metrics/rmse_ch{c_idx}"] = rmse_val
            # Also compute overall average RMSE
            rmse_avg = np.mean(list(rmse_per_channel.values()))
            log_dict_ae[f"val{postfix}/metrics/rmse"] = rmse_avg
        else:
            # Overall RMSE for training or when channel info not available
            rmse_val = self.compute_rmse(x, xrec, mask=mask, mean=mean, std=std)
            log_dict_ae[f"val{postfix}/metrics/rmse"] = rmse_val.detach()
        
        full_log_dict = log_dict_ae
        
        # Discriminator loss (optional)
        if "optimizer_idx" in extra_info and self.use_discriminator:
            extra_info["optimizer_idx"] = 1
            if self.use_bf16:
                discloss, log_dict_disc = model.loss(x, xrec, **extra_info)
            else:
                with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                    discloss, log_dict_disc = model.loss(x, xrec, **extra_info)
            full_log_dict.update(log_dict_disc)
        
        return full_log_dict
    
    def _infinite_dataloader(self, dataloader):
        """Create an infinite iterator from dataloader."""
        epoch = 0
        while True:
            # Set epoch for DistributedSampler if needed
            if self.is_distributed and hasattr(dataloader.sampler, 'set_epoch'):
                dataloader.sampler.set_epoch(epoch)
            for batch in dataloader:
                yield batch
            epoch += 1
    
    def train_loop(self):
        """Train loop based on steps (not epochs)."""
        model = self.model.module if self.is_distributed else self.model
        model.train()
        
        loss_meter = AverageMeter()
        
        # Create infinite iterator
        train_iter = self._infinite_dataloader(self.train_dataloader)
        
        # Progress bar for total steps
        pbar = tqdm(
            total=self.max_steps,
            initial=self.global_step,
            desc="Training",
            disable=not self.is_master,
        )
        
        while self.global_step < self.max_steps:
            batch = next(train_iter)
            
            log_dict = self.train_step(batch, self.global_step)
            
            self.global_step += 1
            pbar.update(1)
            
            # Update learning rate schedulers (per step)
            for scheduler in self.schedulers:
                scheduler.step()
            
            # Update metrics
            if "train/loss/total" in log_dict:
                loss_value = log_dict["train/loss/total"]
                if isinstance(loss_value, torch.Tensor):
                    loss_value = loss_value.item()
                loss_meter.update(loss_value)
            
            # Log to tensorboard
            if self.is_master and self.global_step % self.log_every_n_steps == 0:
                # Log losses and metrics (already converted to scalars in train_step)
                for key, value in log_dict.items():
                    # value should already be a scalar, but check for safety
                    if isinstance(value, torch.Tensor):
                        value = value.item()
                    elif hasattr(value, '__len__') and not isinstance(value, str):
                        continue  # Skip arrays
                    self.writer.add_scalar(key, value, self.global_step)
                
                # Log learning rates
                self.writer.add_scalar("lr/generator", self.optimizers[0].param_groups[0]['lr'], self.global_step)
                if self.use_discriminator and len(self.optimizers) > 1:
                    self.writer.add_scalar("lr/discriminator", self.optimizers[1].param_groups[0]['lr'], self.global_step)
            
            # Update progress bar with lr
            postfix = {
                "loss": f"{loss_meter.avg:.4f}",
                "lr_g": f"{self.optimizers[0].param_groups[0]['lr']:.2e}",
            }
            if self.use_discriminator and len(self.optimizers) > 1:
                postfix["lr_d"] = f"{self.optimizers[1].param_groups[0]['lr']:.2e}"
            pbar.set_postfix(postfix)
            
            # Validate
            if self.global_step % self.val_every_n_steps == 0:
                val_metrics = self.validate()
                self.log(f"Step {self.global_step} - Validation: {val_metrics}")
                model.train()  # Switch back to train mode
            
            # Save checkpoint by steps
            if self.global_step % self.save_checkpoint_every_n_steps == 0:
                self.save_checkpoint(f"step_{self.global_step}.pt")
            
            # Log images
            if self.global_step % self.log_images_every_n_steps == 0:
                self.log_images(batch)
            
            # Clean up to prevent memory leak
            del log_dict
            del batch
        
        pbar.close()
        self.log(f"Training completed at step {self.global_step}")
    
    def validate(self):
        """Run validation."""
        model = self.model.module if self.is_distributed else self.model
        model.eval()
        
        loss_meter = AverageMeter()
        all_metrics = {}
        
        limit = self.limit_val_batches if self.limit_val_batches else len(self.val_dataloader)
        
        pbar = tqdm(
            enumerate(self.val_dataloader),
            total=min(limit, len(self.val_dataloader)),
            desc="Validation",
            disable=not self.is_master,
        )
        
        for batch_idx, batch in pbar:
            if batch_idx >= limit:
                break
            
            log_dict = self.validation_step(batch, batch_idx)
            
            # Aggregate metrics
            for key, value in log_dict.items():
                if key not in all_metrics:
                    all_metrics[key] = AverageMeter()
                if isinstance(value, torch.Tensor):
                    value = value.item()
                all_metrics[key].update(value)
            
            if "val/loss/total" in log_dict:
                loss_meter.update(log_dict["val/loss/total"].item())
            
            pbar.set_postfix({"val_loss": loss_meter.avg})
        
        # Log to tensorboard
        if self.is_master:
            for key, meter in all_metrics.items():
                self.writer.add_scalar(key, meter.avg, self.global_step)
            
            # Log validation images (first batch)
            first_batch = next(iter(self.val_dataloader))
            self.log_images(first_batch, prefix="val_")
        
        return {key: meter.avg for key, meter in all_metrics.items()}
    
    def log_images(self, batch, prefix=""):
        """Log images to tensorboard."""
        if not self.is_master:
            return
        
        model = self.model.module if self.is_distributed else self.model
        model.eval()
        
        # Move batch to device and convert to bf16 if needed
        if isinstance(batch, dict):
            if self.use_bf16:
                batch = {k: v.to(self.device, dtype=torch.bfloat16) if isinstance(v, torch.Tensor) and v.dtype == torch.float32 else v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            else:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        elif isinstance(batch, torch.Tensor):
            if self.use_bf16 and batch.dtype == torch.float32:
                batch = batch.to(self.device, dtype=torch.bfloat16)
            else:
                batch = batch.to(self.device)
        
        with torch.no_grad():
            # Get input
            x = model.get_input(batch)
            additional_decode_kwargs = {
                key: batch[key] for key in model.additional_decode_keys.intersection(batch)
            }
            
            # Forward pass
            if self.use_bf16:
                _, xrec, _ = model(x, **additional_decode_kwargs)
            else:
                with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                    _, xrec, _ = model(x, **additional_decode_kwargs)
            
            # Limit number of images
            x_limited = x[:self.max_log_images]
            xrec_limited = xrec[:self.max_log_images]
            
            # Convert to float32 for visualization
            x_vis = x_limited.float() if self.use_bf16 else x_limited
            xrec_vis = xrec_limited.float() if self.use_bf16 else xrec_limited
            
            # Compute diff
            diff_boost_factor = self.config["model"].get("params", {}).get("diff_boost_factor", 3.0)
            diff = 0.5 * torch.abs(torch.clamp(xrec_vis, -1.0, 1.0) - x_vis)
            diff.clamp_(0, 1.0)
            diff_normalized = 2.0 * diff - 1.0
            diff_boost = 2.0 * torch.clamp(diff_boost_factor * diff, 0.0, 1.0) - 1.0
            
            # Normalize and log
            x_log = (x_vis + 1.0) / 2.0
            xrec_log = (xrec_vis + 1.0) / 2.0
            diff_log = (diff_normalized + 1.0) / 2.0
            diff_boost_log = (diff_boost + 1.0) / 2.0
            
            self.writer.add_images(f"{prefix}images/input", x_log, self.global_step)
            self.writer.add_images(f"{prefix}images/reconstruction", xrec_log, self.global_step)
            self.writer.add_images(f"{prefix}images/diff", diff_log, self.global_step)
            self.writer.add_images(f"{prefix}images/diff_boost", diff_boost_log, self.global_step)
            
            # Log from loss module if available
            # Note: loss.log_images needs float32 for numpy conversion in colormap
            if hasattr(model.loss, "log_images"):
                x_for_loss = x_vis  # Already float32
                xrec_for_loss = xrec_vis  # Already float32
                loss_log = model.loss.log_images(x_for_loss, xrec_for_loss)
                for key, value in loss_log.items():
                    if isinstance(value, torch.Tensor) and value.ndim >= 3:
                        # Normalize and log
                        value_log = (value + 1.0) / 2.0 if value.min() < 0 else value
                        self.writer.add_images(f"{prefix}images/{key}", value_log[:self.max_log_images], self.global_step)
            
            # EMA reconstruction (if enabled)
            if hasattr(model, 'use_ema') and model.use_ema:
                with model.ema_scope():
                    if self.use_bf16:
                        _, xrec_ema, _ = model(x, **additional_decode_kwargs)
                    else:
                        with torch.amp.autocast('cuda', dtype=self.amp_dtype, enabled=self.use_amp):
                            _, xrec_ema, _ = model(x, **additional_decode_kwargs)
                    
                    xrec_ema_vis = xrec_ema.float() if self.use_bf16 else xrec_ema
                    xrec_ema_vis = xrec_ema_vis[:self.max_log_images]
                    
                    # Compute EMA diff
                    diff_ema = 0.5 * torch.abs(torch.clamp(xrec_ema_vis, -1.0, 1.0) - x_vis)
                    diff_ema.clamp_(0, 1.0)
                    diff_ema_normalized = 2.0 * diff_ema - 1.0
                    diff_ema_boost = 2.0 * torch.clamp(diff_boost_factor * diff_ema, 0.0, 1.0) - 1.0
                    
                    # Log EMA results
                    xrec_ema_log = (xrec_ema_vis + 1.0) / 2.0
                    diff_ema_log = (diff_ema_normalized + 1.0) / 2.0
                    diff_ema_boost_log = (diff_ema_boost + 1.0) / 2.0
                    
                    self.writer.add_images(f"{prefix}images/reconstruction_ema", xrec_ema_log, self.global_step)
                    self.writer.add_images(f"{prefix}images/diff_ema", diff_ema_log, self.global_step)
                    self.writer.add_images(f"{prefix}images/diff_boost_ema", diff_ema_boost_log, self.global_step)
        
        model.train()
    
    def fit(self):
        """Main training loop (step-based)."""
        self.log(f"Starting training from step {self.global_step} to {self.max_steps}")
        self.log(f"Validation every {self.val_every_n_steps} steps")
        self.log(f"Checkpoint every {self.save_checkpoint_every_n_steps} steps")
        
        # Run step-based training loop
        self.train_loop()
        
        # Final validation and checkpoint
        if self.is_master:
            self.log("Running final validation...")
            val_metrics = self.validate()
            self.log(f"Final validation metrics: {val_metrics}")
            
            self.log("Saving final checkpoint...")
            self.save_checkpoint(f"step_{self.global_step}_final.pt")
            self.save_checkpoint("checkpoint.pt")  # Latest checkpoint
        
        self.log("Training completed!")
        if self.is_master:
            self.writer.close()
            self.log_file.close()
    
    def cleanup(self):
        """Cleanup resources."""
        if self.is_master and self.writer:
            self.writer.close()
        if self.is_master and self.log_file:
            self.log_file.close()
        if self.is_distributed:
            dist.destroy_process_group()
