import os
import logging
from typing import Optional, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xarray as xr
import pytorch_lightning as pl
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset


class OceanDataset(Dataset):
    """
    Ocean/Meteorological Dataset for VAE training using xarray to read zarr data.
    Each sample randomly selects one channel from one timestep.
    Data format: (time, channel, lat, lon)
    Output format: [1, H, W] for each sample
    """
    def __init__(
        self,
        data_path: str,
        start_time: str = "20060101",
        end_time: str = "20151231",
        image_size: Optional[List[int]] = None,
        normalize: bool = True,
        training: bool = True,
        mean_path: Optional[str] = None,
        std_path: Optional[str] = None,
        enable_crop: bool = False,
        crop_size: Optional[List[int]] = None,
        crop_mode: str = "random",
        val_channels: Optional[List[int]] = None,  # 验证时使用的通道索引列表
    ):
        """
        Args:
            data_path: Path to zarr dataset
            start_time: Start date in format 'YYYYMMDD'
            end_time: End date in format 'YYYYMMDD'
            image_size: Optional target image size [H, W] for resizing
            normalize: Whether to apply normalization (data is already z-scored)
            training: Training or validation mode
            mean_path: Path to mean.nc file (optional, for denormalization)
            std_path: Path to std.nc file (optional, for denormalization)
            enable_crop: Whether to enable cropping (typically True for training, False for validation)
            crop_size: Crop size [H, W], default is [360, 720]
            crop_mode: Crop mode, either 'random' or 'sequential'
        """
        super().__init__()
        self.data_path = data_path
        self.image_size = image_size
        self.normalize = normalize
        self.training = training
        
        # Crop configuration
        self.enable_crop = enable_crop
        self.crop_size = crop_size if crop_size is not None else [360, 720]
        self.crop_mode = crop_mode
        self.crop_h, self.crop_w = self.crop_size
        self.sequential_crop_idx = 0  # For sequential cropping
        
        self.logger = logging.getLogger(__name__)
        
        # Open zarr dataset using xarray
        try:
            self.dataset = xr.open_zarr(data_path, consolidated=True)
            self.logger.info(f"Successfully loaded dataset from {data_path}")
            self.logger.info(f"Dataset shape: {self.dataset.data.shape}")
            self.logger.info(f"Channels: {len(self.dataset.channel.values)}")
        except Exception as e:
            self.logger.error(f"Failed to load dataset from {data_path}: {e}")
            raise
        
        # Get channels and times
        self.channels = self.dataset.channel.values
        self.all_channels = self.channels  # Keep all channels
        
        # For validation, use specified channels only
        if not training and val_channels is not None:
            self.val_channels = val_channels
            self.channels = [self.all_channels[i] for i in val_channels]
            self.logger.info(f"Validation mode: using channels {val_channels}")
        else:
            self.val_channels = None
        
        self.n_channels = len(self.channels)
        
        # Filter times based on date range
        times = self.dataset.time.values
        start_dt = pd.to_datetime(start_time)
        end_dt = pd.to_datetime(end_time)
        
        # Filter by date range
        filtered_times = []
        for t in times:
            t_dt = pd.to_datetime(t)
            if start_dt <= t_dt <= end_dt:
                filtered_times.append(t)
        
        self.times = np.array(filtered_times)
        
        self.logger.info(
            f"Dataset initialized: {len(self.times)} timesteps, {self.n_channels} channels"
        )
        self.logger.info(
            f"Time range: {self.times[0]} to {self.times[-1]}"
        )
        
        # Load mean and std if provided (for reference/denormalization)
        self.mean_ds = None
        self.std_ds = None
        if mean_path is not None:
            self.mean_ds = xr.open_dataarray(mean_path)
        
        if std_path is not None:
            self.std_ds = xr.open_dataarray(std_path)
    
    def __len__(self):
        # Each sample is one (time, channel) pair
        return len(self.times) * self.n_channels
    
    def __getitem__(self, idx):
        """Get a data sample
        Returns a single channel from a single timestep: [1, H, W]
        """
        try:
            # Map linear index to (time_idx, channel_idx)
            time_idx = idx // self.n_channels
            channel_idx = idx % self.n_channels
            
            # For training, randomly select a channel
            # For validation with specified channels, iterate through them sequentially
            if self.training:
                channel_idx = np.random.randint(0, self.n_channels)
            # else: use the computed channel_idx for validation (cycles through val_channels)
            
            # Get the time and channel
            time = self.times[time_idx]
            channel = self.channels[channel_idx]
            
            # Read data using xarray: select one time and one channel
            # Result shape: [lat, lon]
            data = self.dataset.sel(time=time, channel=channel).data.values
            
            # Convert to tensor and add channel dimension: [1, H, W]
            data = torch.from_numpy(data).float().unsqueeze(0)
            
            # Handle NaN values
            data = torch.nan_to_num(data, nan=0.0)
            
            # Resize if required
            if self.image_size is not None:
                data = F.interpolate(
                    data.unsqueeze(0),  # [1, 1, H, W]
                    size=tuple(self.image_size),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)  # [1, H, W]
            
            # Apply crop if enabled
            position = None
            if self.enable_crop:
                data, position = self._apply_crop(data)
            
            result = {
                "image": data,  # [1, H, W]
                "time": np.array([time], dtype=np.int64),  # Unix timestamp
                "channel": np.array([channel_idx], dtype=np.int64),  # Channel index
            }
            
            # Add position if crop is enabled
            if position is not None:
                result["position"] = position  # [h_start, h_end, w_start, w_end]
            
            return result
        
        except Exception as e:
            self.logger.error(f"Error loading data at index {idx}: {e}")
            # Return a random other sample
            if self.training:
                return self.__getitem__(np.random.randint(len(self)))
            else:
                raise
    
    def _apply_crop(self, data: torch.Tensor):
        """
        Apply crop to the input data.
        
        Args:
            data: Input tensor of shape [1, H, W]
        
        Returns:
            tuple: (cropped_data, position)
                - cropped_data: Cropped tensor of shape [1, crop_h, crop_w]
                - position: np.array [h_start, h_end, w_start, w_end]
        """
        _, h, w = data.shape
        crop_h, crop_w = self.crop_h, self.crop_w
        
        # Check if crop size is valid
        if crop_h > h or crop_w > w:
            self.logger.warning(
                f"Crop size ({crop_h}, {crop_w}) is larger than image size ({h}, {w}). "
                f"Returning original image."
            )
            return data, np.array([0, h, 0, w], dtype=np.int32)
        
        if self.crop_mode == "random":
            # Random crop
            top = np.random.randint(0, h - crop_h + 1)
            left = np.random.randint(0, w - crop_w + 1)
        
        elif self.crop_mode == "sequential":
            # Sequential crop: compute possible crop positions
            max_top = h - crop_h
            max_left = w - crop_w
            
            # Calculate number of possible crops in each dimension
            n_crops_h = max_top + 1
            n_crops_w = max_left + 1
            total_crops = n_crops_h * n_crops_w
            
            # Get current crop index (modulo to cycle through all positions)
            crop_idx = self.sequential_crop_idx % total_crops
            self.sequential_crop_idx += 1
            
            # Convert linear index to 2D position
            top = crop_idx // n_crops_w
            left = crop_idx % n_crops_w
        
        else:
            raise ValueError(f"Unknown crop_mode: {self.crop_mode}. Must be 'random' or 'sequential'.")
        
        # Apply crop
        cropped = data[:, top:top+crop_h, left:left+crop_w]
        
        # Return cropped data and position [h_start, h_end, w_start, w_end]
        position = np.array([top, top+crop_h, left, left+crop_w], dtype=np.int32)
        
        return cropped, position


class OceanLoader(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for Ocean/Meteorological data (VAE training).
    Each batch contains [B, 1, H, W] where each sample is one channel from one timestep.
    """
    def __init__(
        self,
        batch_size: int = None,  # Deprecated, use train_batch_size and val_batch_size
        train_batch_size: int = None,
        val_batch_size: int = None,
        train: DictConfig = None,
        validation: Optional[DictConfig] = None,
        num_workers: int = 0,
        prefetch_factor: int = 2,
        shuffle: bool = True,
        shuffle_test_loader: bool = False,
        shuffle_val_dataloader: bool = False,
        **kwargs,  # Accept but ignore mean_path, std_path, mask_path (used by trainer)
    ):
        super().__init__()
        
        # Support both old (batch_size) and new (train_batch_size/val_batch_size) API
        if train_batch_size is None and val_batch_size is None:
            # Old API: use batch_size for both
            if batch_size is None:
                raise ValueError("Must specify either 'batch_size' or both 'train_batch_size' and 'val_batch_size'")
            self.train_batch_size = batch_size
            self.val_batch_size = batch_size
        else:
            # New API: use separate batch sizes
            self.train_batch_size = train_batch_size if train_batch_size is not None else batch_size
            self.val_batch_size = val_batch_size if val_batch_size is not None else batch_size
        
        self.num_workers = num_workers if num_workers is not None else min(self.train_batch_size * 2, 8)
        self.prefetch_factor = prefetch_factor
        self.shuffle = shuffle
        self.shuffle_test_loader = shuffle_test_loader
        self.shuffle_val_dataloader = shuffle_val_dataloader
        
        # Create training dataset
        if train is None:
            raise ValueError("Training configuration must be provided")
        
        # Get mean and std paths from data_path directory
        data_path = train.data_path
        mean_path = train.get("mean_path", None)
        std_path = train.get("std_path", None)
        
        # Auto-detect mean/std paths if not provided
        if mean_path is None and os.path.exists(data_path):
            potential_mean = os.path.join(data_path, "mean.nc")
            if os.path.exists(potential_mean):
                mean_path = potential_mean
        
        if std_path is None and os.path.exists(data_path):
            potential_std = os.path.join(data_path, "std.nc")
            if os.path.exists(potential_std):
                std_path = potential_std
        
        self.train_dataset = OceanDataset(
            data_path=data_path,
            start_time=train.get("start_time", "20060101"),
            end_time=train.get("end_time", "20141231"),
            image_size=train.get("image_size", None),
            normalize=train.get("normalize", True),
            training=True,
            mean_path=mean_path,
            std_path=std_path,
            enable_crop=train.get("enable_crop", False),
            crop_size=train.get("crop_size", None),
            crop_mode=train.get("crop_mode", "random"),
        )
        
        # Create validation dataset
        if validation is not None:
            val_data_path = validation.data_path
            val_mean_path = validation.get("mean_path", None)
            val_std_path = validation.get("std_path", None)
            
            # Auto-detect mean/std paths for validation
            if val_mean_path is None and os.path.exists(val_data_path):
                potential_mean = os.path.join(val_data_path, "mean.nc")
                if os.path.exists(potential_mean):
                    val_mean_path = potential_mean
            
            if val_std_path is None and os.path.exists(val_data_path):
                potential_std = os.path.join(val_data_path, "std.nc")
                if os.path.exists(potential_std):
                    val_std_path = potential_std
            
            self.val_dataset = OceanDataset(
                data_path=val_data_path,
                start_time=validation.get("start_time", "20150101"),
                end_time=validation.get("end_time", "20151231"),
                image_size=validation.get("image_size", None),
                normalize=validation.get("normalize", True),
                training=False,
                mean_path=val_mean_path,
                std_path=val_std_path,
                enable_crop=validation.get("enable_crop", False),  # Default: no crop for validation
                crop_size=validation.get("crop_size", None),
                crop_mode=validation.get("crop_mode", "sequential"),  # Sequential for validation
                val_channels=validation.get("val_channels", None),  # Specify validation channels
            )
        else:
            print("Warning: No Validation Dataset defined, using training dataset")
            self.val_dataset = self.train_dataset
    
    def prepare_data(self):
        """Data preparation (download, etc.)"""
        pass
    
    def train_dataloader(self):
        # Use DistributedSampler in DDP mode
        sampler = None
        shuffle = self.shuffle
        
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            from torch.utils.data.distributed import DistributedSampler
            sampler = DistributedSampler(
                self.train_dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=self.shuffle,
                drop_last=True,
            )
            shuffle = False  # Sampler handles shuffling
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            sampler=sampler,
            shuffle=shuffle,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            drop_last=True,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False,
        )
    
    def val_dataloader(self):
        # Use DistributedSampler in DDP mode
        sampler = None
        shuffle = self.shuffle_val_dataloader
        
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            from torch.utils.data.distributed import DistributedSampler
            sampler = DistributedSampler(
                self.val_dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=self.shuffle_val_dataloader,
                drop_last=True,
            )
            shuffle = False  # Sampler handles shuffling
        
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            sampler=sampler,
            shuffle=shuffle,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            drop_last=True,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False,
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=self.shuffle_test_loader,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            drop_last=True,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False,
        )
