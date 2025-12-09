import logging
import math
import re
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from einops import rearrange
from omegaconf import ListConfig
from packaging import version
from safetensors.torch import load_file as load_safetensors
import xarray as xr
from .modules.regularizers import AbstractRegularizer
from .modules.utils.ema import LitEma
from .util import (default, get_nested_attribute, get_obj_from_str,
                    instantiate_from_config)

logpy = logging.getLogger(__name__)


class BaseAutoencoder(nn.Module):
    """
    统一的 Autoencoder 基类，包含所有核心功能：
    - EMA 支持
    - 训练/验证逻辑
    - Discriminator 训练
    - Checkpoint 加载
    """

    def __init__(
        self,
        *,
        encoder_config: Dict,
        decoder_config: Dict,
        loss_config: Dict,
        regularizer_config: Dict,
        input_key: str = "image",
        ckpt_path: Optional[str] = None,
        ckpt_engine: Optional[str] = None,
        ignore_keys: Union[Tuple, list, ListConfig] = (),
        monitor: Optional[str] = None,
        diff_boost_factor: float = 3.0,
        disc_start_iter: int = 0,
        lr_g_factor: float = 1.0,
        use_bf16: bool = False,
        ema_decay: Optional[float] = None,
        trainable_ae_params: Optional[List[List[str]]] = None,
        ae_optimizer_args: Optional[List[Dict]] = None,
        trainable_disc_params: Optional[List[List[str]]] = None,
        disc_optimizer_args: Optional[List[Dict]] = None,
        optimizer_config: Optional[Dict] = None,
        additional_decode_keys: Optional[List[str]] = None,
    ):
        super().__init__()

        # 基础配置
        self.input_key = input_key
        self.use_ema = ema_decay is not None
        self.use_bf16 = use_bf16
        if monitor is not None:
            self.monitor = monitor

        # 核心模块
        self.encoder: torch.nn.Module = instantiate_from_config(encoder_config)
        self.decoder: torch.nn.Module = instantiate_from_config(decoder_config)
        self.loss: torch.nn.Module = instantiate_from_config(loss_config)
        self.regularization: AbstractRegularizer = instantiate_from_config(regularizer_config)
        
        # BF16 混合精度由 Lightning 的 precision plugin 自动处理
        # 不需要手动转换模型，trainer.precision="bf16" 会自动管理类型转换
        # 这样可以避免 FSDP 的类型不一致问题和 BatchNorm buffer 类型问题
        if self.use_bf16:
            logpy.info("BF16 mixed precision enabled - managed by Lightning precision plugin")

        # EMA
        if self.use_ema:
            self.model_ema = LitEma(self, decay=ema_decay)
            logpy.info(f"Keeping EMAs of {len(list(self.model_ema.buffers()))}.")

        # 优化器配置
        self.optimizer_config = default(optimizer_config, {"target": "torch.optim.Adam"})
        self.diff_boost_factor = diff_boost_factor
        self.disc_start_iter = disc_start_iter
        self.lr_g_factor = lr_g_factor
        
        # 可训练参数配置
        self.trainable_ae_params = trainable_ae_params
        if self.trainable_ae_params is not None:
            self.ae_optimizer_args = default(
                ae_optimizer_args,
                [{} for _ in range(len(self.trainable_ae_params))],
            )
            assert len(self.ae_optimizer_args) == len(self.trainable_ae_params)
        else:
            self.ae_optimizer_args = [{}]

        self.trainable_disc_params = trainable_disc_params
        if self.trainable_disc_params is not None:
            self.disc_optimizer_args = default(
                disc_optimizer_args,
                [{} for _ in range(len(self.trainable_disc_params))],
            )
            assert len(self.disc_optimizer_args) == len(self.trainable_disc_params)
        else:
            self.disc_optimizer_args = [{}]

        # Checkpoint
        if ckpt_path is not None:
            assert ckpt_engine is None, "Can't set ckpt_engine and ckpt_path"
            logpy.warn("Checkpoint path is deprecated, use `checkpoint_engine` instead")
        self.apply_ckpt(default(ckpt_path, ckpt_engine))
        
        self.additional_decode_keys = set(default(additional_decode_keys, []))

    def apply_ckpt(self, ckpt: Union[None, str, dict]):
        if ckpt is None:
            return
        if isinstance(ckpt, str):
            if ckpt.endswith("ckpt"):
                sd = torch.load(ckpt, map_location="cpu")["state_dict"]
            elif ckpt.endswith("safetensors"):
                sd = load_safetensors(ckpt)
            else:
                raise NotImplementedError
            missing, unexpected = self.load_state_dict(sd, strict=False)
            print(f"Restored from {ckpt} with {len(missing)} missing and {len(unexpected)} unexpected keys")
            if len(missing) > 0:
                print(f"Missing Keys: {missing}")
            if len(unexpected) > 0:
                print(f"Unexpected Keys: {unexpected}")

    def get_input(self, batch: Dict) -> torch.Tensor:
        return batch[self.input_key]

    def _get_module_dtype(self, module: Optional[nn.Module]) -> Optional[torch.dtype]:
        """Return the dtype of the first parameter/buffer in the module, if any."""
        if module is None:
            return None
        for param in module.parameters():
            return param.dtype
        for buffer in module.buffers():
            if buffer.dtype is not None:
                return buffer.dtype
        return None

    def _maybe_cast_tensor_to_module_dtype(
        self, tensor: torch.Tensor, module: Optional[nn.Module]
    ) -> torch.Tensor:
        """
        With autocast, we don't need manual casting - autocast handles it.
        This method is kept for backward compatibility but does nothing when autocast is used.
        """
        # When autocast is enabled, let it handle the dtype conversion automatically
        return tensor

    def get_autoencoder_params(self) -> list:
        params = []
        if hasattr(self.loss, "get_trainable_autoencoder_parameters"):
            params += list(self.loss.get_trainable_autoencoder_parameters())
        if hasattr(self.regularization, "get_trainable_parameters"):
            params += list(self.regularization.get_trainable_parameters())
        params = params + list(self.encoder.parameters())
        params = params + list(self.decoder.parameters())
        return params

    def get_discriminator_params(self) -> list:
        if hasattr(self.loss, "get_trainable_parameters"):
            params = list(self.loss.get_trainable_parameters())
        else:
            params = []
        return params

    def get_last_layer(self):
        return self.decoder.get_last_layer()

    def encode(
        self,
        x: torch.Tensor,
        return_reg_log: bool = False,
        unregularized: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        """基础 encode 方法，子类可以重写"""
        x = self._maybe_cast_tensor_to_module_dtype(x, self.encoder)

        z = self.encoder(x)
        if unregularized:
            return z, dict()
        z, reg_log = self.regularization(z)
        if return_reg_log:
            return z, reg_log
        return z

    def decode(self, z: torch.Tensor, **kwargs) -> torch.Tensor:
        """基础 decode 方法，子类可以重写"""
        z = self._maybe_cast_tensor_to_module_dtype(z, self.decoder)

        x = self.decoder(z, **kwargs)
        return x

    def forward(
        self, x: torch.Tensor, **additional_decode_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        z, reg_log = self.encode(x, return_reg_log=True)
        dec = self.decode(z, **additional_decode_kwargs)
        return z, dec, reg_log

    # ============ Training Logic ============
    
    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema.store(self.parameters())
            self.model_ema.copy_to(self)
            if context is not None:
                logpy.info(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.parameters())
                if context is not None:
                    logpy.info(f"{context}: Restored training weights")

    # ============ Optimizer Configuration ============
    
    def get_param_groups(
        self, parameter_names: List[List[str]], optimizer_args: List[dict]
    ) -> Tuple[List[Dict[str, Any]], int]:
        groups = []
        num_params = 0
        for names, args in zip(parameter_names, optimizer_args):
            params = []
            for pattern_ in names:
                pattern_params = []
                pattern = re.compile(pattern_)
                for p_name, param in self.named_parameters():
                    if re.match(pattern, p_name):
                        pattern_params.append(param)
                        num_params += param.numel()
                if len(pattern_params) == 0:
                    logpy.warn(f"Did not find parameters for pattern {pattern_}")
                params.extend(pattern_params)
            groups.append({"params": params, **args})
        return groups, num_params

    def instantiate_optimizer_from_config(self, params, lr, cfg):
        logpy.info(f"loading >>> {cfg['target']} <<< optimizer from config")
        return get_obj_from_str(cfg["target"])(
            params, lr=lr, **cfg.get("params", dict())
        )

    def configure_optimizers(self) -> List[torch.optim.Optimizer]:
        if self.trainable_ae_params is None:
            ae_params = self.get_autoencoder_params()
        else:
            ae_params, num_ae_params = self.get_param_groups(
                self.trainable_ae_params, self.ae_optimizer_args
            )
            logpy.info(f"Number of trainable autoencoder parameters: {num_ae_params:,}")
            
        if self.trainable_disc_params is None:
            disc_params = self.get_discriminator_params()
        else:
            disc_params, num_disc_params = self.get_param_groups(
                self.trainable_disc_params, self.disc_optimizer_args
            )
            logpy.info(f"Number of trainable discriminator parameters: {num_disc_params:,}")
            
        opt_ae = self.instantiate_optimizer_from_config(
            ae_params,
            default(self.lr_g_factor, 1.0) * self.learning_rate,
            self.optimizer_config,
        )
        opts = [opt_ae]
        if len(disc_params) > 0:
            opt_disc = self.instantiate_optimizer_from_config(
                disc_params, self.learning_rate, self.optimizer_config
            )
            opts.append(opt_disc)
        return opts


class AutoencoderKL(BaseAutoencoder):
    """标准 VAE with KL regularization，使用标准 Encoder/Decoder"""
    
    def __init__(self, embed_dim: int, ddconfig: dict, **kwargs):
        self.max_batch_size = kwargs.pop("max_batch_size", None)
        ckpt_path = kwargs.pop("ckpt_path", None)
        ckpt_engine = kwargs.pop("ckpt_engine", None)
        
        if "lossconfig" in kwargs:
            kwargs["loss_config"] = kwargs.pop("lossconfig")
        
        # 构建标准 encoder/decoder
        super().__init__(
            encoder_config={
                "target": "sgm.modules.model.Encoder",
                "params": ddconfig,
            },
            decoder_config={
                "target": "sgm.modules.model.Decoder",
                "params": ddconfig,
            },
            regularizer_config={
                "target": "sgm.modules.regularizers.DiagonalGaussianRegularizer"
            },
            **kwargs,
        )
        
        # 量化层
        self.quant_conv = torch.nn.Conv2d(
            (1 + ddconfig["double_z"]) * ddconfig["z_channels"],
            (1 + ddconfig["double_z"]) * embed_dim,
            1,
        )
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.embed_dim = embed_dim

        # 加载 checkpoint
        self.apply_ckpt(default(ckpt_path, ckpt_engine))

    def encode(
        self, x: torch.Tensor, return_reg_log: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        x = self._maybe_cast_tensor_to_module_dtype(x, self.encoder)
        
        if self.max_batch_size is None:
            z = self.encoder(x)
            z = self.quant_conv(z)
        else:
            N = x.shape[0]
            bs = self.max_batch_size
            n_batches = int(math.ceil(N / bs))
            z = list()
            for i_batch in range(n_batches):
                z_batch = self.encoder(x[i_batch * bs : (i_batch + 1) * bs])
                z_batch = self.quant_conv(z_batch)
                z.append(z_batch)
            z = torch.cat(z, 0)

        z, reg_log = self.regularization(z)
        if return_reg_log:
            return z, reg_log
        return z

    def decode(self, z: torch.Tensor, **decoder_kwargs) -> torch.Tensor:
        z = self._maybe_cast_tensor_to_module_dtype(z, self.post_quant_conv)
        
        if self.max_batch_size is None:
            dec = self.post_quant_conv(z)
            dec = self.decoder(dec, **decoder_kwargs)
        else:
            N = z.shape[0]
            bs = self.max_batch_size
            n_batches = int(math.ceil(N / bs))
            dec = list()
            for i_batch in range(n_batches):
                dec_batch = self.post_quant_conv(z[i_batch * bs : (i_batch + 1) * bs])
                dec_batch = self.decoder(dec_batch, **decoder_kwargs)
                dec.append(dec_batch)
            dec = torch.cat(dec, 0)
        return dec


class AutoencoderKL_DCAE(BaseAutoencoder):
    """VAE with custom encoder/decoder (e.g., DC-AE 高压缩率模型)"""
    
    def __init__(self, embed_dim: int, encoder_config: dict, decoder_config: dict, ddconfig: dict, **kwargs):
        self.max_batch_size = kwargs.pop("max_batch_size", None)
        ckpt_path = kwargs.pop("ckpt_path", None)
        ckpt_engine = kwargs.pop("ckpt_engine", None)
        
        if "lossconfig" in kwargs:
            kwargs["loss_config"] = kwargs.pop("lossconfig")
        
        # 从 kwargs 中提取 regularizer_config，如果没有则使用默认值
        regularizer_config = kwargs.pop("regularizer_config", {
            "target": "sgm.modules.regularizers.DiagonalGaussianRegularizer"
        })
        
        # 使用自定义 encoder/decoder
        super().__init__(
            encoder_config=encoder_config,
            decoder_config=decoder_config,
            regularizer_config=regularizer_config,
            **kwargs,
        )
        
        # 量化层
        self.quant_conv = torch.nn.Conv2d(
            (1 + ddconfig["double_z"]) * ddconfig["z_channels"],
            (1 + ddconfig["double_z"]) * embed_dim,
            1,
        )
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.embed_dim = embed_dim

        # 加载 checkpoint
        self.apply_ckpt(default(ckpt_path, ckpt_engine))

    def encode(
        self, x: torch.Tensor, return_reg_log: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict]]:
        x = self._maybe_cast_tensor_to_module_dtype(x, self.encoder)
        
        if self.max_batch_size is None:
            z = self.encoder(x)
            z = self.quant_conv(z)
        else:
            N = x.shape[0]
            bs = self.max_batch_size
            n_batches = int(math.ceil(N / bs))
            z = list()
            for i_batch in range(n_batches):
                z_batch = self.encoder(x[i_batch * bs : (i_batch + 1) * bs])
                z_batch = self.quant_conv(z_batch)
                z.append(z_batch)
            z = torch.cat(z, 0)

        z, reg_log = self.regularization(z)
        if return_reg_log:
            return z, reg_log
        return z

    def decode(self, z: torch.Tensor, **decoder_kwargs) -> torch.Tensor:
        z = self._maybe_cast_tensor_to_module_dtype(z, self.post_quant_conv)
        
        if self.max_batch_size is None:
            dec = self.post_quant_conv(z)
            dec = self.decoder(dec, **decoder_kwargs)
        else:
            N = z.shape[0]
            bs = self.max_batch_size
            n_batches = int(math.ceil(N / bs))
            dec = list()
            for i_batch in range(n_batches):
                dec_batch = self.post_quant_conv(z[i_batch * bs : (i_batch + 1) * bs])
                dec_batch = self.decoder(dec_batch, **decoder_kwargs)
                dec.append(dec_batch)
            dec = torch.cat(dec, 0)
        return dec


# Backward compatibility
AutoencodingEngine = BaseAutoencoder
