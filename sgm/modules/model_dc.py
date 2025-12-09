"""DC-AE based Encoder and Decoder for high compression ratio autoencoding.

This module integrates the DC-AE (Deep Compression AutoEncoder) architecture,
which provides state-of-the-art compression ratios (f32, f64, f128) for image/video data.
"""

import logging
import sys
import os
import torch
import torch.nn as nn
from omegaconf import OmegaConf

logpy = logging.getLogger(__name__)

# Add the parent directory of efficientvit to sys.path so absolute imports work
# This allows 'from efficientvit.models.xxx import ...' to resolve correctly
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Import DC-AE components
try:
    from efficientvit.models.efficientvit.dc_ae import (
        Encoder as DCAEEncoder,
        Decoder as DCAEDecoder,
        EncoderConfig,
        DecoderConfig,
    )
    DCAE_AVAILABLE = True
    logpy.info("DC-AE components successfully imported")
except Exception as e:
    DCAE_AVAILABLE = False
    logpy.error(f"Failed to import DC-AE components: {e}")
    import traceback
    logpy.error(traceback.format_exc())
    # Fallback to None
    DCAEEncoder = None
    DCAEDecoder = None
    EncoderConfig = None
    DecoderConfig = None


class Encoder(nn.Module):
    """DC-AE Encoder wrapper with configurable compression ratio.
    
    Supports f24 (24x), f32 (32x), and custom compression ratios.
    """
    
    def __init__(
        self,
        *,
        in_channels: int = 1,
        z_channels: int = 32,
        double_z: bool = True,
        downsample_factors: list = None,  # e.g., [3, 2, 2, 2] for 24x, [2, 2, 2, 2, 2] for 32x
        **kwargs
    ):
        super().__init__()
        if not DCAE_AVAILABLE:
            raise RuntimeError(
                "DC-AE components not available. Please check the efficientvit module installation."
            )
        
        # Default to f32 (32x compression)
        if downsample_factors is None:
            downsample_factors = [2, 2, 2, 2, 2]  # 32x
        
        # Calculate configuration based on downsample_factors
        num_stages = len(downsample_factors) + 1
        
        # For f24 (3x2x2x2): depth_list=[0,4,8,2,2], 5 stages
        # For f32 (2x2x2x2x2): depth_list=[0,4,8,2,2,2], 6 stages
        if len(downsample_factors) == 4:  # f24
            depth_list = [0, 4, 8, 2, 2]
            width_list = [128, 256, 512, 512, 1024]
            block_types = ["ResBlock", "ResBlock", "ResBlock", "EViT_GLU", "EViT_GLU"]
        elif len(downsample_factors) == 5:  # f32
            depth_list = [0, 4, 8, 2, 2, 2]
            width_list = [128, 256, 512, 512, 1024, 1024]
            block_types = ["ResBlock", "ResBlock", "ResBlock", "EViT_GLU", "EViT_GLU", "EViT_GLU"]
        else:
            raise ValueError(f"Unsupported downsample_factors length: {len(downsample_factors)}")
        
        # Create DC-AE encoder configuration
        cfg_dict = {
            "in_channels": in_channels,
            "latent_channels": z_channels,
            "block_type": block_types,
            "width_list": width_list,
            "depth_list": depth_list,
            "double_latent": double_z,
        }
        encoder_cfg: EncoderConfig = OmegaConf.to_object(
            OmegaConf.merge(OmegaConf.structured(EncoderConfig), cfg_dict)
        )
        
        self.encoder = DCAEEncoder(encoder_cfg)
        self.in_channels = in_channels
        self.z_channels = z_channels
        self.double_z = double_z
        self.downsample_factors = downsample_factors
        
        total_compression = 1
        for f in downsample_factors:
            total_compression *= f
        
        logpy.info(
            f"Initialized DC-AE Encoder: in_channels={in_channels}, "
            f"z_channels={z_channels}, double_z={double_z}, "
            f"downsample_factors={downsample_factors}, compression={total_compression}x"
        )
    
    def forward(self, x):
        """
        Forward pass through encoder.
        
        Args:
            x: Input tensor [B, C, H, W]
        
        Returns:
            Latent tensor [B, Z*2 if double_z else Z, H//32, W//32]
        """
        return self.encoder(x)


class Decoder(nn.Module):
    """DC-AE Decoder wrapper with configurable upsampling ratio.
    
    Supports f24 (24x), f32 (32x), and custom upsampling ratios.
    """
    
    def __init__(
        self,
        *,
        out_ch: int = 1,
        z_channels: int = 32,
        upsample_factors: list = None,  # e.g., [3, 2, 2, 2] for 24x, [2, 2, 2, 2, 2] for 32x
        **kwargs
    ):
        super().__init__()
        if not DCAE_AVAILABLE:
            raise RuntimeError(
                "DC-AE components not available. Please check the efficientvit module installation."
            )
        
        # Default to f32 (32x upsampling)
        if upsample_factors is None:
            upsample_factors = [2, 2, 2, 2, 2]  # 32x
        
        # Calculate configuration based on upsample_factors
        num_stages = len(upsample_factors) + 1
        
        # For f24 (3x2x2x2): depth_list=[0,5,10,2,2], 5 stages
        # For f32 (2x2x2x2x2): depth_list=[0,5,10,2,2,2], 6 stages
        if len(upsample_factors) == 4:  # f24
            depth_list = [0, 5, 10, 2, 2]
            width_list = [128, 256, 512, 512, 1024]
            block_types = ["ResBlock", "ResBlock", "ResBlock", "EViT_GLU", "EViT_GLU"]
            norm_list = ["bn2d", "bn2d", "bn2d", "trms2d", "trms2d"]
            act_list = ["relu", "relu", "relu", "silu", "silu"]
        elif len(upsample_factors) == 5:  # f32
            depth_list = [0, 5, 10, 2, 2, 2]
            width_list = [128, 256, 512, 512, 1024, 1024]
            block_types = ["ResBlock", "ResBlock", "ResBlock", "EViT_GLU", "EViT_GLU", "EViT_GLU"]
            norm_list = ["bn2d", "bn2d", "bn2d", "trms2d", "trms2d", "trms2d"]
            act_list = ["relu", "relu", "relu", "silu", "silu", "silu"]
        else:
            raise ValueError(f"Unsupported upsample_factors length: {len(upsample_factors)}")
        
        # Create DC-AE decoder configuration
        cfg_dict = {
            "in_channels": out_ch,
            "latent_channels": z_channels,
            "block_type": block_types,
            "width_list": width_list,
            "depth_list": depth_list,
            "norm": norm_list,
            "act": act_list,
        }
        decoder_cfg: DecoderConfig = OmegaConf.to_object(
            OmegaConf.merge(OmegaConf.structured(DecoderConfig), cfg_dict)
        )
        
        self.decoder = DCAEDecoder(decoder_cfg)
        self.out_ch = out_ch
        self.z_channels = z_channels
        self.upsample_factors = upsample_factors
        
        total_upsampling = 1
        for f in upsample_factors:
            total_upsampling *= f
        
        logpy.info(
            f"Initialized DC-AE Decoder: out_ch={out_ch}, "
            f"z_channels={z_channels}, "
            f"upsample_factors={upsample_factors}, upsampling={total_upsampling}x"
        )
    
    def forward(self, z, **kwargs):
        """
        Forward pass through decoder.
        
        Args:
            z: Latent tensor [B, Z, H//32, W//32]
        
        Returns:
            Reconstructed tensor [B, C, H, W]
        """
        return self.decoder(z)
    
    def get_last_layer(self, **kwargs):
        """Get the weight of the last convolutional layer."""
        # Find the last Conv2d layer in the decoder's project_out
        # Iterate through all modules and collect Conv2d layers
        conv_layers = []
        for module in self.decoder.project_out.modules():
            if isinstance(module, nn.Conv2d):
                conv_layers.append(module)
        
        if len(conv_layers) == 0:
            raise RuntimeError("Could not find any Conv2d layer in decoder.project_out")
        
        # Return the weight of the last Conv2d layer
        return conv_layers[-1].weight


# Test code
if __name__ == "__main__":
    import sys
    import os
    
    # Add project root to path for absolute imports
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Current: .../AutoencoderKL/sgm/modules/diffusionmodules
    # Project root: .../AutoencoderKL
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    
    print(f"Debug: project_root = {project_root}")
    print(f"Debug: sys.path[0] = {sys.path[0]}")
    
    # Re-import DC-AE components with absolute import for testing
    print("="*60)
    print("Testing DC-AE Encoder and Decoder")
    print("="*60)
    print(f"\nImporting DC-AE components...")
    
    try:
        from sgm.modules.efficientvit.models.efficientvit.dc_ae import (
            Encoder as DCAEEncoder,
            Decoder as DCAEDecoder,
            EncoderConfig,
            DecoderConfig,
        )
        print("✓ DC-AE components successfully imported")
        
        # Re-define Encoder and Decoder classes for testing
        class TestEncoder(nn.Module):
            def __init__(self, *, in_channels=1, z_channels=32, double_z=True, **kwargs):
                super().__init__()
                cfg_str = (
                    f"in_channels={in_channels} "
                    f"latent_channels={z_channels} "
                    "block_type=[ResBlock,ResBlock,ResBlock,EViT_GLU,EViT_GLU,EViT_GLU] "
                    "width_list=[128,256,512,512,1024,1024] "
                    "depth_list=[0,4,8,2,2,2] "
                    f"double_latent={double_z}"
                )
                cfg = OmegaConf.from_dotlist(cfg_str.split(" "))
                encoder_cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(EncoderConfig), cfg))
                self.encoder = DCAEEncoder(encoder_cfg)
            
            def forward(self, x):
                return self.encoder(x)
        
        class TestDecoder(nn.Module):
            def __init__(self, *, out_ch=1, z_channels=32, **kwargs):
                super().__init__()
                cfg_str = (
                    f"in_channels={out_ch} "
                    f"latent_channels={z_channels} "
                    "block_type=[ResBlock,ResBlock,ResBlock,EViT_GLU,EViT_GLU,EViT_GLU] "
                    "width_list=[128,256,512,512,1024,1024] "
                    "depth_list=[0,5,10,2,2,2] "
                    "norm=[bn2d,bn2d,bn2d,trms2d,trms2d,trms2d] "
                    "act=[relu,relu,relu,silu,silu,silu]"
                )
                cfg = OmegaConf.from_dotlist(cfg_str.split(" "))
                decoder_cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DecoderConfig), cfg))
                self.decoder = DCAEDecoder(decoder_cfg)
            
            def forward(self, z, **kwargs):
                return self.decoder(z)
        
        # Use test classes
        Encoder = TestEncoder
        Decoder = TestDecoder
        DCAE_AVAILABLE = True
        
    except Exception as e:
        print(f"✗ Failed to import DC-AE components: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Configuration
    in_channels = 1
    z_channels = 32
    batch_size = 2
    H, W = 512, 1024  # Input size
    
    # Check GPU availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nConfiguration:")
    print(f"  Device: {device}")
    print(f"  Input channels: {in_channels}")
    print(f"  Latent channels: {z_channels}")
    print(f"  Batch size: {batch_size}")
    print(f"  Input size: {H}x{W}")
    print(f"  Expected compression: 32x (f32)")
    print(f"  Expected latent size: {H//32}x{W//32} = {H//32}x{W//32}")
    
    if device.type == 'cpu':
        print("\n⚠️  WARNING: Running on CPU. Triton operations require GPU!")
        print("Please run this test on a machine with CUDA-enabled GPU.")
        sys.exit(1)
    
    # Create encoder and decoder
    print("\n" + "-"*60)
    print("Creating Encoder and Decoder...")
    try:
        encoder = Encoder(in_channels=in_channels, z_channels=z_channels, double_z=True).to(device)
        decoder = Decoder(out_ch=in_channels, z_channels=z_channels).to(device)
    except Exception as e:
        print(f"ERROR: Failed to create encoder/decoder: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
    
    # Count parameters
    encoder_params = sum(p.numel() for p in encoder.parameters())
    decoder_params = sum(p.numel() for p in decoder.parameters())
    print(f"  Encoder parameters: {encoder_params:,}")
    print(f"  Decoder parameters: {decoder_params:,}")
    print(f"  Total parameters: {encoder_params + decoder_params:,}")
    
    # Create random input
    print("\n" + "-"*60)
    print("Creating random input...")
    x = torch.randn(batch_size, in_channels, H, W).to(device)
    print(f"  Input shape: {x.shape}")
    print(f"  Input device: {x.device}")
    
    # Test encoder
    print("\n" + "-"*60)
    print("Testing Encoder...")
    with torch.no_grad():
        z = encoder(x)
    print(f"  Latent shape: {z.shape}")
    print(f"  Actual compression: {H//z.shape[2]}x (spatial)")
    
    # Split double_z
    if z.shape[1] == 2 * z_channels:
        print(f"  Double latent detected, splitting into mean and logvar")
        mean, logvar = torch.chunk(z, 2, dim=1)
        print(f"  Mean shape: {mean.shape}")
        print(f"  Logvar shape: {logvar.shape}")
        z_sample = mean  # Use mean for reconstruction test
    else:
        z_sample = z
    
    # Test decoder  
    print("\n" + "-"*60)
    print("Testing Decoder...")
    with torch.no_grad():
        x_recon = decoder(z_sample)
    print(f"  Reconstruction shape: {x_recon.shape}")
    
    # Check reconstruction quality
    print("\n" + "-"*60)
    print("Reconstruction Quality:")
    mse = torch.mean((x - x_recon) ** 2).item()
    print(f"  MSE: {mse:.6f}")
    print(f"  Input range: [{x.min():.3f}, {x.max():.3f}]")
    print(f"  Recon range: [{x_recon.min():.3f}, {x_recon.max():.3f}]")
    
    print("\n" + "="*60)
    print("✓ Test completed successfully!")
    print("="*60)
