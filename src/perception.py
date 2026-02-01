"""
Bioelectric-Aware Perception Module

Extends standard NCA perception with bioelectric-specific sensing:
- Voltage gradients (electrotaxis)
- Gap junction connectivity patterns
- Polarity field sensing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class BioelectricPerception(nn.Module):
    """
    Bioelectric-aware perception for BioNCA.
    
    Standard NCA perception uses Sobel filters to detect gradients.
    We extend this with:
    1. Explicit Vm gradient sensing (cells can "sense" voltage gradients)
    2. Gap junction weighted neighbor states
    3. Polarity field alignment
    4. Laplacian for boundary detection
    """
    
    def __init__(
        self,
        n_channels: int = 24,
        include_identity: bool = True,
        include_gradients: bool = True,
        include_laplacian: bool = True,
        include_gap_weighted: bool = True,
        device: str = "cpu"
    ):
        super().__init__()
        
        self.n_channels = n_channels
        self.include_identity = include_identity
        self.include_gradients = include_gradients
        self.include_laplacian = include_laplacian
        self.include_gap_weighted = include_gap_weighted
        self.device = device
        
        # Sobel filters for gradient computation
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32) / 8
        
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32) / 8
        
        laplacian = torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ], dtype=torch.float32)
        
        # Register as buffers (not parameters)
        self.register_buffer("sobel_x", sobel_x.unsqueeze(0).unsqueeze(0))
        self.register_buffer("sobel_y", sobel_y.unsqueeze(0).unsqueeze(0))
        self.register_buffer("laplacian_kernel", laplacian.unsqueeze(0).unsqueeze(0))
        
        # Neighbor averaging kernel for gap junction sensing
        neighbor_kernel = torch.tensor([
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0]
        ], dtype=torch.float32) / 4
        self.register_buffer("neighbor_kernel", neighbor_kernel.unsqueeze(0).unsqueeze(0))
        
        # Compute output size
        self.output_channels = self._compute_output_channels()
        
        self.to(device)
    
    def _compute_output_channels(self) -> int:
        """Compute the number of output perception channels."""
        n = 0
        if self.include_identity:
            n += self.n_channels
        if self.include_gradients:
            n += self.n_channels * 2  # x and y gradients
        if self.include_laplacian:
            n += 1  # Vm laplacian
        if self.include_gap_weighted:
            n += 1  # Gap-weighted Vm average
        return n
    
    def forward(
        self,
        state_grid: torch.Tensor,
        rotation_angle: Optional[float] = None
    ) -> torch.Tensor:
        """
        Compute perception vector for each cell.
        
        Args:
            state_grid: [batch, height, width, channels]
            rotation_angle: Optional rotation of perception field (radians)
            
        Returns:
            Perception grid: [batch, height, width, perception_channels]
        """
        # Permute to [batch, channels, height, width]
        x = state_grid.permute(0, 3, 1, 2)
        
        perception_parts = []
        
        # 1. Identity (cell's own state)
        if self.include_identity:
            perception_parts.append(x)
        
        # 2. Spatial gradients
        if self.include_gradients:
            # Get Sobel kernels (possibly rotated)
            sobel_x, sobel_y = self._get_sobel_kernels(rotation_angle)
            
            # Apply to all channels
            grad_x = F.conv2d(
                x, 
                sobel_x.expand(self.n_channels, 1, 3, 3),
                padding=1, 
                groups=self.n_channels
            )
            grad_y = F.conv2d(
                x,
                sobel_y.expand(self.n_channels, 1, 3, 3),
                padding=1,
                groups=self.n_channels
            )
            
            perception_parts.extend([grad_x, grad_y])
        
        # 3. Vm Laplacian (for detecting voltage boundaries)
        if self.include_laplacian:
            vm_idx = 4  # Vm channel index
            vm = x[:, vm_idx:vm_idx+1]
            vm_laplacian = F.conv2d(vm, self.laplacian_kernel, padding=1)
            perception_parts.append(vm_laplacian)
        
        # 4. Gap junction weighted neighbor average
        if self.include_gap_weighted:
            vm_idx = 4
            gap_idx = 6
            vm = x[:, vm_idx:vm_idx+1]
            gap = x[:, gap_idx:gap_idx+1]
            
            # Weight neighbors by gap junction conductance
            weighted_vm = vm * gap
            gap_avg = F.conv2d(weighted_vm, self.neighbor_kernel, padding=1)
            
            # Normalize by total conductance
            gap_sum = F.conv2d(gap, self.neighbor_kernel, padding=1) + 1e-6
            gap_avg = gap_avg / gap_sum
            
            perception_parts.append(gap_avg)
        
        # Concatenate all perception channels
        perception = torch.cat(perception_parts, dim=1)
        
        # Permute back to [batch, height, width, channels]
        return perception.permute(0, 2, 3, 1)
    
    def _get_sobel_kernels(
        self,
        angle: Optional[float]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get Sobel kernels, optionally rotated."""
        if angle is None or angle == 0:
            return self.sobel_x, self.sobel_y
        
        # Rotate kernels
        cos_a = torch.cos(torch.tensor(angle, device=self.device))
        sin_a = torch.sin(torch.tensor(angle, device=self.device))
        
        sobel_x_rot = cos_a * self.sobel_x - sin_a * self.sobel_y
        sobel_y_rot = sin_a * self.sobel_x + cos_a * self.sobel_y
        
        return sobel_x_rot, sobel_y_rot


class PolarityFieldSensor(nn.Module):
    """
    Senses alignment with the polarity field.
    
    Used for anterior-posterior and dorsal-ventral axis sensing.
    """
    
    def __init__(self, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.to(device)
    
    def forward(
        self,
        polarity: torch.Tensor,
        position: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute polarity field alignment and divergence.
        
        Args:
            polarity: [batch, height, width, 2] polarity vectors
            position: Optional position grid for gradient computation
            
        Returns:
            Polarity features: [batch, height, width, features]
        """
        # Polarity magnitude
        magnitude = torch.norm(polarity, dim=-1, keepdim=True)
        
        # Polarity angle
        angle = torch.atan2(polarity[..., 1:2], polarity[..., 0:1])
        
        # Divergence (for detecting sources/sinks)
        # ∇ · P = ∂Px/∂x + ∂Py/∂y
        px = polarity[..., 0].unsqueeze(1)
        py = polarity[..., 1].unsqueeze(1)
        
        sobel_x = torch.tensor([
            [-1, 0, 1], [-2, 0, 2], [-1, 0, 1]
        ], dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0) / 8
        
        sobel_y = sobel_x.permute(0, 1, 3, 2)
        
        dpx_dx = F.conv2d(px, sobel_x, padding=1)
        dpy_dy = F.conv2d(py, sobel_y, padding=1)
        divergence = dpx_dx + dpy_dy
        
        return torch.cat([
            magnitude,
            angle,
            divergence.permute(0, 2, 3, 1)
        ], dim=-1)
