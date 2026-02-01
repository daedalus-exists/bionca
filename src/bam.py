"""
Bioelectric Attention Module (BAM)

Long-range bioelectric field perception via sparse attention.
Enables cells to sense distant bioelectric signals beyond the 3×3 local neighborhood.

Key biological insight: Bioelectric signals propagate through gap junction networks,
but cells should also be able to sense distant cells with similar Vm_target
(same developmental program) even without direct physical connection.

Author: Daedalus
Date: February 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class BioelectricAttentionModule(nn.Module):
    """
    Long-range bioelectric field perception via sparse attention.
    
    Unlike full attention (O(N²)), BAM uses windowed attention where each cell
    attends only to cells within a spatial field_range. This makes it tractable
    for typical NCA grid sizes while still enabling long-range sensing.
    
    Attention is modulated by:
    1. Spatial distance (learned kernel, nearby cells attend more)
    2. Vm_target similarity (cells with same "developmental program" attend more)
    3. Gap junction connectivity (connected cells attend more)
    
    Args:
        state_dim: Number of channels in the state vector (default 32 for v2)
        hidden_dim: Internal dimension for Q/K/V projections
        num_heads: Number of attention heads
        field_range: Spatial range for attention window (cells attend ±field_range)
        output_dim: Number of output context channels
        vm_idx: Index of Vm channel in state
        vm_target_idx: Index of Vm_target channel in state
        gap_idx: Index of gap junction channel in state
    """
    
    def __init__(
        self,
        state_dim: int = 32,
        hidden_dim: int = 32,
        num_heads: int = 4,
        field_range: int = 8,
        output_dim: int = 8,
        vm_idx: int = 4,
        vm_target_idx: int = 5,
        gap_idx: int = 6,
        device: str = "cpu"
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.field_range = field_range
        self.output_dim = output_dim
        self.vm_idx = vm_idx
        self.vm_target_idx = vm_target_idx
        self.gap_idx = gap_idx
        self.device = device
        
        assert hidden_dim % num_heads == 0, \
            f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
        
        self.head_dim = hidden_dim // num_heads
        self.window_size = 2 * field_range + 1
        
        # Query projection: "What bioelectric context do I need?"
        self.query_proj = nn.Conv2d(state_dim, hidden_dim, kernel_size=1)
        
        # Key projection: "What bioelectric state am I broadcasting?"
        self.key_proj = nn.Conv2d(state_dim, hidden_dim, kernel_size=1)
        
        # Value projection: "What information should I share?"
        self.value_proj = nn.Conv2d(state_dim, hidden_dim, kernel_size=1)
        
        # Learned spatial distance kernel
        # Encodes prior about how attention falls off with distance
        # Shape: [num_heads, window_size, window_size]
        self.distance_kernel = nn.Parameter(
            self._init_distance_kernel()
        )
        
        # Vm_target similarity weight (learnable)
        self.vm_target_scale = nn.Parameter(torch.tensor(2.0))
        
        # Gap junction connectivity weight
        self.gap_scale = nn.Parameter(torch.tensor(1.0))
        
        # Output projection
        self.out_proj = nn.Conv2d(hidden_dim, output_dim, kernel_size=1)
        
        # Scale for attention scores (standard transformer scaling)
        self.scale = self.head_dim ** -0.5
        
        self.to(device)
    
    def _init_distance_kernel(self) -> torch.Tensor:
        """
        Initialize the distance kernel with a Gaussian-like falloff.
        
        Cells closer together should naturally attend more strongly.
        This provides a good prior that the model can learn to modify.
        """
        ws = self.window_size
        center = self.field_range
        
        # Create coordinate grids
        y_coords = torch.arange(ws).float() - center
        x_coords = torch.arange(ws).float() - center
        y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # Distance from center
        distances = torch.sqrt(x_grid ** 2 + y_grid ** 2)
        
        # Gaussian falloff (sigma = field_range / 2)
        sigma = self.field_range / 2
        kernel = torch.exp(-distances ** 2 / (2 * sigma ** 2))
        
        # Normalize and log (since we'll add in log-space before softmax)
        kernel = torch.log(kernel + 1e-8)
        
        # Expand for num_heads (each head gets slightly different init)
        kernels = kernel.unsqueeze(0).expand(self.num_heads, -1, -1).clone()
        
        # Add small random variation per head
        kernels = kernels + torch.randn_like(kernels) * 0.1
        
        return kernels
    
    def forward(
        self,
        state: torch.Tensor,
        return_attention: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute long-range bioelectric context for each cell.
        
        Args:
            state: State grid [batch, channels, height, width] or 
                   [batch, height, width, channels]
            return_attention: If True, also return attention weights
            
        Returns:
            Context tensor [batch, output_dim, height, width]
            (optional) Attention weights [batch, num_heads, height, width, window_size, window_size]
        """
        # Handle both BCHW and BHWC formats
        if state.dim() == 4 and state.shape[1] != self.state_dim:
            # Likely BHWC format, convert to BCHW
            state = state.permute(0, 3, 1, 2)
        
        B, C, H, W = state.shape
        
        # Extract bioelectric channels
        Vm = state[:, self.vm_idx:self.vm_idx+1]           # [B, 1, H, W]
        Vm_target = state[:, self.vm_target_idx:self.vm_target_idx+1]  # [B, 1, H, W]
        Gap = state[:, self.gap_idx:self.gap_idx+1]        # [B, 1, H, W]
        
        # Project to Q, K, V
        Q = self.query_proj(state)  # [B, hidden_dim, H, W]
        K = self.key_proj(state)    # [B, hidden_dim, H, W]
        V = self.value_proj(state)  # [B, hidden_dim, H, W]
        
        # Compute sparse bioelectric attention
        context, attn_weights = self._sparse_bioelectric_attention(
            Q, K, V, Vm, Vm_target, Gap
        )
        
        # Project to output
        output = self.out_proj(context)
        
        if return_attention:
            return output, attn_weights
        return output
    
    def _sparse_bioelectric_attention(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        Vm: torch.Tensor,
        Vm_target: torch.Tensor,
        Gap: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute sparse attention weighted by bioelectric factors.
        
        Uses unfold to create local windows, making this O(N * W²) where
        W is the window size, rather than O(N²) for full attention.
        
        Args:
            Q, K, V: Query, Key, Value tensors [B, hidden_dim, H, W]
            Vm: Membrane potential [B, 1, H, W]
            Vm_target: Target membrane potential [B, 1, H, W]
            Gap: Gap junction conductance [B, 1, H, W]
            
        Returns:
            context: Attended features [B, hidden_dim, H, W]
            attn_weights: Attention weights [B, num_heads, H, W, ws, ws]
        """
        B, C, H, W = Q.shape
        ws = self.window_size
        fr = self.field_range
        
        # Pad tensors BEFORE reshaping for multi-head (F.pad doesn't support 5D with replicate)
        K_pad = F.pad(K, [fr, fr, fr, fr], mode='replicate')  # [B, hidden_dim, H+2*fr, W+2*fr]
        V_pad = F.pad(V, [fr, fr, fr, fr], mode='replicate')
        Vm_target_pad = F.pad(Vm_target, [fr, fr, fr, fr], mode='replicate')
        Gap_pad = F.pad(Gap, [fr, fr, fr, fr], mode='replicate')
        
        # Reshape for multi-head attention
        # [B, hidden_dim, H, W] -> [B, num_heads, head_dim, H, W]
        Q = Q.view(B, self.num_heads, self.head_dim, H, W)
        
        # [B, hidden_dim, H+2*fr, W+2*fr] -> [B, num_heads, head_dim, H+2*fr, W+2*fr]
        K_pad = K_pad.view(B, self.num_heads, self.head_dim, H + 2*fr, W + 2*fr)
        V_pad = V_pad.view(B, self.num_heads, self.head_dim, H + 2*fr, W + 2*fr)
        
        # Unfold to get local windows
        # K_pad: [B, num_heads, head_dim, H+2*fr, W+2*fr]
        # After unfold: [B, num_heads, head_dim, H, W, ws, ws]
        K_windows = K_pad.unfold(3, ws, 1).unfold(4, ws, 1)
        V_windows = V_pad.unfold(3, ws, 1).unfold(4, ws, 1)
        Vm_target_windows = Vm_target_pad.unfold(2, ws, 1).unfold(3, ws, 1)  # [B, 1, H, W, ws, ws]
        Gap_windows = Gap_pad.unfold(2, ws, 1).unfold(3, ws, 1)              # [B, 1, H, W, ws, ws]
        
        # Compute raw attention scores
        # Q: [B, num_heads, head_dim, H, W] -> [B, num_heads, head_dim, H, W, 1, 1]
        Q_expanded = Q.unsqueeze(-1).unsqueeze(-1)
        
        # Dot product attention: sum over head_dim
        # [B, num_heads, head_dim, H, W, 1, 1] * [B, num_heads, head_dim, H, W, ws, ws]
        # -> [B, num_heads, H, W, ws, ws]
        attn_scores = (Q_expanded * K_windows).sum(dim=2) * self.scale
        
        # Add bioelectric biases
        
        # 1. Spatial distance bias (learned kernel)
        # distance_kernel: [num_heads, ws, ws] -> [1, num_heads, 1, 1, ws, ws]
        distance_bias = self.distance_kernel.view(1, self.num_heads, 1, 1, ws, ws)
        attn_scores = attn_scores + distance_bias
        
        # 2. Vm_target similarity bias
        # Cells with similar Vm_target (same developmental program) attend more
        # Vm_target: [B, 1, H, W] -> [B, 1, H, W, 1, 1]
        Vm_target_center = Vm_target.unsqueeze(-1).unsqueeze(-1)
        # Vm_target_windows: [B, 1, H, W, ws, ws]
        vm_target_similarity = -torch.abs(Vm_target_center - Vm_target_windows) * self.vm_target_scale
        # Expand for all heads: [B, 1, H, W, ws, ws] -> [B, num_heads, H, W, ws, ws]
        attn_scores = attn_scores + vm_target_similarity.expand(-1, self.num_heads, -1, -1, -1, -1)
        
        # 3. Gap junction connectivity mask
        # Only attend strongly through connected cells (gap > threshold)
        # This implements the biological constraint that bioelectric signals
        # propagate primarily through gap junction networks
        gap_mask = (Gap_windows > 0.1).float()  # [B, 1, H, W, ws, ws]
        gap_bonus = gap_mask * self.gap_scale   # Bonus for connected cells
        attn_scores = attn_scores + gap_bonus.expand(-1, self.num_heads, -1, -1, -1, -1)
        
        # Softmax over window dimensions
        attn_shape = attn_scores.shape
        attn_flat = attn_scores.view(B, self.num_heads, H, W, -1)  # [B, heads, H, W, ws*ws]
        attn_weights = F.softmax(attn_flat, dim=-1)
        attn_weights = attn_weights.view(attn_shape)  # [B, heads, H, W, ws, ws]
        
        # Apply attention to values
        # V_windows: [B, num_heads, head_dim, H, W, ws, ws]
        # attn_weights: [B, num_heads, H, W, ws, ws] -> [B, num_heads, 1, H, W, ws, ws]
        attn_expanded = attn_weights.unsqueeze(2)
        weighted_values = attn_expanded * V_windows
        
        # Sum over window to get context
        # [B, num_heads, head_dim, H, W, ws, ws] -> [B, num_heads, head_dim, H, W]
        context = weighted_values.sum(dim=(-2, -1))
        
        # Reshape back to [B, hidden_dim, H, W]
        context = context.view(B, self.hidden_dim, H, W)
        
        return context, attn_weights
    
    def get_attention_map(
        self,
        state: torch.Tensor,
        position: Tuple[int, int]
    ) -> torch.Tensor:
        """
        Get the attention weights for a specific cell position.
        
        Useful for visualization and interpretability.
        
        Args:
            state: State grid [B, C, H, W]
            position: (y, x) position of the cell to query
            
        Returns:
            Attention map [B, num_heads, H, W] showing how strongly
            other cells influence the queried cell
        """
        _, attn_weights = self.forward(state, return_attention=True)
        # attn_weights: [B, num_heads, H, W, ws, ws]
        
        y, x = position
        B, num_heads, H, W, ws, _ = attn_weights.shape
        
        # Create full attention map
        attention_map = torch.zeros(B, num_heads, H, W, device=state.device)
        
        # Get the attention weights for the queried position
        local_attn = attn_weights[:, :, y, x]  # [B, num_heads, ws, ws]
        
        # Map local window coordinates to global coordinates
        fr = self.field_range
        for dy in range(ws):
            for dx in range(ws):
                gy = y - fr + dy  # Global y
                gx = x - fr + dx  # Global x
                if 0 <= gy < H and 0 <= gx < W:
                    attention_map[:, :, gy, gx] = local_attn[:, :, dy, dx]
        
        return attention_map


class LearnableBioelectricPerception(nn.Module):
    """
    Enhanced perception module that combines local (3×3) and long-range (BAM) sensing.
    
    This is the v2 perception module that integrates:
    1. Standard local perception (gradients, identity)
    2. BAM for long-range bioelectric context
    
    Can be used as a drop-in replacement for BioelectricPerception with
    added long-range sensing capabilities.
    """
    
    def __init__(
        self,
        state_dim: int = 32,
        hidden_dim: int = 32,
        num_heads: int = 4,
        field_range: int = 8,
        include_gradients: bool = True,
        learnable_kernels: bool = True,
        device: str = "cpu"
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.include_gradients = include_gradients
        self.learnable_kernels = learnable_kernels
        self.device = device
        
        # BAM for long-range sensing
        self.bam = BioelectricAttentionModule(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            field_range=field_range,
            output_dim=8,
            device=device
        )
        
        # Local perception kernels
        if learnable_kernels:
            # Learnable gradient kernels (initialized to Sobel-like)
            self.grad_x_kernel = nn.Parameter(torch.tensor([
                [-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1]
            ], dtype=torch.float32) / 8)
            
            self.grad_y_kernel = nn.Parameter(torch.tensor([
                [-1, -2, -1],
                [0, 0, 0],
                [1, 2, 1]
            ], dtype=torch.float32) / 8)
        else:
            self.register_buffer("grad_x_kernel", torch.tensor([
                [-1, 0, 1],
                [-2, 0, 2],
                [-1, 0, 1]
            ], dtype=torch.float32) / 8)
            
            self.register_buffer("grad_y_kernel", torch.tensor([
                [-1, -2, -1],
                [0, 0, 0],
                [1, 2, 1]
            ], dtype=torch.float32) / 8)
        
        # Compute output size
        self.output_dim = self._compute_output_dim()
        
        self.to(device)
    
    def _compute_output_dim(self) -> int:
        """Compute total perception output dimension."""
        dim = self.state_dim  # Identity
        if self.include_gradients:
            dim += self.state_dim * 2  # Gradients x and y
        dim += 8  # BAM output
        return dim
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Compute combined local and long-range perception.
        
        Args:
            state: State grid [B, H, W, C] or [B, C, H, W]
            
        Returns:
            Perception tensor [B, output_dim, H, W]
        """
        # Ensure BCHW format
        if state.dim() == 4 and state.shape[-1] == self.state_dim:
            state = state.permute(0, 3, 1, 2)
        
        B, C, H, W = state.shape
        
        perception_parts = []
        
        # 1. Identity (cell's own state)
        perception_parts.append(state)
        
        # 2. Local gradients
        if self.include_gradients:
            kernel_x = self.grad_x_kernel.view(1, 1, 3, 3).expand(C, 1, 3, 3)
            kernel_y = self.grad_y_kernel.view(1, 1, 3, 3).expand(C, 1, 3, 3)
            
            grad_x = F.conv2d(state, kernel_x, padding=1, groups=C)
            grad_y = F.conv2d(state, kernel_y, padding=1, groups=C)
            
            perception_parts.extend([grad_x, grad_y])
        
        # 3. Long-range bioelectric context from BAM
        bam_context = self.bam(state)
        perception_parts.append(bam_context)
        
        return torch.cat(perception_parts, dim=1)
