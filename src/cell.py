"""
BioNCA Cell State and Update Rule

Extends standard NCA with bioelectric channels:
- Membrane potential (Vm)
- Gap junction conductance
- Polarity vectors
- Proliferation state
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class BioNCAChannels:
    """Channel indices for the BioNCA state vector."""
    # Visual channels (standard NCA)
    R: int = 0
    G: int = 1
    B: int = 2
    ALPHA: int = 3
    
    # Bioelectric channels
    VM: int = 4           # Membrane potential (-1 to 0, normalized from -70mV to -10mV)
    VM_TARGET: int = 5    # Target membrane potential (pattern memory)
    GAP: int = 6          # Gap junction conductance (0 to 1)
    POLARITY_X: int = 7   # Anterior-posterior polarity (-1 to 1)
    POLARITY_Y: int = 8   # Dorsal-ventral polarity (-1 to 1)
    PROLIFERATIVE: int = 9  # Proliferation signal (0 to 1)
    
    # Hidden channels start at 10
    HIDDEN_START: int = 10
    
    # Total channels
    TOTAL: int = 24


class BioNCAState:
    """
    Manages the state grid for a BioNCA simulation.
    
    State shape: [batch, height, width, channels]
    """
    
    def __init__(
        self,
        height: int = 64,
        width: int = 64,
        batch_size: int = 1,
        device: str = "cpu"
    ):
        self.height = height
        self.width = width
        self.batch_size = batch_size
        self.device = device
        self.channels = BioNCAChannels()
        
        # Initialize state grid
        self.grid = torch.zeros(
            batch_size, height, width, self.channels.TOTAL,
            device=device
        )
    
    def seed(self, x: Optional[int] = None, y: Optional[int] = None):
        """Initialize with a single seed cell at the center."""
        if x is None:
            x = self.width // 2
        if y is None:
            y = self.height // 2
        
        # Reset grid
        self.grid.zero_()
        
        # Set seed cell
        self.grid[:, y, x, self.channels.ALPHA] = 1.0
        self.grid[:, y, x, self.channels.VM] = -0.5  # Intermediate Vm
        self.grid[:, y, x, self.channels.GAP] = 1.0  # High gap junction
        self.grid[:, y, x, self.channels.PROLIFERATIVE] = 1.0  # Growing
        self.grid[:, y, x, self.channels.HIDDEN_START:] = 1.0  # Hidden state
        
        return self
    
    def get_rgb(self) -> torch.Tensor:
        """Get RGB channels."""
        return self.grid[..., :3]
    
    def get_rgba(self) -> torch.Tensor:
        """Get RGBA channels."""
        return self.grid[..., :4]
    
    def get_vm(self) -> torch.Tensor:
        """Get membrane potential."""
        return self.grid[..., self.channels.VM]
    
    def get_gap(self) -> torch.Tensor:
        """Get gap junction conductance."""
        return self.grid[..., self.channels.GAP]
    
    def get_polarity(self) -> torch.Tensor:
        """Get polarity vector [x, y]."""
        return self.grid[..., self.channels.POLARITY_X:self.channels.POLARITY_Y+1]
    
    def get_alive_mask(self, threshold: float = 0.1) -> torch.Tensor:
        """Get mask of alive cells (alpha > threshold)."""
        alpha = self.grid[..., self.channels.ALPHA]
        # Max pool to include neighbors of alive cells
        alpha_nhbd = F.max_pool2d(
            alpha.permute(0, 3, 1, 2) if alpha.dim() == 4 else alpha.unsqueeze(1),
            kernel_size=3, stride=1, padding=1
        )
        if alpha.dim() == 4:
            alpha_nhbd = alpha_nhbd.permute(0, 2, 3, 1)
        else:
            alpha_nhbd = alpha_nhbd.squeeze(1)
        return alpha_nhbd > threshold
    
    def apply_alive_mask(self):
        """Zero out dead cells."""
        mask = self.get_alive_mask().unsqueeze(-1).float()
        # Create new tensor to avoid in-place modification
        self.grid = self.grid.clone() * mask
        return self
    
    def damage(self, mask: torch.Tensor):
        """Apply damage by zeroing out cells in mask."""
        self.grid = self.grid * (1 - mask.unsqueeze(-1).float())
        return self
    
    def clone(self) -> "BioNCAState":
        """Create a deep copy."""
        new_state = BioNCAState(
            self.height, self.width, self.batch_size, self.device
        )
        new_state.grid = self.grid.clone()
        return new_state


class BioNCACell(nn.Module):
    """
    The BioNCA update rule.
    
    Combines a learned neural network with bioelectric constraints:
    1. Perception of local gradients and bioelectric state
    2. Neural network processing
    3. Bioelectric constraint enforcement
    4. Stochastic update
    """
    
    def __init__(
        self,
        n_channels: int = 24,
        hidden_size: int = 128,
        fire_rate: float = 0.5,
        device: str = "cpu"
    ):
        super().__init__()
        
        self.n_channels = n_channels
        self.hidden_size = hidden_size
        self.fire_rate = fire_rate
        self.device = device
        self.channels = BioNCAChannels()
        
        # Perception produces: state + grad_x + grad_y + Vm_laplacian + gap_avg
        # = 24 + 24 + 24 + 1 + 1 = 74
        perception_size = n_channels * 3 + 2
        
        # Update rule network
        self.fc1 = nn.Linear(perception_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, n_channels)
        
        # Initialize last layer to zero for "do-nothing" initial behavior
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        
        # Bioelectric parameters
        self.tau_vm = nn.Parameter(torch.tensor(0.1))  # Vm relaxation rate
        self.vm_threshold = nn.Parameter(torch.tensor(-0.3))  # Proliferation threshold
        
        # Sobel filters for gradient computation
        self.register_buffer("sobel_x", torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 8)
        
        self.register_buffer("sobel_y", torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0) / 8)
        
        self.register_buffer("laplacian", torch.tensor([
            [0, 1, 0],
            [1, -4, 1],
            [0, 1, 0]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0))
        
        self.to(device)
    
    def perceive(self, state_grid: torch.Tensor) -> torch.Tensor:
        """
        Compute perception vector for each cell.
        
        Includes:
        - Cell's own state
        - Gradients in x and y
        - Vm Laplacian (for detecting voltage boundaries)
        - Gap junction weighted neighbor average
        """
        # state_grid: [batch, height, width, channels]
        # Permute to [batch, channels, height, width] for conv
        x = state_grid.permute(0, 3, 1, 2)
        
        # Compute gradients for all channels
        grad_x = F.conv2d(x, self.sobel_x.expand(self.n_channels, 1, 3, 3),
                         padding=1, groups=self.n_channels)
        grad_y = F.conv2d(x, self.sobel_y.expand(self.n_channels, 1, 3, 3),
                         padding=1, groups=self.n_channels)
        
        # Vm Laplacian
        vm = x[:, self.channels.VM:self.channels.VM+1]
        vm_laplacian = F.conv2d(vm, self.laplacian, padding=1)
        
        # Gap junction weighted average of Vm
        gap = x[:, self.channels.GAP:self.channels.GAP+1]
        neighbor_kernel = torch.tensor([
            [0, 1, 0],
            [1, 0, 1],
            [0, 1, 0]
        ], dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0) / 4
        gap_avg = F.conv2d(vm * gap, neighbor_kernel, padding=1)
        
        # Concatenate all perception channels
        perception = torch.cat([x, grad_x, grad_y, vm_laplacian, gap_avg], dim=1)
        
        # Permute back to [batch, height, width, channels]
        return perception.permute(0, 2, 3, 1)
    
    def update_rule(self, perception: torch.Tensor) -> torch.Tensor:
        """Apply the learned update rule."""
        # perception: [batch, height, width, perception_channels]
        x = F.relu(self.fc1(perception))
        ds = self.fc2(x)
        return ds
    
    def apply_bioelectric_constraints(
        self,
        ds: torch.Tensor,
        state: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply bioelectric constraints to the update.
        
        Constraints:
        1. Vm drifts toward Vm_target
        2. Proliferative state depends on Vm
        3. Gap junction affects neighbor coupling
        """
        # Get current bioelectric state
        vm = state[..., self.channels.VM]
        vm_target = state[..., self.channels.VM_TARGET]
        
        # 1. Vm dynamics: drift toward target
        # ds_Vm = -tau * (Vm - Vm_target)
        vm_drift = -self.tau_vm * (vm - vm_target)
        
        # Add learned component (allows deviation from simple dynamics)
        ds_vm = ds[..., self.channels.VM] + vm_drift
        
        # 2. Proliferative state: sigmoid of (Vm - threshold)
        # Depolarized (higher Vm) -> more proliferative
        proliferative = torch.sigmoid((vm - self.vm_threshold) * 10)
        ds_proliferative = proliferative - state[..., self.channels.PROLIFERATIVE]
        
        # Apply constraints
        ds = ds.clone()
        ds[..., self.channels.VM] = ds_vm
        ds[..., self.channels.PROLIFERATIVE] = ds_proliferative * 0.1
        
        return ds
    
    def stochastic_update(self, ds: torch.Tensor) -> torch.Tensor:
        """Apply stochastic cell update (dropout on updates)."""
        if self.training:
            mask = (torch.rand(ds.shape[:-1], device=self.device) < self.fire_rate)
            mask = mask.unsqueeze(-1).float()
            return ds * mask
        return ds
    
    def forward(
        self,
        state: BioNCAState,
        apply_alive_mask: bool = True
    ) -> BioNCAState:
        """
        Run one update step.
        
        Args:
            state: Current BioNCA state
            apply_alive_mask: Whether to zero out dead cells
            
        Returns:
            Updated state
        """
        # Clone grid early to avoid in-place issues
        grid = state.grid.clone()
        
        # Perceive
        perception = self.perceive(grid)
        
        # Update rule
        ds = self.update_rule(perception)
        
        # Apply bioelectric constraints
        ds = self.apply_bioelectric_constraints(ds, grid)
        
        # Stochastic update
        ds = self.stochastic_update(ds)
        
        # Apply update (create new tensor, not in-place)
        new_grid = grid + ds
        
        # Clamp values (create new tensor for each)
        rgba = torch.clamp(new_grid[..., :4], 0, 1)
        vm = torch.clamp(new_grid[..., self.channels.VM:self.channels.VM+1], -1, 0)
        gap = torch.clamp(new_grid[..., self.channels.GAP:self.channels.GAP+1], 0, 1)
        prolif = torch.clamp(new_grid[..., self.channels.PROLIFERATIVE:self.channels.PROLIFERATIVE+1], 0, 1)
        
        # Reconstruct grid
        new_grid = torch.cat([
            rgba,
            vm,
            new_grid[..., self.channels.VM_TARGET:self.channels.VM_TARGET+1],
            gap,
            new_grid[..., self.channels.POLARITY_X:self.channels.POLARITY_Y+1],
            prolif,
            new_grid[..., self.channels.HIDDEN_START:]
        ], dim=-1)
        
        # Create new state
        new_state = BioNCAState(
            state.height, state.width, state.batch_size, state.device
        )
        new_state.grid = new_grid
        
        # Apply alive mask
        if apply_alive_mask:
            new_state.apply_alive_mask()
        
        return new_state
