"""
BioNCA v2: Unified Architecture

Combines all v2 components into a single cohesive model:
- BAM (Bioelectric Attention Module): Long-range bioelectric perception
- DPM (Dynamic Precision Modulation): Confidence-weighted communication
- Curriculum: Progressive morphogenetic training

The BioNCAv2 class provides a unified interface for training and inference,
handling the complex interactions between components automatically.

Architecture overview:
    Input State (32 channels)
         │
         ├─► LearnableBioelectricPerception (BAM)
         │         │
         │         └─► Long-range bioelectric context (8 channels)
         │
         ├─► DPM
         │    │
         │    ├─► Confidence (3 channels)
         │    └─► Trust-modulated gap current
         │
         └─► Local perception (state + gradients)
                   │
                   ▼
         Combined perception (state_dim * 3 + 8 + 3 + 1 = 108)
                   │
                   ▼
              Update Network
                   │
                   ▼
         Bioelectric constraints
                   │
                   ▼
            Updated State

Author: Daedalus
Date: February 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass

# Handle both package and direct imports
try:
    from .bam import BioelectricAttentionModule, LearnableBioelectricPerception
    from .dpm import DynamicPrecisionModulation, TrustModulatedGapJunction, ConfidenceChannel
    from .curriculum import (
        CurriculumTrainer,
        CurriculumStage,
        DEFAULT_CURRICULUM,
        TargetGenerator,
        LossWeights,
    )
except ImportError:
    from bam import BioelectricAttentionModule, LearnableBioelectricPerception
    from dpm import DynamicPrecisionModulation, TrustModulatedGapJunction, ConfidenceChannel
    from curriculum import (
        CurriculumTrainer,
        CurriculumStage,
        DEFAULT_CURRICULUM,
        TargetGenerator,
        LossWeights,
    )


@dataclass
class BioNCAv2Channels:
    """
    Channel indices for BioNCA v2 state vector.
    
    Extended from v1 to include confidence channels and additional
    hidden state for the more complex architecture.
    """
    # Visual channels (standard NCA)
    R: int = 0
    G: int = 1
    B: int = 2
    ALPHA: int = 3
    
    # Bioelectric channels
    VM: int = 4           # Membrane potential
    VM_TARGET: int = 5    # Target membrane potential
    GAP: int = 6          # Gap junction conductance
    POLARITY_X: int = 7   # Anterior-posterior polarity
    POLARITY_Y: int = 8   # Dorsal-ventral polarity
    PROLIFERATIVE: int = 9  # Proliferation signal
    
    # Hidden channels
    HIDDEN_START: int = 10
    HIDDEN_END: int = 28
    
    # Confidence channels (DPM)
    CONFIDENCE_START: int = 28
    CONFIDENCE_END: int = 31  # position, signal, state
    
    # Additional hidden for v2
    HIDDEN2_START: int = 31
    
    # Total channels
    TOTAL: int = 32


class BioNCAv2State:
    """
    State container for BioNCA v2.
    
    Similar to BioNCAState but with extended channels and confidence tracking.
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
        self.channels = BioNCAv2Channels()
        
        # State grid [B, H, W, C]
        self.grid = torch.zeros(
            batch_size, height, width, self.channels.TOTAL,
            device=device
        )
        
        # Separate confidence tensor for DPM (maintained across steps)
        self._confidence: Optional[torch.Tensor] = None
        
        # Previous state for DPM stability calculation
        self._prev_grid: Optional[torch.Tensor] = None
    
    @property
    def confidence(self) -> Optional[torch.Tensor]:
        """Get confidence tensor [B, 3, H, W]."""
        return self._confidence
    
    @confidence.setter
    def confidence(self, value: torch.Tensor):
        """Set confidence tensor."""
        self._confidence = value
    
    def seed(self, x: Optional[int] = None, y: Optional[int] = None) -> "BioNCAv2State":
        """Initialize with a single seed cell at the center."""
        if x is None:
            x = self.width // 2
        if y is None:
            y = self.height // 2
        
        # Reset grid
        self.grid.zero_()
        
        ch = self.channels
        
        # Set seed cell
        self.grid[:, y, x, ch.ALPHA] = 1.0
        self.grid[:, y, x, ch.VM] = -0.5  # Intermediate Vm
        self.grid[:, y, x, ch.VM_TARGET] = -0.5
        self.grid[:, y, x, ch.GAP] = 1.0  # High gap junction
        self.grid[:, y, x, ch.PROLIFERATIVE] = 1.0  # Growing
        self.grid[:, y, x, ch.HIDDEN_START:ch.HIDDEN_END] = 0.5  # Hidden state
        
        # Initialize confidence to medium
        self.grid[:, y, x, ch.CONFIDENCE_START:ch.CONFIDENCE_END] = 0.5
        
        # Reset tracking
        self._confidence = None
        self._prev_grid = None
        
        return self
    
    def get_rgba(self) -> torch.Tensor:
        """Get RGBA channels [B, H, W, 4]."""
        return self.grid[..., :4]
    
    def get_vm(self) -> torch.Tensor:
        """Get membrane potential [B, H, W]."""
        return self.grid[..., self.channels.VM]
    
    def get_gap(self) -> torch.Tensor:
        """Get gap junction conductance [B, H, W]."""
        return self.grid[..., self.channels.GAP]
    
    def get_confidence_channels(self) -> torch.Tensor:
        """Get confidence from state grid [B, H, W, 3]."""
        ch = self.channels
        return self.grid[..., ch.CONFIDENCE_START:ch.CONFIDENCE_END]
    
    def get_alive_mask(self, threshold: float = 0.1) -> torch.Tensor:
        """Get mask of alive cells (alpha > threshold in neighborhood)."""
        alpha = self.grid[..., self.channels.ALPHA]
        # [B, H, W] -> [B, 1, H, W]
        alpha_bchw = alpha.unsqueeze(1)
        
        # Max pool to include neighbors
        alpha_nhbd = F.max_pool2d(alpha_bchw, kernel_size=3, stride=1, padding=1)
        
        return alpha_nhbd.squeeze(1) > threshold  # [B, H, W]
    
    def apply_alive_mask(self) -> "BioNCAv2State":
        """Zero out dead cells."""
        mask = self.get_alive_mask().unsqueeze(-1).float()  # [B, H, W, 1]
        self.grid = self.grid * mask
        return self
    
    def to_bchw(self) -> torch.Tensor:
        """Convert grid to BCHW format for conv operations."""
        return self.grid.permute(0, 3, 1, 2)
    
    def clone(self) -> "BioNCAv2State":
        """Create a deep copy."""
        new_state = BioNCAv2State(
            self.height, self.width, self.batch_size, self.device
        )
        new_state.grid = self.grid.clone()
        if self._confidence is not None:
            new_state._confidence = self._confidence.clone()
        if self._prev_grid is not None:
            new_state._prev_grid = self._prev_grid.clone()
        return new_state
    
    @classmethod
    def from_tensor(
        cls,
        tensor: torch.Tensor,
        device: str = "cpu"
    ) -> "BioNCAv2State":
        """Create state from tensor [B, H, W, C] or [B, C, H, W]."""
        if tensor.dim() != 4:
            raise ValueError(f"Expected 4D tensor, got {tensor.dim()}D")
        
        # Detect format
        if tensor.shape[-1] == BioNCAv2Channels.TOTAL:
            # BHWC format
            b, h, w, c = tensor.shape
        elif tensor.shape[1] == BioNCAv2Channels.TOTAL:
            # BCHW format, convert
            tensor = tensor.permute(0, 2, 3, 1)
            b, h, w, c = tensor.shape
        else:
            raise ValueError(f"Cannot determine tensor format: {tensor.shape}")
        
        state = cls(h, w, b, device)
        state.grid = tensor.to(device)
        return state


class BioNCAv2(nn.Module):
    """
    BioNCA Version 2: Unified architecture combining BAM, DPM, and curriculum training.
    
    This model extends the basic BioNCA cell with:
    1. Long-range bioelectric perception via attention (BAM)
    2. Confidence-weighted neighbor communication (DPM)
    3. Progressive curriculum training support
    
    The model can be used in three modes:
    - Standard: Forward pass with all v2 features
    - Legacy: Compatible with v1 interface (32 channels, BHWC)
    - Curriculum: Integrated with CurriculumTrainer for staged training
    
    Args:
        n_channels: Number of state channels (default 32)
        hidden_size: Size of update network hidden layer
        fire_rate: Probability of cell update per step (stochastic)
        use_bam: Enable Bioelectric Attention Module
        use_dpm: Enable Dynamic Precision Modulation
        bam_field_range: Attention range for BAM (cells attend ±range)
        bam_num_heads: Number of attention heads
        dpm_hidden_dim: Hidden dimension for DPM networks
        device: Torch device
    """
    
    def __init__(
        self,
        n_channels: int = 32,
        hidden_size: int = 128,
        fire_rate: float = 0.5,
        use_bam: bool = True,
        use_dpm: bool = True,
        bam_field_range: int = 8,
        bam_num_heads: int = 4,
        dpm_hidden_dim: int = 32,
        device: str = "cpu"
    ):
        super().__init__()
        
        self.n_channels = n_channels
        self.hidden_size = hidden_size
        self.fire_rate = fire_rate
        self.use_bam = use_bam
        self.use_dpm = use_dpm
        self.device = device
        self.channels = BioNCAv2Channels()
        
        # Perception module (with optional BAM)
        if use_bam:
            self.perception = LearnableBioelectricPerception(
                state_dim=n_channels,
                hidden_dim=32,
                num_heads=bam_num_heads,
                field_range=bam_field_range,
                include_gradients=True,
                learnable_kernels=True,
                device=device
            )
            perception_dim = self.perception.output_dim
        else:
            # Simple perception: state + gradients
            perception_dim = n_channels * 3  # state + grad_x + grad_y
            self.perception = None
        
        # DPM module (confidence-weighted communication)
        if use_dpm:
            self.dpm = DynamicPrecisionModulation(
                state_dim=n_channels,
                hidden_dim=dpm_hidden_dim,
                confidence_indices=(
                    self.channels.CONFIDENCE_START,
                    self.channels.CONFIDENCE_END
                ),
                vm_idx=self.channels.VM,
                vm_target_idx=self.channels.VM_TARGET,
                gap_idx=self.channels.GAP,
                alpha_idx=self.channels.ALPHA,
                device=device
            )
            # Add confidence and modulated current to perception
            perception_dim += 3 + 1  # confidence (3) + current (1)
        else:
            self.dpm = None
        
        # Update network
        self.update_net = nn.Sequential(
            nn.Linear(perception_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_channels)
        )
        
        # Initialize output layer to zero (do-nothing initial behavior)
        nn.init.zeros_(self.update_net[-1].weight)
        nn.init.zeros_(self.update_net[-1].bias)
        
        # Bioelectric parameters
        self.tau_vm = nn.Parameter(torch.tensor(0.1))
        self.vm_threshold = nn.Parameter(torch.tensor(-0.3))
        
        # Gradient kernels for simple perception
        self.register_buffer("sobel_x", torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3) / 8)
        
        self.register_buffer("sobel_y", torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3) / 8)
        
        self.to(device)
    
    def perceive(
        self,
        state: torch.Tensor,
        confidence: Optional[torch.Tensor] = None,
        prev_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Compute perception vector combining local and long-range sensing.
        
        Args:
            state: State tensor [B, H, W, C]
            confidence: Previous confidence [B, 3, H, W] (for DPM)
            prev_state: Previous state [B, H, W, C] (for DPM stability)
            
        Returns:
            Tuple of (perception [B, H, W, perception_dim],
                     new_confidence [B, 3, H, W] or None,
                     modulated_current [B, 1, H, W] or None)
        """
        # Convert to BCHW for conv operations
        state_bchw = state.permute(0, 3, 1, 2)  # [B, C, H, W]
        B, C, H, W = state_bchw.shape
        
        perception_parts = []
        new_confidence = None
        modulated_current = None
        
        # 1. BAM perception (or simple gradients)
        if self.use_bam and self.perception is not None:
            bam_perception = self.perception(state_bchw)  # [B, output_dim, H, W]
            perception_parts.append(bam_perception.permute(0, 2, 3, 1))  # [B, H, W, dim]
        else:
            # Simple perception: state + gradients
            perception_parts.append(state)
            
            # Compute gradients
            grad_x = F.conv2d(
                state_bchw,
                self.sobel_x.expand(C, 1, 3, 3),
                padding=1,
                groups=C
            ).permute(0, 2, 3, 1)
            
            grad_y = F.conv2d(
                state_bchw,
                self.sobel_y.expand(C, 1, 3, 3),
                padding=1,
                groups=C
            ).permute(0, 2, 3, 1)
            
            perception_parts.extend([grad_x, grad_y])
        
        # 2. DPM (confidence and modulated current)
        if self.use_dpm and self.dpm is not None:
            prev_bchw = prev_state.permute(0, 3, 1, 2) if prev_state is not None else None
            
            new_confidence, modulated_current = self.dpm(
                state_bchw,
                prev_state=prev_bchw,
                prev_confidence=confidence
            )
            
            # Add to perception
            perception_parts.append(new_confidence.permute(0, 2, 3, 1))  # [B, H, W, 3]
            perception_parts.append(modulated_current.permute(0, 2, 3, 1))  # [B, H, W, 1]
        
        # Concatenate all perception parts
        perception = torch.cat(perception_parts, dim=-1)  # [B, H, W, total_dim]
        
        return perception, new_confidence, modulated_current
    
    def apply_bioelectric_constraints(
        self,
        ds: torch.Tensor,
        state: torch.Tensor,
        modulated_current: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Apply bioelectric constraints to the state update.
        
        Enforces:
        1. Vm drift toward Vm_target
        2. Proliferation based on Vm
        3. DPM-modulated gap junction current (if available)
        """
        ch = self.channels
        
        vm = state[..., ch.VM]
        vm_target = state[..., ch.VM_TARGET]
        
        # 1. Vm drift toward target
        vm_drift = -self.tau_vm * (vm - vm_target)
        
        # Add modulated current if available
        if modulated_current is not None:
            # modulated_current is [B, 1, H, W], convert to [B, H, W]
            vm_drift = vm_drift + modulated_current.squeeze(1).permute(0, 1, 2) * 0.1
        
        # 2. Proliferation based on Vm
        proliferative = torch.sigmoid((vm - self.vm_threshold) * 10)
        ds_proliferative = (proliferative - state[..., ch.PROLIFERATIVE]) * 0.1
        
        # Apply constraints
        ds = ds.clone()
        ds[..., ch.VM] = ds[..., ch.VM] + vm_drift
        ds[..., ch.PROLIFERATIVE] = ds_proliferative
        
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
        state: BioNCAv2State,
        apply_alive_mask: bool = True
    ) -> BioNCAv2State:
        """
        Run one update step.
        
        Args:
            state: Current BioNCAv2State
            apply_alive_mask: Whether to zero out dead cells
            
        Returns:
            Updated BioNCAv2State
        """
        ch = self.channels
        
        # Store previous state for DPM
        prev_grid = state._prev_grid
        
        # Perceive
        perception, new_confidence, modulated_current = self.perceive(
            state.grid,
            confidence=state._confidence,
            prev_state=prev_grid
        )
        
        # Update rule
        ds = self.update_net(perception)
        
        # Apply bioelectric constraints
        ds = self.apply_bioelectric_constraints(
            ds, state.grid, modulated_current
        )
        
        # Stochastic update
        ds = self.stochastic_update(ds)
        
        # Apply update
        new_grid = state.grid + ds
        
        # Clamp values
        new_grid[..., :4] = torch.clamp(new_grid[..., :4], 0, 1)  # RGBA
        new_grid[..., ch.VM] = torch.clamp(new_grid[..., ch.VM], -1, 0)
        new_grid[..., ch.GAP] = torch.clamp(new_grid[..., ch.GAP], 0, 1)
        new_grid[..., ch.PROLIFERATIVE] = torch.clamp(new_grid[..., ch.PROLIFERATIVE], 0, 1)
        
        # Update confidence in grid
        if new_confidence is not None:
            new_grid[..., ch.CONFIDENCE_START:ch.CONFIDENCE_END] = \
                new_confidence.permute(0, 2, 3, 1)
        
        # Create new state
        new_state = BioNCAv2State(
            state.height, state.width, state.batch_size, state.device
        )
        new_state.grid = new_grid
        new_state._confidence = new_confidence
        new_state._prev_grid = state.grid.clone()
        
        # Apply alive mask
        if apply_alive_mask:
            new_state.apply_alive_mask()
        
        return new_state
    
    def forward_tensor(
        self,
        state: torch.Tensor,
        confidence: Optional[torch.Tensor] = None,
        prev_state: Optional[torch.Tensor] = None,
        apply_alive_mask: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass with raw tensor interface (for curriculum training).
        
        Args:
            state: State tensor [B, H, W, C]
            confidence: Previous confidence [B, 3, H, W]
            prev_state: Previous state [B, H, W, C]
            apply_alive_mask: Whether to apply alive masking
            
        Returns:
            Tuple of (new_state [B, H, W, C], new_confidence [B, 3, H, W])
        """
        ch = self.channels
        
        # Perceive
        perception, new_confidence, modulated_current = self.perceive(
            state, confidence=confidence, prev_state=prev_state
        )
        
        # Update
        ds = self.update_net(perception)
        ds = self.apply_bioelectric_constraints(ds, state, modulated_current)
        ds = self.stochastic_update(ds)
        
        # Apply update (avoid in-place operations for gradient flow)
        new_state = state + ds
        
        # Clamp using non-in-place operations
        rgba_clamped = torch.clamp(new_state[..., :4], 0, 1)
        vm_clamped = torch.clamp(new_state[..., ch.VM:ch.VM+1], -1, 0)
        gap_clamped = torch.clamp(new_state[..., ch.GAP:ch.GAP+1], 0, 1)
        prolif_clamped = torch.clamp(new_state[..., ch.PROLIFERATIVE:ch.PROLIFERATIVE+1], 0, 1)
        
        # Reconstruct state without in-place ops
        # Collect slices between the clamped channels
        parts = [
            rgba_clamped,                                          # 0:4 (RGBA)
            vm_clamped,                                            # 4:5 (VM)
            new_state[..., ch.VM_TARGET:ch.VM_TARGET+1],           # 5:6 (VM_TARGET)
            gap_clamped,                                           # 6:7 (GAP)
            new_state[..., ch.POLARITY_X:ch.PROLIFERATIVE],        # 7:9 (POLARITY_X, POLARITY_Y)
            prolif_clamped,                                        # 9:10 (PROLIFERATIVE)
            new_state[..., ch.HIDDEN_START:ch.CONFIDENCE_START],   # 10:28 (HIDDEN)
        ]
        
        # Handle confidence channels
        if new_confidence is not None:
            conf_bhwc = new_confidence.permute(0, 2, 3, 1)  # [B, H, W, 3]
            parts.append(conf_bhwc)                         # 28:31 (CONFIDENCE)
        else:
            parts.append(new_state[..., ch.CONFIDENCE_START:ch.CONFIDENCE_END])
        
        # Add remaining hidden channels if any
        if ch.CONFIDENCE_END < ch.TOTAL:
            parts.append(new_state[..., ch.CONFIDENCE_END:])
        
        new_state = torch.cat(parts, dim=-1)
        
        # Apply alive mask
        if apply_alive_mask:
            alpha = new_state[..., ch.ALPHA]
            alpha_bchw = alpha.unsqueeze(1)
            alpha_nhbd = F.max_pool2d(alpha_bchw, kernel_size=3, stride=1, padding=1)
            alive_mask = (alpha_nhbd.squeeze(1) > 0.1).unsqueeze(-1).float()
            new_state = new_state * alive_mask
        
        return new_state, new_confidence
    
    def rollout(
        self,
        initial_state: torch.Tensor,
        n_steps: int,
        return_intermediate: bool = False
    ) -> torch.Tensor | List[torch.Tensor]:
        """
        Run multiple update steps.
        
        Args:
            initial_state: Starting state [B, H, W, C]
            n_steps: Number of steps to run
            return_intermediate: If True, return list of all states
            
        Returns:
            Final state [B, H, W, C] or list of states
        """
        state = initial_state
        confidence = None
        prev_state = None
        
        states = [state] if return_intermediate else None
        
        for _ in range(n_steps):
            new_state, confidence = self.forward_tensor(
                state, confidence=confidence, prev_state=prev_state
            )
            prev_state = state
            state = new_state
            
            if return_intermediate:
                states.append(state)
        
        return states if return_intermediate else state


class BioNCAv2Trainer:
    """
    Training orchestrator for BioNCA v2.
    
    Integrates the curriculum system with the model for progressive training.
    """
    
    def __init__(
        self,
        model: BioNCAv2,
        curriculum: Optional[List[CurriculumStage]] = None,
        device: str = "cpu",
        lr: float = 1e-3
    ):
        self.model = model
        self.device = device
        
        # Set up curriculum trainer
        self.curriculum = CurriculumTrainer(
            model=model,
            curriculum=curriculum or DEFAULT_CURRICULUM,
            n_channels=model.n_channels,
            device=device
        )
        
        # Optimizer
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
        # Loss functions
        self.mse_loss = nn.MSELoss()
    
    def compute_loss(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        weights: Dict[str, float]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute weighted loss for curriculum stage.
        
        Args:
            output: Model output [B, H, W, C]
            target: Target state [B, H, W, C]
            weights: Loss component weights
            
        Returns:
            Tuple of (total_loss, component_losses)
        """
        ch = self.model.channels
        
        losses = {}
        
        # Shape loss (RGBA matching)
        if weights.get("shape", 0) > 0:
            # Resize target to match output if needed
            if output.shape[1:3] != target.shape[1:3]:
                target_resized = F.interpolate(
                    target.permute(0, 3, 1, 2),
                    size=output.shape[1:3],
                    mode='bilinear',
                    align_corners=False
                ).permute(0, 2, 3, 1)
            else:
                target_resized = target
            
            shape_loss = self.mse_loss(output[..., :4], target_resized[..., :4])
            losses["shape"] = shape_loss.item()
        else:
            shape_loss = 0.0
        
        # Bioelectric loss (Vm matching where target exists)
        if weights.get("bioelectric", 0) > 0:
            if output.shape[1:3] != target.shape[1:3]:
                target_resized = F.interpolate(
                    target.permute(0, 3, 1, 2),
                    size=output.shape[1:3],
                    mode='bilinear',
                    align_corners=False
                ).permute(0, 2, 3, 1)
            else:
                target_resized = target
            
            mask = (target_resized[..., ch.ALPHA] > 0.1).float()
            bio_loss = (
                (output[..., ch.VM] - target_resized[..., ch.VM]) ** 2 * mask
            ).sum() / (mask.sum() + 1e-6)
            losses["bioelectric"] = bio_loss.item()
        else:
            bio_loss = 0.0
        
        # Total weighted loss
        total = (
            weights.get("shape", 0) * (shape_loss if isinstance(shape_loss, torch.Tensor) else 0) +
            weights.get("bioelectric", 0) * (bio_loss if isinstance(bio_loss, torch.Tensor) else 0)
        )
        
        losses["total"] = total.item() if isinstance(total, torch.Tensor) else total
        
        return total if isinstance(total, torch.Tensor) else torch.tensor(0.0), losses
    
    def train_step(self, batch_size: int = 4) -> Dict:
        """
        Perform one training step following the curriculum.
        
        Returns:
            Dict with step metrics
        """
        self.model.train()
        
        # Get current curriculum parameters
        grid_size = self.curriculum.get_grid_size()
        rollout_steps = self.curriculum.get_rollout_steps()
        loss_weights = self.curriculum.get_loss_weights()
        target = self.curriculum.get_current_target(batch_size)
        
        # Initialize from seed
        state = BioNCAv2State(
            grid_size, grid_size, batch_size, self.device
        ).seed()
        
        # Run rollout
        self.optimizer.zero_grad()
        
        final_state = self.model.rollout(state.grid, rollout_steps)
        
        # Compute loss
        loss, loss_components = self.compute_loss(final_state, target, loss_weights)
        
        # Backprop
        if isinstance(loss, torch.Tensor) and loss.requires_grad:
            loss.backward()
            self.optimizer.step()
        
        # Compute IoU
        iou = self.curriculum.compute_iou(final_state, target)
        
        # Update curriculum
        curriculum_status = self.curriculum.step(iou, loss_components.get("total", 0))
        
        return {
            **curriculum_status,
            "loss": loss_components,
            "iou": iou,
            "grid_size": grid_size,
            "rollout_steps": rollout_steps,
        }
    
    def train(
        self,
        n_steps: int = 1000,
        log_interval: int = 100
    ) -> List[Dict]:
        """
        Train for multiple steps.
        
        Args:
            n_steps: Number of training steps
            log_interval: How often to print progress
            
        Returns:
            List of step metrics
        """
        history = []
        
        for step in range(n_steps):
            metrics = self.train_step()
            history.append(metrics)
            
            if (step + 1) % log_interval == 0:
                print(f"Step {step+1}: "
                      f"Stage={metrics['stage_name']}, "
                      f"IoU={metrics['iou']:.3f}, "
                      f"Loss={metrics['loss'].get('total', 0):.4f}")
            
            # Check if curriculum completed
            if self.curriculum.is_final_stage and metrics.get("promoted", False):
                print(f"Curriculum completed at step {step+1}!")
                break
        
        return history


def create_bionca_v2(
    device: str = "cpu",
    use_bam: bool = True,
    use_dpm: bool = True,
    **kwargs
) -> BioNCAv2:
    """
    Factory function to create a BioNCA v2 model.
    
    Args:
        device: Torch device
        use_bam: Enable BAM
        use_dpm: Enable DPM
        **kwargs: Additional model parameters
        
    Returns:
        Configured BioNCAv2 model
    """
    return BioNCAv2(
        use_bam=use_bam,
        use_dpm=use_dpm,
        device=device,
        **kwargs
    )
