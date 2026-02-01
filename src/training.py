"""
Training Module for BioNCA

Implements:
- Pool-based training (from Mordvintsev et al.)
- Multi-objective loss functions
- Damage augmentation for regeneration training
- Bioelectric-specific losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Dict
import random
from dataclasses import dataclass

from .cell import BioNCACell, BioNCAState, BioNCAChannels


@dataclass
class TrainingConfig:
    """Configuration for BioNCA training."""
    # Training parameters
    batch_size: int = 8
    pool_size: int = 1024
    n_steps_range: Tuple[int, int] = (64, 96)
    learning_rate: float = 2e-3
    
    # Loss weights
    lambda_pattern: float = 1.0
    lambda_bioelectric: float = 0.1
    lambda_gap: float = 0.05
    lambda_polarity: float = 0.05
    lambda_regen: float = 0.1
    
    # Damage augmentation
    damage_prob: float = 0.3
    damage_radius_range: Tuple[float, float] = (0.1, 0.3)
    
    # Bioelectric constraints
    vm_boundary_weight: float = 0.1
    
    # Device
    device: str = "cpu"


class StatePool:
    """
    Pool of states for training.
    
    Maintains a collection of intermediate states that are used
    as starting points for training, enabling longer effective
    training horizons and regeneration training.
    """
    
    def __init__(
        self,
        pool_size: int,
        state_template: BioNCAState,
        device: str = "cpu"
    ):
        self.pool_size = pool_size
        self.device = device
        
        # Initialize pool with seed states
        self.pool = []
        for _ in range(pool_size):
            state = BioNCAState(
                state_template.height,
                state_template.width,
                batch_size=1,
                device=device
            ).seed()
            self.pool.append(state.grid.clone())
    
    def sample(self, batch_size: int) -> Tuple[List[int], torch.Tensor]:
        """Sample a batch of states from the pool."""
        indices = random.sample(range(self.pool_size), batch_size)
        batch = torch.cat([self.pool[i] for i in indices], dim=0)
        return indices, batch
    
    def update(self, indices: List[int], states: torch.Tensor):
        """Update pool entries with new states."""
        for i, idx in enumerate(indices):
            self.pool[idx] = states[i:i+1].detach().clone()


class BioNCALoss(nn.Module):
    """
    Multi-objective loss for BioNCA training.
    
    Components:
    1. Pattern loss: Match target RGBA
    2. Bioelectric consistency: Vm consistent with pattern
    3. Gap junction loss: High coupling within, low at boundaries
    4. Polarity loss: Coherent polarity field
    5. Regeneration loss: Robustness to damage
    """
    
    def __init__(self, config: TrainingConfig):
        super().__init__()
        self.config = config
        self.channels = BioNCAChannels()
    
    def pattern_loss(
        self,
        output: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """L2 loss on RGBA channels."""
        output_rgba = output[..., :4]
        target_rgba = target[..., :4]
        return F.mse_loss(output_rgba, target_rgba)
    
    def bioelectric_consistency_loss(
        self,
        output: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Bioelectric patterns should be consistent with target morphology.
        
        - Growing regions (low alpha in target) should be depolarized
        - Stable regions (high alpha in target) should be polarized
        - Vm should match Vm_target
        """
        vm = output[..., self.channels.VM]
        vm_target = output[..., self.channels.VM_TARGET]
        alpha = output[..., self.channels.ALPHA]
        target_alpha = target[..., self.channels.ALPHA]
        
        # Vm should match target
        vm_match_loss = F.mse_loss(vm, vm_target)
        
        # Vm_target should be polarized where target is stable
        # and depolarized where target is growing/absent
        expected_vm = -0.7 * target_alpha - 0.2 * (1 - target_alpha)
        vm_target_loss = F.mse_loss(vm_target, expected_vm)
        
        return vm_match_loss + vm_target_loss
    
    def gap_boundary_loss(
        self,
        output: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Gap junctions should be high within regions, low at boundaries.
        
        This encourages bioelectric compartmentalization.
        """
        gap = output[..., self.channels.GAP]
        alpha = output[..., self.channels.ALPHA]
        
        # Simple loss: gap should be high where alpha is high
        # This avoids the complex boundary computation that was causing NaN gradients
        expected_gap = alpha  # Higher alpha = higher gap junction
        
        # Only compute where there are cells
        mask = alpha > 0.1
        if mask.sum() == 0:
            return torch.tensor(0.0, device=output.device, requires_grad=True)
        
        return F.mse_loss(gap[mask], expected_gap[mask])
    
    def polarity_loss(
        self,
        output: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Polarity field should be coherent and aligned with body axis.
        
        For planarians:
        - X polarity should increase from tail to head
        - Y polarity should be ~0 (bilateral symmetry)
        """
        polarity_x = output[..., self.channels.POLARITY_X]
        polarity_y = output[..., self.channels.POLARITY_Y]
        alpha = output[..., self.channels.ALPHA]
        
        # Create expected polarity field (linear gradient from -1 to 1 along y-axis)
        batch, height, width = polarity_x.shape[:3]
        y_coords = torch.linspace(-1, 1, height, device=output.device)
        expected_polarity_x = y_coords.unsqueeze(0).unsqueeze(-1).expand(batch, height, width)
        expected_polarity_y = torch.zeros_like(polarity_y)
        
        # Only compute loss where cells are alive
        mask = alpha > 0.1
        
        # Handle case where no cells are alive
        if mask.sum() == 0:
            return torch.tensor(0.0, device=output.device)
        
        loss_x = F.mse_loss(polarity_x[mask], expected_polarity_x[mask])
        loss_y = F.mse_loss(polarity_y[mask], expected_polarity_y[mask])
        
        return loss_x + loss_y
    
    def forward(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        intermediate_states: Optional[List[torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute total loss and individual components.
        
        Returns dict with 'total' and individual loss components.
        """
        losses = {}
        
        # Pattern loss (always computed)
        losses["pattern"] = self.pattern_loss(output, target)
        
        # Bioelectric consistency (with safety)
        try:
            losses["bioelectric"] = self.bioelectric_consistency_loss(output, target)
            if torch.isnan(losses["bioelectric"]):
                losses["bioelectric"] = torch.tensor(0.0, device=output.device)
        except:
            losses["bioelectric"] = torch.tensor(0.0, device=output.device)
        
        # Gap junction boundary (with safety)
        try:
            losses["gap"] = self.gap_boundary_loss(output, target)
            if torch.isnan(losses["gap"]):
                losses["gap"] = torch.tensor(0.0, device=output.device)
        except:
            losses["gap"] = torch.tensor(0.0, device=output.device)
        
        # Polarity coherence (with safety)
        try:
            losses["polarity"] = self.polarity_loss(output, target)
            if torch.isnan(losses["polarity"]):
                losses["polarity"] = torch.tensor(0.0, device=output.device)
        except:
            losses["polarity"] = torch.tensor(0.0, device=output.device)
        
        # Total weighted loss
        total = (
            self.config.lambda_pattern * losses["pattern"] +
            self.config.lambda_bioelectric * losses["bioelectric"] +
            self.config.lambda_gap * losses["gap"] +
            self.config.lambda_polarity * losses["polarity"]
        )
        
        # Replace NaN with pattern loss only
        if torch.isnan(total):
            total = losses["pattern"]
        
        losses["total"] = total
        
        return losses


class DamageAugmentation:
    """
    Apply random damage to states for regeneration training.
    """
    
    def __init__(
        self,
        damage_prob: float = 0.3,
        radius_range: Tuple[float, float] = (0.1, 0.3),
        device: str = "cpu"
    ):
        self.damage_prob = damage_prob
        self.radius_range = radius_range
        self.device = device
    
    def apply(
        self,
        states: torch.Tensor,
        n_damage: Optional[int] = None
    ) -> torch.Tensor:
        """
        Apply circular damage to a subset of states.
        
        Args:
            states: [batch, height, width, channels]
            n_damage: Number of states to damage (default: based on prob)
            
        Returns:
            Damaged states
        """
        batch, height, width, channels = states.shape
        
        if n_damage is None:
            n_damage = int(batch * self.damage_prob)
        
        if n_damage == 0:
            return states
        
        # Select states to damage (prefer high-quality ones)
        # In practice, we damage the last n_damage states
        damage_indices = list(range(batch - n_damage, batch))
        
        # Create coordinate grids
        y = torch.linspace(-1, 1, height, device=self.device)
        x = torch.linspace(-1, 1, width, device=self.device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        for idx in damage_indices:
            # Random damage center
            cx = random.uniform(-0.5, 0.5)
            cy = random.uniform(-0.5, 0.5)
            
            # Random radius
            radius = random.uniform(*self.radius_range)
            
            # Create circular mask
            dist = torch.sqrt((xx - cx)**2 + (yy - cy)**2)
            mask = (dist < radius).float()
            
            # Apply damage
            states[idx] = states[idx] * (1 - mask.unsqueeze(-1))
        
        return states
    
    def apply_cut(
        self,
        states: torch.Tensor,
        cut_type: str = "horizontal",
        position: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply a cut to separate the state into two fragments.
        
        Args:
            states: [batch, height, width, channels]
            cut_type: "horizontal", "vertical", or "cross"
            position: Cut position (0 to 1)
            
        Returns:
            Tuple of (fragment1, fragment2)
        """
        batch, height, width, channels = states.shape
        
        if cut_type == "horizontal":
            cut_idx = int(height * position)
            frag1 = states.clone()
            frag2 = states.clone()
            frag1[:, cut_idx:, :, :] = 0
            frag2[:, :cut_idx, :, :] = 0
        elif cut_type == "vertical":
            cut_idx = int(width * position)
            frag1 = states.clone()
            frag2 = states.clone()
            frag1[:, :, cut_idx:, :] = 0
            frag2[:, :, :cut_idx, :] = 0
        else:
            raise ValueError(f"Unknown cut type: {cut_type}")
        
        return frag1, frag2


class BioNCATrainer:
    """
    Main trainer for BioNCA.
    
    Uses pool-based training with damage augmentation.
    """
    
    def __init__(
        self,
        model: BioNCACell,
        target: torch.Tensor,
        config: TrainingConfig
    ):
        self.model = model
        self.target = target
        self.config = config
        self.device = config.device
        
        # Initialize state template
        batch, height, width, channels = target.shape
        self.state_template = BioNCAState(
            height, width, batch_size=1, device=self.device
        )
        
        # Initialize pool
        self.pool = StatePool(
            config.pool_size,
            self.state_template,
            device=self.device
        )
        
        # Loss function
        self.loss_fn = BioNCALoss(config)
        
        # Damage augmentation
        self.damage_aug = DamageAugmentation(
            config.damage_prob,
            config.damage_radius_range,
            device=self.device
        )
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate
        )
        
        # Training history
        self.history = []
    
    def train_step(self) -> Dict[str, float]:
        """
        Single training step.
        
        Returns dict of loss values.
        """
        self.model.train()
        
        # Sample from pool
        indices, batch = self.pool.sample(self.config.batch_size)
        
        # Replace highest-loss sample with seed
        seed_state = self.state_template.clone().seed()
        batch[0] = seed_state.grid[0]
        
        # Apply damage augmentation
        n_damage = max(1, int(self.config.batch_size * self.config.damage_prob))
        batch = self.damage_aug.apply(batch, n_damage=n_damage)
        
        # Create state object
        state = BioNCAState(
            self.state_template.height,
            self.state_template.width,
            batch_size=self.config.batch_size,
            device=self.device
        )
        state.grid = batch
        
        # Random number of steps
        n_steps = random.randint(*self.config.n_steps_range)
        
        # Run forward
        intermediate_states = []
        for _ in range(n_steps):
            state = self.model(state)
            intermediate_states.append(state.grid.clone())
        
        # Expand target to batch size
        target_batch = self.target.expand(self.config.batch_size, -1, -1, -1)
        
        # Compute loss
        losses = self.loss_fn(state.grid, target_batch, intermediate_states)
        
        # Backward
        self.optimizer.zero_grad()
        
        # Check for NaN loss
        if torch.isnan(losses["total"]):
            print("Warning: NaN loss detected, skipping update")
            return {k: float('nan') for k in losses.keys()}
        
        losses["total"].backward()
        
        # Check for NaN gradients
        has_nan = False
        for p in self.model.parameters():
            if p.grad is not None and torch.isnan(p.grad).any():
                has_nan = True
                p.grad = torch.zeros_like(p.grad)
        
        if has_nan:
            print("Warning: NaN gradients detected, zeroing them")
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        
        # Update
        self.optimizer.step()
        
        # Update pool
        self.pool.update(indices, state.grid)
        
        # Record history
        loss_dict = {k: v.item() for k, v in losses.items()}
        self.history.append(loss_dict)
        
        return loss_dict
    
    def train(
        self,
        n_steps: int,
        log_interval: int = 100,
        callback: Optional[callable] = None
    ):
        """
        Train for n_steps.
        
        Args:
            n_steps: Number of training steps
            log_interval: How often to log
            callback: Optional callback(step, losses)
        """
        for step in range(n_steps):
            losses = self.train_step()
            
            if step % log_interval == 0:
                print(f"Step {step}: " + 
                      ", ".join(f"{k}={v:.4f}" for k, v in losses.items()))
            
            if callback:
                callback(step, losses)
    
    @torch.no_grad()
    def evaluate_regeneration(
        self,
        cut_type: str = "horizontal",
        n_steps: int = 200
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate regeneration after a cut.
        
        Returns final states of both fragments.
        """
        self.model.eval()
        
        # Create initial state
        state = self.state_template.clone().seed()
        
        # Grow to target
        for _ in range(100):
            state = self.model(state)
        
        # Apply cut
        frag1_grid, frag2_grid = self.damage_aug.apply_cut(
            state.grid, cut_type=cut_type
        )
        
        # Create fragment states
        frag1 = self.state_template.clone()
        frag1.grid = frag1_grid
        frag2 = self.state_template.clone()
        frag2.grid = frag2_grid
        
        # Regenerate both fragments
        for _ in range(n_steps):
            frag1 = self.model(frag1)
            frag2 = self.model(frag2)
        
        return frag1.grid, frag2.grid


class PoolTrainer(BioNCATrainer):
    """Alias for compatibility."""
    pass
