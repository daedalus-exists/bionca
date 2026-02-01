"""
Morphogenetic Curriculum for BioNCA v2

Implements progressive complexity training that mirrors biological development:
  Stage 0: Existence (blob) - Learn to exist as a coherent mass
  Stage 1: Polarity (ellipse) - Learn head-tail axis
  Stage 2: Body Plan (outline) - Learn basic planarian shape
  Stage 3: Internal (detail) - Learn internal structures
  Stage 4: Regeneration - Learn to recover from damage

Key features:
- Progressive grid sizes (24→32→48→64)
- Automatic promotion based on IoU thresholds
- Adaptive loss weighting per stage
- Smooth target interpolation during transitions

Author: Daedalus (subagent)
Date: February 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from enum import Enum
import math


class StageType(Enum):
    """Enumeration of curriculum stages."""
    EXISTENCE = 0
    POLARITY = 1
    BODY_PLAN = 2
    INTERNAL = 3
    REGENERATION = 4


@dataclass
class LossWeights:
    """Loss component weights for a curriculum stage."""
    shape: float = 1.0
    bioelectric: float = 0.1
    polarity: float = 0.0
    internal: float = 0.0
    regen: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "shape": self.shape,
            "bioelectric": self.bioelectric,
            "polarity": self.polarity,
            "internal": self.internal,
            "regen": self.regen,
        }


@dataclass 
class CurriculumStage:
    """Configuration for a single curriculum stage."""
    name: str
    stage_type: StageType
    target_name: str
    grid_size: int
    max_steps: int
    loss_weights: LossWeights
    promotion_threshold: float  # IoU threshold to advance
    damage_training: bool = False  # Enable damage augmentation
    forced_promotion_threshold: float = 0.0  # Force promotion at 80% of threshold
    
    def __post_init__(self):
        if self.forced_promotion_threshold == 0.0:
            self.forced_promotion_threshold = self.promotion_threshold * 0.8


# Default curriculum definition (from ARCHITECTURE_V2.md)
DEFAULT_CURRICULUM: List[CurriculumStage] = [
    CurriculumStage(
        name="existence",
        stage_type=StageType.EXISTENCE,
        target_name="blob",
        grid_size=24,
        max_steps=50,
        loss_weights=LossWeights(shape=1.0, bioelectric=0.1),
        promotion_threshold=0.95,
    ),
    CurriculumStage(
        name="polarity",
        stage_type=StageType.POLARITY,
        target_name="ellipse",
        grid_size=32,
        max_steps=100,
        loss_weights=LossWeights(shape=1.0, bioelectric=0.3, polarity=0.5),
        promotion_threshold=0.90,
    ),
    CurriculumStage(
        name="body_plan",
        stage_type=StageType.BODY_PLAN,
        target_name="simple_planarian",
        grid_size=48,
        max_steps=150,
        loss_weights=LossWeights(shape=1.0, bioelectric=0.5, polarity=0.3),
        promotion_threshold=0.85,
    ),
    CurriculumStage(
        name="internal",
        stage_type=StageType.INTERNAL,
        target_name="detailed_planarian",
        grid_size=64,
        max_steps=200,
        loss_weights=LossWeights(shape=1.0, bioelectric=0.5, internal=0.5),
        promotion_threshold=0.85,
    ),
    CurriculumStage(
        name="regeneration",
        stage_type=StageType.REGENERATION,
        target_name="detailed_planarian",
        grid_size=64,
        max_steps=300,
        loss_weights=LossWeights(shape=1.0, bioelectric=0.5, regen=1.0),
        promotion_threshold=0.80,
        damage_training=True,
    ),
]


class TargetGenerator:
    """
    Generates target morphologies for each curriculum stage.
    
    Creates procedural targets that can be rendered at any grid size,
    enabling smooth curriculum transitions.
    """
    
    def __init__(self, device: str = "cpu"):
        self.device = device
        self._target_cache: Dict[Tuple[str, int], torch.Tensor] = {}
    
    def generate(
        self,
        target_name: str,
        grid_size: int,
        n_channels: int = 24,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """
        Generate a target tensor for the specified morphology.
        
        Args:
            target_name: One of 'blob', 'ellipse', 'simple_planarian', 'detailed_planarian'
            grid_size: Height/width of the target grid
            n_channels: Number of channels (default 24 for v1, 32 for v2)
            batch_size: Number of targets in batch
            
        Returns:
            Target tensor [batch, height, width, channels]
        """
        cache_key = (target_name, grid_size, n_channels)
        
        if cache_key in self._target_cache:
            cached = self._target_cache[cache_key]
            if cached.shape[0] >= batch_size:
                return cached[:batch_size].clone()
        
        # Generate single target
        if target_name == "blob":
            target = self._generate_blob(grid_size, n_channels)
        elif target_name == "ellipse":
            target = self._generate_ellipse(grid_size, n_channels)
        elif target_name == "simple_planarian":
            target = self._generate_simple_planarian(grid_size, n_channels)
        elif target_name == "detailed_planarian":
            target = self._generate_detailed_planarian(grid_size, n_channels)
        else:
            raise ValueError(f"Unknown target: {target_name}")
        
        # Expand to batch
        target = target.unsqueeze(0).expand(batch_size, -1, -1, -1).clone()
        
        # Cache
        self._target_cache[cache_key] = target
        
        return target.to(self.device)
    
    def _create_coordinate_grid(self, size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create normalized coordinate grids [-1, 1]."""
        coords = torch.linspace(-1, 1, size)
        y, x = torch.meshgrid(coords, coords, indexing='ij')
        return x, y
    
    def _generate_blob(self, size: int, n_channels: int) -> torch.Tensor:
        """
        Stage 0: Simple circular blob.
        
        Teaches the model to create a coherent living mass.
        """
        target = torch.zeros(size, size, n_channels)
        x, y = self._create_coordinate_grid(size)
        
        # Circular mask with soft edges
        radius = 0.4
        distance = torch.sqrt(x**2 + y**2)
        alpha = torch.sigmoid((radius - distance) * 10)
        
        # RGB: warm brown/orange color
        target[..., 0] = 0.6 * alpha  # R
        target[..., 1] = 0.4 * alpha  # G
        target[..., 2] = 0.2 * alpha  # B
        target[..., 3] = alpha        # Alpha
        
        # Bioelectric channels (if available)
        if n_channels > 4:
            # Vm: slightly depolarized interior
            target[..., 4] = -0.5 * alpha  # Vm
            target[..., 5] = -0.5 * alpha  # Vm_target
            if n_channels > 6:
                target[..., 6] = alpha  # Gap junction (high connectivity)
        
        return target
    
    def _generate_ellipse(self, size: int, n_channels: int) -> torch.Tensor:
        """
        Stage 1: Elongated ellipse with head-tail polarity gradient.
        
        Teaches axis formation and polarity.
        """
        target = torch.zeros(size, size, n_channels)
        x, y = self._create_coordinate_grid(size)
        
        # Ellipse: elongated along y-axis (head at top, tail at bottom)
        a = 0.3  # x radius (narrower)
        b = 0.6  # y radius (longer)
        ellipse_dist = torch.sqrt((x / a)**2 + (y / b)**2)
        alpha = torch.sigmoid((1 - ellipse_dist) * 10)
        
        # Color gradient: head (top) is lighter/redder, tail darker
        head_tail_gradient = (y + 1) / 2  # 0 at bottom, 1 at top
        target[..., 0] = (0.5 + 0.3 * head_tail_gradient) * alpha  # R
        target[..., 1] = (0.3 + 0.1 * head_tail_gradient) * alpha  # G
        target[..., 2] = 0.2 * alpha  # B
        target[..., 3] = alpha
        
        # Bioelectric channels
        if n_channels > 4:
            # Vm gradient: head more depolarized (-0.3), tail more polarized (-0.7)
            vm_gradient = -0.5 + 0.2 * head_tail_gradient  # -0.7 to -0.3
            target[..., 4] = vm_gradient * alpha
            target[..., 5] = vm_gradient * alpha
            
            if n_channels > 6:
                target[..., 6] = alpha  # Gap junction
            
            # Polarity channels
            if n_channels > 8:
                target[..., 7] = y * alpha  # Polarity_X (anterior-posterior)
                target[..., 8] = 0.0  # Polarity_Y (bilateral symmetry)
        
        return target
    
    def _generate_simple_planarian(self, size: int, n_channels: int) -> torch.Tensor:
        """
        Stage 2: Basic planarian outline without internal detail.
        
        Teaches the overall body plan shape.
        """
        target = torch.zeros(size, size, n_channels)
        x, y = self._create_coordinate_grid(size)
        
        # Planarian body: tapered at both ends, widest in middle
        # Use a parametric shape that's smooth
        
        # Base width varies along y-axis
        # Head (y > 0.4): rounded, medium width
        # Body (|y| < 0.4): widest
        # Tail (y < -0.4): tapered to point
        
        def body_width(y_val):
            """Compute half-width at given y position."""
            y_val = torch.clamp(y_val, -0.8, 0.8)
            
            # Smooth piecewise function
            # Tail taper
            tail_width = 0.25 * (y_val + 0.8) / 0.4  # 0 at y=-0.8, 0.25 at y=-0.4
            
            # Body width (bell curve)
            body_max = 0.35
            body_width = body_max * torch.exp(-2 * y_val**2)
            
            # Head width (slightly narrower, rounded)
            head_width = 0.28 * torch.exp(-3 * (y_val - 0.5)**2)
            
            # Combine: use maximum of components
            width = torch.maximum(tail_width, body_width)
            width = torch.maximum(width, head_width)
            
            # Smooth clamping
            return torch.clamp(width, 0.05, 0.4)
        
        # Compute shape mask
        width_at_y = body_width(y)
        in_body = torch.abs(x) < width_at_y
        
        # Soft edges
        edge_dist = (width_at_y - torch.abs(x)) / 0.05
        alpha = torch.sigmoid(edge_dist) * (y > -0.8).float() * (y < 0.7).float()
        
        # Smooth the alpha
        alpha = torch.clamp(alpha, 0, 1)
        
        # Color: planarian brown with slight head lightening
        head_factor = torch.clamp((y - 0.3) / 0.4, 0, 1)
        target[..., 0] = (0.45 + 0.15 * head_factor) * alpha
        target[..., 1] = (0.30 + 0.05 * head_factor) * alpha
        target[..., 2] = 0.18 * alpha
        target[..., 3] = alpha
        
        # Bioelectric channels
        if n_channels > 4:
            # Strong head-tail Vm gradient
            vm = -0.7 + 0.4 * ((y + 0.8) / 1.5)  # -0.7 at tail, -0.3 at head
            target[..., 4] = vm * alpha
            target[..., 5] = vm * alpha
            
            if n_channels > 6:
                target[..., 6] = 0.8 * alpha  # Gap junction
            
            if n_channels > 8:
                target[..., 7] = y * alpha  # Polarity_X
                target[..., 8] = 0.0
        
        return target
    
    def _generate_detailed_planarian(self, size: int, n_channels: int) -> torch.Tensor:
        """
        Stage 3-4: Detailed planarian with internal structures.
        
        Includes:
        - Eyespots (auricles)
        - Pharynx region (mid-body)
        - Gut branches (bilateral)
        """
        # Start with simple planarian base
        target = self._generate_simple_planarian(size, n_channels)
        x, y = self._create_coordinate_grid(size)
        alpha = target[..., 3]
        
        # Add eyespots (two dark spots near head)
        eyespot_y = 0.4
        eyespot_x = 0.12
        eyespot_radius = 0.04
        
        left_eye_dist = torch.sqrt((x + eyespot_x)**2 + (y - eyespot_y)**2)
        right_eye_dist = torch.sqrt((x - eyespot_x)**2 + (y - eyespot_y)**2)
        
        left_eye = torch.sigmoid((eyespot_radius - left_eye_dist) * 30)
        right_eye = torch.sigmoid((eyespot_radius - right_eye_dist) * 30)
        eyes = left_eye + right_eye
        
        # Darken eyespots
        target[..., 0] = target[..., 0] * (1 - 0.8 * eyes)
        target[..., 1] = target[..., 1] * (1 - 0.8 * eyes)
        target[..., 2] = target[..., 2] * (1 - 0.8 * eyes)
        
        # Add pharynx (central lighter region)
        pharynx_y = -0.1
        pharynx_radius_x = 0.08
        pharynx_radius_y = 0.15
        pharynx_dist = torch.sqrt((x / pharynx_radius_x)**2 + ((y - pharynx_y) / pharynx_radius_y)**2)
        pharynx = torch.sigmoid((1 - pharynx_dist) * 8) * alpha
        
        # Lighten pharynx region
        target[..., 0] = target[..., 0] + 0.15 * pharynx
        target[..., 1] = target[..., 1] + 0.1 * pharynx
        
        # Add gut branches (bilateral dark lines)
        gut_intensity = 0.2
        
        # Left gut branch
        left_gut_x = -0.1 - 0.05 * torch.sin(y * 3)
        left_gut_dist = torch.abs(x - left_gut_x)
        left_gut = torch.sigmoid((0.03 - left_gut_dist) * 40) * (y > -0.5).float() * (y < 0.2).float() * alpha
        
        # Right gut branch
        right_gut_x = 0.1 + 0.05 * torch.sin(y * 3)
        right_gut_dist = torch.abs(x - right_gut_x)
        right_gut = torch.sigmoid((0.03 - right_gut_dist) * 40) * (y > -0.5).float() * (y < 0.2).float() * alpha
        
        gut = left_gut + right_gut
        
        # Darken gut regions
        target[..., 0] = target[..., 0] - gut_intensity * gut
        target[..., 1] = target[..., 1] - gut_intensity * gut
        
        # Clamp values
        target[..., :3] = torch.clamp(target[..., :3], 0, 1)
        
        # Update bioelectric pattern for internal structures
        if n_channels > 4:
            # Pharynx is more depolarized (active region)
            target[..., 4] = target[..., 4] + 0.15 * pharynx
            target[..., 5] = target[..., 5] + 0.15 * pharynx
            
            # Eyes are more polarized (differentiated)
            target[..., 4] = target[..., 4] - 0.2 * eyes * alpha
            target[..., 5] = target[..., 5] - 0.2 * eyes * alpha
        
        return target
    
    def interpolate_targets(
        self,
        target_from: torch.Tensor,
        target_to: torch.Tensor,
        progress: float,
    ) -> torch.Tensor:
        """
        Smoothly interpolate between two targets during stage transition.
        
        Handles different grid sizes via resizing.
        """
        if target_from.shape != target_to.shape:
            # Resize target_from to match target_to
            # [batch, height, width, channels] -> [batch, channels, height, width]
            target_from_t = target_from.permute(0, 3, 1, 2)
            target_to_t = target_to.permute(0, 3, 1, 2)
            
            target_from_resized = F.interpolate(
                target_from_t,
                size=target_to_t.shape[2:],
                mode='bilinear',
                align_corners=False
            )
            target_from = target_from_resized.permute(0, 2, 3, 1)
        
        # Smooth interpolation with cosine easing
        t = 0.5 * (1 - math.cos(progress * math.pi))
        return (1 - t) * target_from + t * target_to
    
    def clear_cache(self):
        """Clear the target cache."""
        self._target_cache.clear()


class CurriculumMetrics:
    """Tracks metrics for curriculum progression."""
    
    def __init__(self):
        self.stage_history: List[Dict] = []
        self.current_stage_metrics: List[Dict] = []
    
    def record_step(
        self,
        stage: int,
        step: int,
        iou: float,
        loss: float,
        **kwargs
    ):
        """Record metrics for a training step."""
        self.current_stage_metrics.append({
            "stage": stage,
            "step": step,
            "iou": iou,
            "loss": loss,
            **kwargs
        })
    
    def on_promotion(self, from_stage: int, to_stage: int, final_iou: float):
        """Record stage promotion event."""
        self.stage_history.append({
            "from_stage": from_stage,
            "to_stage": to_stage,
            "final_iou": final_iou,
            "steps_in_stage": len(self.current_stage_metrics),
            "metrics": self.current_stage_metrics.copy(),
        })
        self.current_stage_metrics = []
    
    def get_recent_iou(self, window: int = 10) -> float:
        """Get average IoU over recent steps."""
        if not self.current_stage_metrics:
            return 0.0
        recent = self.current_stage_metrics[-window:]
        return sum(m["iou"] for m in recent) / len(recent)
    
    def get_summary(self) -> Dict:
        """Get summary of curriculum progression."""
        return {
            "stages_completed": len(self.stage_history),
            "current_stage_steps": len(self.current_stage_metrics),
            "recent_iou": self.get_recent_iou(),
            "stage_ious": [s["final_iou"] for s in self.stage_history],
        }


class CurriculumTrainer:
    """
    Orchestrates curriculum-based training for BioNCA.
    
    Manages stage progression, target generation, and automatic promotion
    based on IoU thresholds.
    """
    
    def __init__(
        self,
        model: nn.Module,
        curriculum: Optional[List[CurriculumStage]] = None,
        n_channels: int = 24,
        device: str = "cpu",
        promotion_window: int = 20,
        transition_steps: int = 50,
    ):
        """
        Initialize curriculum trainer.
        
        Args:
            model: The BioNCA model to train
            curriculum: List of CurriculumStage configs (default: DEFAULT_CURRICULUM)
            n_channels: Number of state channels
            device: Torch device
            promotion_window: Number of steps to average IoU over for promotion check
            transition_steps: Number of steps to interpolate between stages
        """
        self.model = model
        self.curriculum = curriculum or DEFAULT_CURRICULUM
        self.n_channels = n_channels
        self.device = device
        self.promotion_window = promotion_window
        self.transition_steps = transition_steps
        
        self.target_generator = TargetGenerator(device=device)
        self.metrics = CurriculumMetrics()
        
        # State
        self.current_stage_idx = 0
        self.stage_step = 0
        self.total_step = 0
        self.in_transition = False
        self.transition_progress = 0.0
        
        # Cache current and next targets
        self._current_target = None
        self._next_target = None
    
    @property
    def current_stage(self) -> CurriculumStage:
        """Get current curriculum stage."""
        return self.curriculum[self.current_stage_idx]
    
    @property
    def is_final_stage(self) -> bool:
        """Check if we're at the final stage."""
        return self.current_stage_idx >= len(self.curriculum) - 1
    
    @property
    def progress(self) -> float:
        """Overall curriculum progress [0, 1]."""
        stage_progress = self.current_stage_idx / len(self.curriculum)
        step_progress = self.stage_step / self.current_stage.max_steps
        return stage_progress + step_progress / len(self.curriculum)
    
    def get_current_target(self, batch_size: int = 1) -> torch.Tensor:
        """
        Get the target for the current curriculum stage.
        
        During transitions, interpolates between stages.
        """
        stage = self.current_stage
        
        if self.in_transition and not self.is_final_stage:
            # Get both targets
            current = self.target_generator.generate(
                stage.target_name,
                stage.grid_size,
                self.n_channels,
                batch_size
            )
            
            next_stage = self.curriculum[self.current_stage_idx + 1]
            next_target = self.target_generator.generate(
                next_stage.target_name,
                next_stage.grid_size,
                self.n_channels,
                batch_size
            )
            
            # Interpolate
            return self.target_generator.interpolate_targets(
                current, next_target, self.transition_progress
            )
        else:
            return self.target_generator.generate(
                stage.target_name,
                stage.grid_size,
                self.n_channels,
                batch_size
            )
    
    def get_loss_weights(self) -> Dict[str, float]:
        """Get loss weights for current stage."""
        return self.current_stage.loss_weights.to_dict()
    
    def get_grid_size(self) -> int:
        """Get grid size for current stage."""
        return self.current_stage.grid_size
    
    def get_rollout_steps(self) -> int:
        """
        Get number of NCA steps per training iteration.
        
        Increases with stage complexity.
        """
        base_steps = 32
        stage_multiplier = 1 + 0.5 * self.current_stage_idx
        return int(base_steps * stage_multiplier)
    
    def should_apply_damage(self) -> bool:
        """Check if damage augmentation should be applied."""
        return self.current_stage.damage_training
    
    def compute_iou(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        threshold: float = 0.5
    ) -> float:
        """
        Compute Intersection over Union between output and target.
        
        Uses alpha channel for shape comparison.
        """
        # Get alpha channels
        output_alpha = output[..., 3]
        target_alpha = target[..., 3]
        
        # Threshold to binary
        output_binary = (output_alpha > threshold).float()
        target_binary = (target_alpha > threshold).float()
        
        # Compute IoU
        intersection = (output_binary * target_binary).sum()
        union = ((output_binary + target_binary) > 0).float().sum()
        
        if union < 1:
            return 0.0
        
        return (intersection / union).item()
    
    def step(self, iou: float, loss: float, **kwargs) -> Dict:
        """
        Record a training step and check for promotion.
        
        Args:
            iou: IoU achieved this step
            loss: Loss value this step
            **kwargs: Additional metrics to record
            
        Returns:
            Dict with promotion status and current state
        """
        self.stage_step += 1
        self.total_step += 1
        
        # Record metrics
        self.metrics.record_step(
            stage=self.current_stage_idx,
            step=self.stage_step,
            iou=iou,
            loss=loss,
            **kwargs
        )
        
        # Check for promotion
        promoted = False
        promotion_reason = None
        
        if not self.is_final_stage:
            recent_iou = self.metrics.get_recent_iou(self.promotion_window)
            stage = self.current_stage
            
            # Check threshold promotion
            if recent_iou >= stage.promotion_threshold:
                promoted = True
                promotion_reason = "threshold"
            
            # Check forced promotion (at max steps with reduced threshold)
            elif self.stage_step >= stage.max_steps:
                if recent_iou >= stage.forced_promotion_threshold:
                    promoted = True
                    promotion_reason = "forced"
                # If truly stuck, still promote but log warning
                elif self.stage_step >= stage.max_steps * 1.5:
                    promoted = True
                    promotion_reason = "timeout"
        
        if promoted:
            self._promote(reason=promotion_reason)
        
        return {
            "stage": self.current_stage_idx,
            "stage_name": self.current_stage.name,
            "stage_step": self.stage_step,
            "total_step": self.total_step,
            "promoted": promoted,
            "promotion_reason": promotion_reason,
            "recent_iou": self.metrics.get_recent_iou(),
            "threshold": self.current_stage.promotion_threshold,
            "progress": self.progress,
        }
    
    def _promote(self, reason: str = "threshold"):
        """Promote to next stage."""
        final_iou = self.metrics.get_recent_iou()
        
        self.metrics.on_promotion(
            from_stage=self.current_stage_idx,
            to_stage=self.current_stage_idx + 1,
            final_iou=final_iou,
        )
        
        self.current_stage_idx += 1
        self.stage_step = 0
        
        # Clear target cache when grid size changes
        if self.current_stage_idx < len(self.curriculum):
            self.target_generator.clear_cache()
        
        print(f"📈 Promoted to stage {self.current_stage_idx}: "
              f"{self.current_stage.name} (reason: {reason}, IoU: {final_iou:.3f})")
    
    def force_promote(self):
        """Manually force promotion to next stage."""
        if not self.is_final_stage:
            self._promote(reason="manual")
    
    def set_stage(self, stage_idx: int):
        """Manually set the current stage."""
        if 0 <= stage_idx < len(self.curriculum):
            self.current_stage_idx = stage_idx
            self.stage_step = 0
            self.target_generator.clear_cache()
            print(f"Set to stage {stage_idx}: {self.current_stage.name}")
    
    def get_state_dict(self) -> Dict:
        """Get serializable state for checkpointing."""
        return {
            "current_stage_idx": self.current_stage_idx,
            "stage_step": self.stage_step,
            "total_step": self.total_step,
            "metrics_history": self.metrics.stage_history,
        }
    
    def load_state_dict(self, state: Dict):
        """Load state from checkpoint."""
        self.current_stage_idx = state["current_stage_idx"]
        self.stage_step = state["stage_step"]
        self.total_step = state["total_step"]
        self.metrics.stage_history = state.get("metrics_history", [])
    
    def summary(self) -> str:
        """Get human-readable summary of curriculum state."""
        lines = [
            f"Morphogenetic Curriculum Status",
            f"================================",
            f"Current Stage: {self.current_stage_idx}/{len(self.curriculum)-1} "
            f"({self.current_stage.name})",
            f"Stage Progress: {self.stage_step}/{self.current_stage.max_steps} steps",
            f"Overall Progress: {self.progress*100:.1f}%",
            f"Recent IoU: {self.metrics.get_recent_iou():.3f}",
            f"Promotion Threshold: {self.current_stage.promotion_threshold}",
            f"Grid Size: {self.current_stage.grid_size}x{self.current_stage.grid_size}",
            f"Damage Training: {self.current_stage.damage_training}",
        ]
        
        if self.metrics.stage_history:
            lines.append("")
            lines.append("Completed Stages:")
            for hist in self.metrics.stage_history:
                stage_name = self.curriculum[hist['from_stage']].name
                lines.append(f"  {hist['from_stage']}. {stage_name}: "
                           f"IoU={hist['final_iou']:.3f}, "
                           f"steps={hist['steps_in_stage']}")
        
        return "\n".join(lines)


def create_curriculum_from_config(config: Dict) -> List[CurriculumStage]:
    """
    Create curriculum stages from a config dictionary.
    
    Allows customization of the default curriculum.
    """
    stages = []
    
    for i, stage_config in enumerate(config.get("stages", [])):
        stage_type = StageType[stage_config.get("type", "EXISTENCE").upper()]
        
        loss_weights = LossWeights(**stage_config.get("loss_weights", {}))
        
        stage = CurriculumStage(
            name=stage_config["name"],
            stage_type=stage_type,
            target_name=stage_config["target"],
            grid_size=stage_config["grid_size"],
            max_steps=stage_config["max_steps"],
            loss_weights=loss_weights,
            promotion_threshold=stage_config["promotion_threshold"],
            damage_training=stage_config.get("damage_training", False),
        )
        stages.append(stage)
    
    return stages if stages else DEFAULT_CURRICULUM


# Convenience function for quick curriculum setup
def make_curriculum_trainer(
    model: nn.Module,
    device: str = "cpu",
    n_channels: int = 24,
    **kwargs
) -> CurriculumTrainer:
    """
    Create a curriculum trainer with default settings.
    
    Args:
        model: BioNCA model to train
        device: Torch device
        n_channels: Number of state channels
        **kwargs: Additional CurriculumTrainer arguments
        
    Returns:
        Configured CurriculumTrainer
    """
    return CurriculumTrainer(
        model=model,
        curriculum=DEFAULT_CURRICULUM,
        n_channels=n_channels,
        device=device,
        **kwargs
    )
