"""
Planarian Model for BioNCA

Defines:
- Planarian shape and organ targets
- Regeneration experiment setups
- Bioelectric manipulation protocols
- Benchmark tasks
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from enum import Enum

from .cell import BioNCAChannels, BioNCAState


class PlanarianOrgan(Enum):
    """Planarian organs and body regions."""
    HEAD = "head"
    BRAIN = "brain"
    EYES = "eyes"
    PHARYNX = "pharynx"
    TAIL = "tail"
    BODY = "body"


@dataclass
class PlanarianConfig:
    """Configuration for planarian shape."""
    # Grid size
    height: int = 64
    width: int = 64
    
    # Body proportions (as fraction of height/width)
    body_length: float = 0.7
    body_width: float = 0.25
    head_width_mult: float = 1.3  # Head is wider
    tail_taper: float = 0.5  # Tail tapers to this fraction
    
    # Organ positions (as fraction along body, 0=tail, 1=head)
    head_start: float = 0.7
    pharynx_position: float = 0.4
    eye_positions: Tuple[float, float] = (0.85, 0.15)  # y, x offset from center
    
    # Colors (RGB)
    body_color: Tuple[float, float, float] = (0.4, 0.3, 0.2)  # Brown
    head_color: Tuple[float, float, float] = (0.45, 0.35, 0.25)
    eye_color: Tuple[float, float, float] = (0.1, 0.1, 0.1)  # Dark
    pharynx_color: Tuple[float, float, float] = (0.5, 0.4, 0.35)


class PlanarianShape:
    """
    Generates planarian shape and target states.
    """
    
    def __init__(
        self,
        config: Optional[PlanarianConfig] = None,
        device: str = "cpu"
    ):
        self.config = config or PlanarianConfig()
        self.device = device
        self.channels = BioNCAChannels()
    
    def generate_target(self) -> torch.Tensor:
        """
        Generate target planarian state.
        
        Returns:
            Target tensor [1, height, width, channels]
        """
        h, w = self.config.height, self.config.width
        target = torch.zeros(1, h, w, self.channels.TOTAL, device=self.device)
        
        # Create coordinate grids
        y = torch.linspace(-1, 1, h, device=self.device)
        x = torch.linspace(-1, 1, w, device=self.device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # Body shape: tapered ellipse
        body_length = self.config.body_length
        body_width = self.config.body_width
        
        # Y position along body (0=tail, 1=head)
        body_y = (yy + body_length/2) / body_length
        body_y = torch.clamp(body_y, 0, 1)
        
        # Width varies along length
        # Head is wider, tail tapers
        width_profile = torch.where(
            body_y > self.config.head_start,
            body_width * self.config.head_width_mult,
            body_width * (1 - (1 - self.config.tail_taper) * (1 - body_y / self.config.head_start))
        )
        
        # Body mask
        in_body = (
            (torch.abs(xx) < width_profile) & 
            (torch.abs(yy) < body_length / 2)
        )
        
        # Set alpha and colors
        target[0, :, :, self.channels.ALPHA] = in_body.float()
        
        # Base body color
        for i, c in enumerate(self.config.body_color):
            target[0, :, :, i] = c * in_body.float()
        
        # Head region (slightly different color)
        in_head = in_body & (body_y > self.config.head_start)
        for i, c in enumerate(self.config.head_color):
            target[0, :, :, i] = torch.where(
                in_head, torch.tensor(c, device=self.device), target[0, :, :, i]
            )
        
        # Eyes
        eye_y = self.config.eye_positions[0] * body_length / 2
        eye_x_offset = self.config.eye_positions[1] * body_width
        eye_radius = 0.02
        
        for sign in [-1, 1]:
            eye_x = sign * eye_x_offset
            eye_dist = torch.sqrt((yy - eye_y)**2 + (xx - eye_x)**2)
            in_eye = eye_dist < eye_radius
            
            for i, c in enumerate(self.config.eye_color):
                target[0, :, :, i] = torch.where(
                    in_eye, torch.tensor(c, device=self.device), target[0, :, :, i]
                )
        
        # Pharynx (darker spot in middle)
        pharynx_y = (self.config.pharynx_position - 0.5) * body_length
        pharynx_dist = torch.sqrt((yy - pharynx_y)**2 + xx**2)
        in_pharynx = in_body & (pharynx_dist < 0.05)
        
        for i, c in enumerate(self.config.pharynx_color):
            target[0, :, :, i] = torch.where(
                in_pharynx, torch.tensor(c, device=self.device), target[0, :, :, i]
            )
        
        # Set bioelectric targets
        # Vm_target: polarized in stable regions, depolarized at edges
        vm_target = torch.where(
            in_body,
            torch.tensor(-0.7, device=self.device),  # Polarized inside
            torch.tensor(-0.3, device=self.device)   # Less polarized outside
        )
        target[0, :, :, self.channels.VM_TARGET] = vm_target
        target[0, :, :, self.channels.VM] = vm_target
        
        # Gap junction: high inside, low at boundary
        edge_dist = self._distance_to_edge(in_body)
        gap = torch.clamp(edge_dist * 10, 0, 1) * in_body.float()
        target[0, :, :, self.channels.GAP] = gap
        
        # Polarity: gradient from tail to head
        polarity_x = body_y * 2 - 1  # -1 at tail, +1 at head
        target[0, :, :, self.channels.POLARITY_X] = polarity_x * in_body.float()
        target[0, :, :, self.channels.POLARITY_Y] = 0  # Bilateral symmetry
        
        return target
    
    def _distance_to_edge(self, mask: torch.Tensor) -> torch.Tensor:
        """Compute approximate distance to edge of mask."""
        # Simple approximation using erosion
        mask_float = mask.float().unsqueeze(0).unsqueeze(0)
        kernel = torch.ones(1, 1, 3, 3, device=self.device) / 9
        
        eroded = mask_float
        distance = torch.zeros_like(mask, dtype=torch.float)
        
        for i in range(5):
            eroded = F.conv2d(eroded, kernel, padding=1)
            eroded = (eroded > 0.5).float()
            distance = distance + eroded.squeeze()
        
        return distance / 5
    
    def generate_organ_masks(self) -> Dict[PlanarianOrgan, torch.Tensor]:
        """Generate masks for each organ/region."""
        target = self.generate_target()
        h, w = self.config.height, self.config.width
        
        y = torch.linspace(-1, 1, h, device=self.device)
        x = torch.linspace(-1, 1, w, device=self.device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        body_length = self.config.body_length
        body_y = (yy + body_length/2) / body_length
        
        alpha = target[0, :, :, self.channels.ALPHA]
        
        masks = {
            PlanarianOrgan.BODY: alpha > 0.5,
            PlanarianOrgan.HEAD: (alpha > 0.5) & (body_y > self.config.head_start),
            PlanarianOrgan.TAIL: (alpha > 0.5) & (body_y < 0.3),
        }
        
        return masks


class RegenerationExperiment:
    """
    Defines regeneration experiments on planarian models.
    """
    
    def __init__(
        self,
        planarian: PlanarianShape,
        model,  # BioNCACell
        device: str = "cpu"
    ):
        self.planarian = planarian
        self.model = model
        self.device = device
        self.channels = BioNCAChannels()
    
    @torch.no_grad()
    def grow_from_seed(
        self,
        n_steps: int = 100
    ) -> List[torch.Tensor]:
        """
        Grow planarian from single seed cell.
        
        Returns list of states over time.
        """
        self.model.eval()
        
        h = self.planarian.config.height
        w = self.planarian.config.width
        
        state = BioNCAState(h, w, batch_size=1, device=self.device).seed()
        
        states = [state.grid.clone()]
        
        for _ in range(n_steps):
            state = self.model(state)
            states.append(state.grid.clone())
        
        return states
    
    @torch.no_grad()
    def transverse_cut(
        self,
        position: float = 0.5,
        n_steps_grow: int = 100,
        n_steps_regen: int = 200
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Transverse (horizontal) cut experiment.
        
        Cuts the planarian horizontally, producing head and tail fragments.
        Each should regenerate into a complete worm.
        
        Args:
            position: Cut position (0=tail, 1=head)
            n_steps_grow: Steps to grow initial planarian
            n_steps_regen: Steps to regenerate after cut
            
        Returns:
            (head_fragment_history, tail_fragment_history)
        """
        self.model.eval()
        
        # First grow the planarian
        states = self.grow_from_seed(n_steps_grow)
        initial = states[-1].clone()
        
        # Cut position in pixels
        h = self.planarian.config.height
        cut_y = int(h * (1 - position))  # Invert because y=0 is top
        
        # Create fragments
        head_grid = initial.clone()
        tail_grid = initial.clone()
        
        head_grid[:, cut_y:, :, :] = 0  # Head is top
        tail_grid[:, :cut_y, :, :] = 0  # Tail is bottom
        
        # Create state objects
        head_state = BioNCAState(h, self.planarian.config.width, 1, self.device)
        head_state.grid = head_grid
        
        tail_state = BioNCAState(h, self.planarian.config.width, 1, self.device)
        tail_state.grid = tail_grid
        
        # Regenerate
        head_history = [head_state.grid.clone()]
        tail_history = [tail_state.grid.clone()]
        
        for _ in range(n_steps_regen):
            head_state = self.model(head_state)
            tail_state = self.model(tail_state)
            head_history.append(head_state.grid.clone())
            tail_history.append(tail_state.grid.clone())
        
        return head_history, tail_history
    
    @torch.no_grad()
    def sagittal_cut(
        self,
        position: float = 0.5,
        n_steps_grow: int = 100,
        n_steps_regen: int = 200
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Sagittal (vertical/longitudinal) cut experiment.
        
        Cuts the planarian vertically down the midline.
        Each half should regenerate into a complete worm.
        """
        self.model.eval()
        
        states = self.grow_from_seed(n_steps_grow)
        initial = states[-1].clone()
        
        w = self.planarian.config.width
        cut_x = int(w * position)
        
        left_grid = initial.clone()
        right_grid = initial.clone()
        
        left_grid[:, :, cut_x:, :] = 0
        right_grid[:, :, :cut_x, :] = 0
        
        left_state = BioNCAState(
            self.planarian.config.height, w, 1, self.device
        )
        left_state.grid = left_grid
        
        right_state = BioNCAState(
            self.planarian.config.height, w, 1, self.device
        )
        right_state.grid = right_grid
        
        left_history = [left_state.grid.clone()]
        right_history = [right_state.grid.clone()]
        
        for _ in range(n_steps_regen):
            left_state = self.model(left_state)
            right_state = self.model(right_state)
            left_history.append(left_state.grid.clone())
            right_history.append(right_state.grid.clone())
        
        return left_history, right_history
    
    @torch.no_grad()
    def fragment_experiment(
        self,
        fragment_size: float = 0.2,
        n_steps_grow: int = 100,
        n_steps_regen: int = 300
    ) -> List[torch.Tensor]:
        """
        Small fragment regeneration.
        
        Cut out a small piece and see if it regenerates
        into a complete worm.
        """
        self.model.eval()
        
        states = self.grow_from_seed(n_steps_grow)
        initial = states[-1].clone()
        
        h = self.planarian.config.height
        w = self.planarian.config.width
        
        # Extract small fragment from middle
        frag_h = int(h * fragment_size)
        frag_w = int(w * fragment_size)
        
        y_start = (h - frag_h) // 2
        x_start = (w - frag_w) // 2
        
        fragment_grid = torch.zeros_like(initial)
        fragment_grid[:, y_start:y_start+frag_h, x_start:x_start+frag_w, :] = \
            initial[:, y_start:y_start+frag_h, x_start:x_start+frag_w, :]
        
        state = BioNCAState(h, w, 1, self.device)
        state.grid = fragment_grid
        
        history = [state.grid.clone()]
        
        for _ in range(n_steps_regen):
            state = self.model(state)
            history.append(state.grid.clone())
        
        return history


class BioelectricManipulation:
    """
    Implements bioelectric manipulation experiments.
    
    Based on Levin's findings that modifying bioelectric states
    can alter regeneration outcomes.
    """
    
    def __init__(
        self,
        model,  # BioNCACell
        device: str = "cpu"
    ):
        self.model = model
        self.device = device
        self.channels = BioNCAChannels()
    
    def clamp_vm(
        self,
        state: BioNCAState,
        region_mask: torch.Tensor,
        vm_value: float
    ) -> BioNCAState:
        """
        Clamp Vm to a specific value in a region.
        
        Simulates pharmacological or optogenetic manipulation.
        """
        new_state = state.clone()
        new_state.grid[..., self.channels.VM] = torch.where(
            region_mask.unsqueeze(-1).expand_as(state.grid[..., :1]).squeeze(-1),
            torch.tensor(vm_value, device=self.device),
            state.grid[..., self.channels.VM]
        )
        return new_state
    
    def block_gap_junctions(
        self,
        state: BioNCAState,
        region_mask: torch.Tensor,
        block_fraction: float = 0.9
    ) -> BioNCAState:
        """
        Block gap junctions in a region.
        
        Simulates octanol or other gap junction blockers.
        """
        new_state = state.clone()
        current_gap = state.grid[..., self.channels.GAP]
        blocked_gap = current_gap * (1 - block_fraction)
        
        new_state.grid[..., self.channels.GAP] = torch.where(
            region_mask,
            blocked_gap,
            current_gap
        )
        return new_state
    
    @torch.no_grad()
    def two_headed_induction(
        self,
        planarian: PlanarianShape,
        n_steps_grow: int = 100,
        n_steps_regen: int = 200
    ) -> List[torch.Tensor]:
        """
        Attempt to induce a two-headed planarian.
        
        Based on Levin's experiments where depolarizing the
        tail wound site causes it to regenerate a head instead.
        
        Protocol:
        1. Grow normal planarian
        2. Cut transversely
        3. Depolarize the tail fragment's wound
        4. See if it grows two heads
        """
        self.model.eval()
        
        # Grow
        h = planarian.config.height
        w = planarian.config.width
        
        state = BioNCAState(h, w, 1, self.device).seed()
        for _ in range(n_steps_grow):
            state = self.model(state)
        
        # Cut in half
        cut_y = h // 2
        tail_grid = state.grid.clone()
        tail_grid[:, :cut_y, :, :] = 0
        
        tail_state = BioNCAState(h, w, 1, self.device)
        tail_state.grid = tail_grid
        
        # Depolarize wound region (top of tail fragment)
        wound_mask = torch.zeros(h, w, dtype=torch.bool, device=self.device)
        wound_mask[cut_y:cut_y+5, :] = True
        
        # Clamp to depolarized value (like head wound)
        tail_state = self.clamp_vm(tail_state, wound_mask, vm_value=-0.2)
        
        # Also modify Vm_target at wound to "head" value
        tail_state.grid[0, cut_y:cut_y+5, :, self.channels.VM_TARGET] = -0.2
        
        # Regenerate
        history = [tail_state.grid.clone()]
        
        for _ in range(n_steps_regen):
            # Keep clamping during regeneration
            tail_state = self.model(tail_state)
            tail_state = self.clamp_vm(tail_state, wound_mask, vm_value=-0.2)
            history.append(tail_state.grid.clone())
        
        return history


class BenchmarkSuite:
    """
    Benchmark tasks for evaluating BioNCA.
    """
    
    def __init__(
        self,
        model,
        planarian: PlanarianShape,
        device: str = "cpu"
    ):
        self.model = model
        self.planarian = planarian
        self.device = device
        self.target = planarian.generate_target()
        self.experiment = RegenerationExperiment(planarian, model, device)
    
    def compute_iou(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        threshold: float = 0.5
    ) -> float:
        """Compute Intersection over Union."""
        pred_mask = pred[..., 3] > threshold
        target_mask = target[..., 3] > threshold
        
        intersection = (pred_mask & target_mask).sum().float()
        union = (pred_mask | target_mask).sum().float()
        
        return (intersection / (union + 1e-6)).item()
    
    def task_growth(self, n_steps: int = 100) -> Dict[str, float]:
        """T1: Growth from seed."""
        states = self.experiment.grow_from_seed(n_steps)
        final = states[-1]
        
        iou = self.compute_iou(final, self.target)
        
        # Also compute MSE on RGBA
        mse = F.mse_loss(
            final[..., :4] * (self.target[..., 3:4] > 0.1).float(),
            self.target[..., :4] * (self.target[..., 3:4] > 0.1).float()
        ).item()
        
        return {
            "iou": iou,
            "mse": mse,
            "task": "growth"
        }
    
    def task_regeneration(
        self,
        cut_type: str = "transverse"
    ) -> Dict[str, float]:
        """T2: Regeneration after cut."""
        if cut_type == "transverse":
            head_hist, tail_hist = self.experiment.transverse_cut()
        else:
            head_hist, tail_hist = self.experiment.sagittal_cut()
        
        head_iou = self.compute_iou(head_hist[-1], self.target)
        tail_iou = self.compute_iou(tail_hist[-1], self.target)
        
        return {
            "head_iou": head_iou,
            "tail_iou": tail_iou,
            "mean_iou": (head_iou + tail_iou) / 2,
            "task": f"regeneration_{cut_type}"
        }
    
    def task_fragment(self) -> Dict[str, float]:
        """T3: Fragment viability."""
        history = self.experiment.fragment_experiment()
        final = history[-1]
        
        iou = self.compute_iou(final, self.target)
        
        return {
            "iou": iou,
            "task": "fragment"
        }
    
    def run_all(self) -> Dict[str, Dict[str, float]]:
        """Run all benchmark tasks."""
        results = {}
        
        print("Running T1: Growth...")
        results["growth"] = self.task_growth()
        
        print("Running T2: Transverse regeneration...")
        results["regen_transverse"] = self.task_regeneration("transverse")
        
        print("Running T2: Sagittal regeneration...")
        results["regen_sagittal"] = self.task_regeneration("sagittal")
        
        print("Running T3: Fragment...")
        results["fragment"] = self.task_fragment()
        
        return results
