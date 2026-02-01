"""
Dynamic Precision Modulation (DPM)

Implements confidence-weighted neighbor communication for BioNCA v2.
Each cell maintains confidence channels representing certainty about:
- Position (location in body plan)
- Signal (reliability of received bioelectric information)
- State (stability of developmental state)

These confidences weight gap junction communication, allowing wounded
or unstable cells to defer to high-confidence neighbors.

Biological basis: From the Levin lab - "Morphogenetic information has
precision/confidence that cells compute and use."

Author: Daedalus
Date: February 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict
from enum import IntEnum


class ConfidenceChannel(IntEnum):
    """Indices for confidence channels within the DPM output."""
    POSITION = 0    # How certain about location in body plan
    SIGNAL = 1      # How reliable is received bioelectric information  
    STATE = 2       # How stable is current developmental state


class DynamicPrecisionModulation(nn.Module):
    """
    Confidence-weighted neighbor communication.
    
    Cells compute how much to "trust" information from each neighbor
    based on the neighbor's confidence and the consistency of signals.
    
    Key behaviors:
    - Wounded cells have low confidence, don't override healthy neighbors
    - Established cells provide reliable positional information
    - Cells near boundaries compute lower confidence
    - Pattern refinement: as development proceeds, confidence increases
    
    Args:
        state_dim: Number of channels in the state vector (default 32 for v2)
        hidden_dim: Internal dimension for confidence computation
        confidence_indices: Tuple of (start, end) for confidence channels in state
        vm_idx: Index of Vm channel in state
        vm_target_idx: Index of Vm_target channel in state
        gap_idx: Index of gap junction channel in state
        alpha_idx: Index of alpha (viability) channel in state
        device: Device to run on
    """
    
    def __init__(
        self,
        state_dim: int = 32,
        hidden_dim: int = 32,
        confidence_indices: Tuple[int, int] = (28, 31),
        vm_idx: int = 4,
        vm_target_idx: int = 5,
        gap_idx: int = 6,
        alpha_idx: int = 3,
        device: str = "cpu"
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.confidence_start, self.confidence_end = confidence_indices
        self.num_confidence_channels = self.confidence_end - self.confidence_start
        self.vm_idx = vm_idx
        self.vm_target_idx = vm_target_idx
        self.gap_idx = gap_idx
        self.alpha_idx = alpha_idx
        self.device = device
        
        # Network to compute confidence from state
        # Takes full state and produces 3 confidence values per cell
        self.confidence_net = nn.Sequential(
            nn.Conv2d(state_dim, hidden_dim, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim // 2, self.num_confidence_channels, kernel_size=1),
            nn.Sigmoid()  # Confidence in [0, 1]
        )
        
        # Network to compute trust weight for each neighbor
        # Inputs: my state features + my confidence + neighbor confidence + agreement
        trust_input_dim = 8 + 3 + 3 + 1  # features + my_conf + neighbor_conf + agreement
        self.trust_net = nn.Sequential(
            nn.Conv2d(trust_input_dim, hidden_dim // 2, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=1),
            nn.Sigmoid()  # Trust in [0, 1]
        )
        
        # Learnable parameters for confidence update dynamics
        self.stability_weight = nn.Parameter(torch.tensor(0.3))
        self.target_match_weight = nn.Parameter(torch.tensor(0.4))
        self.agreement_weight = nn.Parameter(torch.tensor(0.3))
        
        # EMA momentum for smooth confidence updates
        self.confidence_momentum = nn.Parameter(torch.tensor(0.9))
        
        # Scales for computing confidence factors
        self.stability_scale = nn.Parameter(torch.tensor(5.0))
        self.target_match_scale = nn.Parameter(torch.tensor(3.0))
        self.agreement_scale = nn.Parameter(torch.tensor(2.0))
        
        # Neighbor kernel for computing local statistics (3x3 average)
        neighbor_kernel = torch.tensor([
            [1, 1, 1],
            [1, 0, 1],  # Exclude center
            [1, 1, 1]
        ], dtype=torch.float32) / 8.0
        self.register_buffer("neighbor_kernel", neighbor_kernel.view(1, 1, 3, 3))
        
        # Kernels for 4-connectivity (von Neumann neighborhood)
        # Each kernel extracts one neighbor direction
        self.register_buffer("kernel_up", torch.tensor([
            [0, 1, 0],
            [0, 0, 0],
            [0, 0, 0]
        ], dtype=torch.float32).view(1, 1, 3, 3))
        
        self.register_buffer("kernel_down", torch.tensor([
            [0, 0, 0],
            [0, 0, 0],
            [0, 1, 0]
        ], dtype=torch.float32).view(1, 1, 3, 3))
        
        self.register_buffer("kernel_left", torch.tensor([
            [0, 0, 0],
            [1, 0, 0],
            [0, 0, 0]
        ], dtype=torch.float32).view(1, 1, 3, 3))
        
        self.register_buffer("kernel_right", torch.tensor([
            [0, 0, 0],
            [0, 0, 1],
            [0, 0, 0]
        ], dtype=torch.float32).view(1, 1, 3, 3))
        
        self.to(device)
    
    def compute_confidence(
        self,
        state: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute per-cell confidence based on current and previous state.
        
        Confidence factors:
        1. Vm stability: |Vm - Vm_target| (closer = more confident)
        2. Neighbor agreement: variance of neighbor Vm (lower = more confident)
        3. State stability: change since previous step (smaller = more confident)
        4. Cell viability: alpha value (higher = more confident)
        
        Args:
            state: Current state [B, C, H, W] or [B, H, W, C]
            prev_state: Previous state (optional, for stability calculation)
            
        Returns:
            Confidence tensor [B, 3, H, W] for position, signal, state confidence
        """
        # Ensure BCHW format
        if state.dim() == 4 and state.shape[1] != self.state_dim:
            state = state.permute(0, 3, 1, 2)
            if prev_state is not None:
                prev_state = prev_state.permute(0, 3, 1, 2)
        
        B, C, H, W = state.shape
        
        # Neural network confidence (learns complex patterns)
        learned_confidence = self.confidence_net(state)  # [B, 3, H, W]
        
        # Explicit confidence factors (biologically grounded)
        
        # 1. Target match: Vm close to Vm_target
        Vm = state[:, self.vm_idx:self.vm_idx+1]
        Vm_target = state[:, self.vm_target_idx:self.vm_target_idx+1]
        target_match = torch.exp(-torch.abs(Vm - Vm_target) * self.target_match_scale)
        
        # 2. Neighbor agreement: low variance in neighbor Vm
        neighbor_variance = self._compute_neighbor_variance(Vm)
        agreement = torch.exp(-neighbor_variance * self.agreement_scale)
        
        # 3. State stability: small changes since previous step
        if prev_state is not None:
            state_change = torch.abs(state - prev_state).mean(dim=1, keepdim=True)
            stability = torch.exp(-state_change * self.stability_scale)
        else:
            stability = torch.ones(B, 1, H, W, device=state.device)
        
        # 4. Cell viability (dead cells have no confidence)
        alpha = state[:, self.alpha_idx:self.alpha_idx+1]
        viability_mask = torch.sigmoid(alpha * 10 - 5)  # Smooth threshold at 0.5
        
        # Combine explicit factors
        explicit_confidence = (
            self.stability_weight.abs() * stability +
            self.target_match_weight.abs() * target_match +
            self.agreement_weight.abs() * agreement
        )
        # Normalize weights
        weight_sum = (self.stability_weight.abs() + 
                     self.target_match_weight.abs() + 
                     self.agreement_weight.abs())
        explicit_confidence = explicit_confidence / (weight_sum + 1e-6)
        
        # Expand to 3 channels (same base confidence for all types initially)
        explicit_confidence = explicit_confidence.expand(-1, self.num_confidence_channels, -1, -1)
        
        # Blend learned and explicit confidence
        confidence = 0.5 * learned_confidence + 0.5 * explicit_confidence
        
        # Apply viability mask (dead cells = 0 confidence)
        confidence = confidence * viability_mask
        
        return confidence
    
    def _compute_neighbor_variance(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute variance of values in 3x3 neighborhood.
        
        Args:
            x: Input tensor [B, 1, H, W]
            
        Returns:
            Variance tensor [B, 1, H, W]
        """
        # Compute local mean
        neighbor_sum = F.conv2d(x, self.neighbor_kernel.expand(1, 1, 3, 3), padding=1)
        
        # Compute local mean of squares
        x_squared = x ** 2
        neighbor_sum_sq = F.conv2d(x_squared, self.neighbor_kernel.expand(1, 1, 3, 3), padding=1)
        
        # Variance = E[X^2] - E[X]^2
        variance = neighbor_sum_sq - neighbor_sum ** 2
        
        # Clamp to avoid negative variance due to numerical issues
        return torch.clamp(variance, min=0)
    
    def update_confidence(
        self,
        state: torch.Tensor,
        prev_state: torch.Tensor,
        prev_confidence: torch.Tensor
    ) -> torch.Tensor:
        """
        Update confidence with exponential moving average for smooth evolution.
        
        Args:
            state: Current state [B, C, H, W]
            prev_state: Previous state [B, C, H, W]
            prev_confidence: Previous confidence [B, 3, H, W]
            
        Returns:
            Updated confidence [B, 3, H, W]
        """
        # Compute new confidence
        new_confidence = self.compute_confidence(state, prev_state)
        
        # EMA update for smooth evolution
        momentum = torch.clamp(self.confidence_momentum, 0.5, 0.99)
        updated_confidence = momentum * prev_confidence + (1 - momentum) * new_confidence
        
        return updated_confidence
    
    def compute_trust_weights(
        self,
        state: torch.Tensor,
        confidence: torch.Tensor,
        direction: str = "all"
    ) -> torch.Tensor:
        """
        Compute trust weights for gap junction communication.
        
        Trust is high when:
        - Neighbor has high confidence
        - Neighbor's signals are consistent with mine
        - Neighbor is well-established (not recently damaged)
        
        Args:
            state: Current state [B, C, H, W]
            confidence: Confidence values [B, 3, H, W]
            direction: Which neighbors ("all", "up", "down", "left", "right")
            
        Returns:
            Trust weights [B, 1, H, W] or [B, 4, H, W] if direction="all"
        """
        # Ensure BCHW format
        if state.dim() == 4 and state.shape[1] != self.state_dim:
            state = state.permute(0, 3, 1, 2)
        
        B, C, H, W = state.shape
        
        # Extract relevant state features for trust computation
        Vm = state[:, self.vm_idx:self.vm_idx+1]
        Vm_target = state[:, self.vm_target_idx:self.vm_target_idx+1]
        Gap = state[:, self.gap_idx:self.gap_idx+1]
        alpha = state[:, self.alpha_idx:self.alpha_idx+1]
        
        # My confidence (average across confidence types)
        my_confidence = confidence.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        
        if direction == "all":
            kernels = [self.kernel_up, self.kernel_down, 
                      self.kernel_left, self.kernel_right]
        else:
            kernel_map = {
                "up": self.kernel_up,
                "down": self.kernel_down,
                "left": self.kernel_left,
                "right": self.kernel_right
            }
            kernels = [kernel_map[direction]]
        
        trust_weights = []
        
        for kernel in kernels:
            # Get neighbor values
            neighbor_Vm = F.conv2d(Vm, kernel, padding=1)
            neighbor_confidence = F.conv2d(my_confidence, kernel, padding=1)
            neighbor_alpha = F.conv2d(alpha, kernel, padding=1)
            
            # Signal agreement: how similar is neighbor's Vm to mine
            vm_diff = torch.abs(Vm - neighbor_Vm)
            agreement = torch.exp(-vm_diff * 2)  # [B, 1, H, W]
            
            # Combine features for trust network
            # State features: Vm, Vm_target, Gap, alpha, vm_diff, neighbor_Vm
            features = torch.cat([
                Vm, Vm_target, Gap, alpha,
                vm_diff, neighbor_Vm, neighbor_alpha,
                (Vm - Vm_target).abs()  # My deviation from target
            ], dim=1)  # [B, 8, H, W]
            
            # Trust network input
            trust_input = torch.cat([
                features,                              # [B, 8, H, W]
                confidence,                            # [B, 3, H, W] my confidence
                neighbor_confidence.expand(-1, 3, -1, -1),  # [B, 3, H, W] neighbor confidence
                agreement                              # [B, 1, H, W] signal agreement
            ], dim=1)  # [B, 15, H, W]
            
            # Compute trust weight
            trust = self.trust_net(trust_input)  # [B, 1, H, W]
            
            # Modulate by neighbor existence (no trust in empty cells)
            trust = trust * torch.sigmoid(neighbor_alpha * 10 - 5)
            
            trust_weights.append(trust)
        
        if direction == "all":
            return torch.cat(trust_weights, dim=1)  # [B, 4, H, W]
        return trust_weights[0]  # [B, 1, H, W]
    
    def modulated_gap_junction_current(
        self,
        Vm: torch.Tensor,
        Gap: torch.Tensor,
        confidence: torch.Tensor,
        state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute gap junction current modulated by trust weights.
        
        Standard: I = G * (V_neighbor - V_self)
        Modulated: I = G * trust * (V_neighbor - V_self)
        
        High-confidence neighbors contribute more to the current;
        wounded/unstable cells defer to their confident neighbors.
        
        Args:
            Vm: Membrane potential [B, 1, H, W]
            Gap: Gap junction conductance [B, 1, H, W]
            confidence: Confidence values [B, 3, H, W]
            state: Full state (optional, for trust computation)
            
        Returns:
            Modulated gap junction current [B, 1, H, W]
        """
        B, _, H, W = Vm.shape
        
        # Compute trust weights for all directions
        if state is not None:
            trust_weights = self.compute_trust_weights(state, confidence, direction="all")
        else:
            # Default to confidence-based trust without full state
            trust_weights = confidence.mean(dim=1, keepdim=True).expand(-1, 4, -1, -1)
        
        # Get neighbor Vm values
        kernels = [self.kernel_up, self.kernel_down, 
                  self.kernel_left, self.kernel_right]
        
        total_current = torch.zeros_like(Vm)
        
        for i, kernel in enumerate(kernels):
            neighbor_Vm = F.conv2d(Vm, kernel, padding=1)
            neighbor_Gap = F.conv2d(Gap, kernel, padding=1)
            
            # Effective conductance (geometric mean of both cells' gap expression)
            G_effective = torch.sqrt(Gap * neighbor_Gap + 1e-8)
            
            # Trust weight for this direction
            trust = trust_weights[:, i:i+1]
            
            # Modulated current
            current = G_effective * trust * (neighbor_Vm - Vm)
            total_current = total_current + current
        
        return total_current
    
    def forward(
        self,
        state: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        prev_confidence: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute confidence and modulated gap junction current.
        
        Args:
            state: Current state [B, C, H, W] or [B, H, W, C]
            prev_state: Previous state (for stability calculation)
            prev_confidence: Previous confidence (for EMA update)
            
        Returns:
            Tuple of (confidence [B, 3, H, W], modulated_current [B, 1, H, W])
        """
        # Ensure BCHW format
        if state.dim() == 4 and state.shape[1] != self.state_dim:
            state = state.permute(0, 3, 1, 2)
            if prev_state is not None:
                prev_state = prev_state.permute(0, 3, 1, 2)
        
        # Compute or update confidence
        if prev_confidence is not None and prev_state is not None:
            confidence = self.update_confidence(state, prev_state, prev_confidence)
        else:
            confidence = self.compute_confidence(state, prev_state)
        
        # Extract bioelectric channels
        Vm = state[:, self.vm_idx:self.vm_idx+1]
        Gap = state[:, self.gap_idx:self.gap_idx+1]
        
        # Compute modulated gap junction current
        modulated_current = self.modulated_gap_junction_current(
            Vm, Gap, confidence, state
        )
        
        return confidence, modulated_current
    
    def apply_to_state(
        self,
        state: torch.Tensor,
        confidence: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply computed confidence to the state's confidence channels.
        
        Args:
            state: State tensor [B, C, H, W]
            confidence: Computed confidence [B, 3, H, W]
            
        Returns:
            State with updated confidence channels [B, C, H, W]
        """
        state = state.clone()
        state[:, self.confidence_start:self.confidence_end] = confidence
        return state


class ConfidenceVisualizer:
    """
    Utilities for visualizing confidence maps.
    
    Useful for understanding what the DPM is learning and debugging.
    """
    
    @staticmethod
    def confidence_to_rgb(confidence: torch.Tensor) -> torch.Tensor:
        """
        Convert 3-channel confidence to RGB for visualization.
        
        Position -> Red
        Signal -> Green
        State -> Blue
        
        Args:
            confidence: [B, 3, H, W] confidence tensor
            
        Returns:
            RGB tensor [B, 3, H, W]
        """
        return confidence.clamp(0, 1)
    
    @staticmethod
    def aggregate_confidence(confidence: torch.Tensor) -> torch.Tensor:
        """
        Compute aggregate confidence (geometric mean).
        
        Args:
            confidence: [B, 3, H, W] confidence tensor
            
        Returns:
            Aggregate confidence [B, 1, H, W]
        """
        return (confidence.prod(dim=1, keepdim=True) + 1e-8) ** (1/3)
    
    @staticmethod
    def confidence_map(
        confidence: torch.Tensor,
        mode: str = "aggregate"
    ) -> torch.Tensor:
        """
        Generate a visualization-ready confidence map.
        
        Args:
            confidence: [B, 3, H, W] confidence tensor
            mode: "aggregate", "position", "signal", "state", or "rgb"
            
        Returns:
            Visualization tensor [B, 1, H, W] or [B, 3, H, W]
        """
        if mode == "aggregate":
            return ConfidenceVisualizer.aggregate_confidence(confidence)
        elif mode == "position":
            return confidence[:, ConfidenceChannel.POSITION:ConfidenceChannel.POSITION+1]
        elif mode == "signal":
            return confidence[:, ConfidenceChannel.SIGNAL:ConfidenceChannel.SIGNAL+1]
        elif mode == "state":
            return confidence[:, ConfidenceChannel.STATE:ConfidenceChannel.STATE+1]
        elif mode == "rgb":
            return ConfidenceVisualizer.confidence_to_rgb(confidence)
        else:
            raise ValueError(f"Unknown mode: {mode}")


class TrustModulatedGapJunction(nn.Module):
    """
    Drop-in replacement for GapJunctionModule that incorporates DPM.
    
    Wraps the standard gap junction dynamics with confidence-weighted
    communication from DPM.
    """
    
    def __init__(
        self,
        state_dim: int = 32,
        G0_max: float = 1.0,
        V0: float = 0.26,
        hidden_dim: int = 32,
        device: str = "cpu"
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.device = device
        
        # DPM for confidence-weighted communication
        self.dpm = DynamicPrecisionModulation(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            device=device
        )
        
        # Voltage-dependent conductance parameters
        if True:  # Always learnable in this version
            self.G0_max = nn.Parameter(torch.tensor(G0_max))
            self.V0 = nn.Parameter(torch.tensor(V0))
        
        self.to(device)
    
    def compute_voltage_dependent_conductance(
        self,
        Vm_i: torch.Tensor,
        Vm_j: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute voltage-dependent gap junction conductance.
        
        G_ij = 2 * G0 / (1 + cosh((V_i - V_j) / V0))
        """
        delta_V = Vm_i - Vm_j
        G_voltage = 2 * self.G0_max / (1 + torch.cosh(delta_V / (self.V0 + 1e-6)))
        return G_voltage
    
    def forward(
        self,
        state: torch.Tensor,
        prev_state: Optional[torch.Tensor] = None,
        prev_confidence: Optional[torch.Tensor] = None,
        dt: float = 0.1
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute trust-modulated gap junction Vm update.
        
        Args:
            state: Current state [B, C, H, W]
            prev_state: Previous state (optional)
            prev_confidence: Previous confidence (optional)
            dt: Time step
            
        Returns:
            Tuple of (dVm [B, 1, H, W], confidence [B, 3, H, W])
        """
        # Ensure BCHW format
        if state.dim() == 4 and state.shape[1] != self.state_dim:
            state = state.permute(0, 3, 1, 2)
        
        # Get confidence and modulated current from DPM
        confidence, modulated_current = self.dpm(
            state, prev_state, prev_confidence
        )
        
        # Apply voltage-dependent scaling
        Vm = state[:, self.dpm.vm_idx:self.dpm.vm_idx+1]
        
        # Scale current by dt (assuming unit capacitance)
        dVm = modulated_current * dt
        
        return dVm, confidence
