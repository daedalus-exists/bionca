"""
Gap Junction Module

Implements voltage-dependent gap junction dynamics based on
Cervera et al. (2022) and Levin's bioelectric framework.

Key insight: Gap junctions are electrical synapses that allow
direct voltage coupling between cells. Their conductance depends
on the voltage difference between connected cells.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class GapJunctionModule(nn.Module):
    """
    Voltage-dependent gap junction communication.
    
    Based on: Cervera, J., Levin, M., Mafe, S. (2022)
    "A computational model of organism development and carcinogenesis"
    
    The conductance between cells i and j is:
    G_ij = 2 * G0 / (1 + cosh((V_i - V_j) / V0))
    
    When voltages are similar: high conductance (cells coupled)
    When voltages differ: low conductance (cells decoupled)
    """
    
    def __init__(
        self,
        G0_max: float = 1.0,
        V0: float = 0.26,  # Normalized (~26mV thermal voltage)
        learnable: bool = True,
        device: str = "cpu"
    ):
        super().__init__()
        
        if learnable:
            self.G0_max = nn.Parameter(torch.tensor(G0_max))
            self.V0 = nn.Parameter(torch.tensor(V0))
        else:
            self.register_buffer("G0_max", torch.tensor(G0_max))
            self.register_buffer("V0", torch.tensor(V0))
        
        self.device = device
        
        # Neighbor offsets for 4-connectivity (von Neumann neighborhood)
        self.neighbor_offsets = [
            (0, 1),   # right
            (0, -1),  # left
            (1, 0),   # down
            (-1, 0),  # up
        ]
        
        self.to(device)
    
    def compute_conductance(
        self,
        vm_i: torch.Tensor,
        vm_j: torch.Tensor,
        gap_i: torch.Tensor,
        gap_j: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute gap junction conductance between cell i and j.
        
        Args:
            vm_i: Membrane potential of cell i
            vm_j: Membrane potential of cell j
            gap_i: Gap junction expression of cell i
            gap_j: Gap junction expression of cell j
            
        Returns:
            Conductance tensor
        """
        # Voltage-dependent component
        delta_V = vm_i - vm_j
        G_voltage = 2 * self.G0_max / (1 + torch.cosh(delta_V / (self.V0 + 1e-6)))
        
        # Cell-specific gap junction expression
        # Conductance is limited by the cell with lower expression
        G_expression = (gap_i * gap_j) / (gap_i + gap_j + 1e-6) * 2
        
        return G_voltage * G_expression
    
    def compute_current(
        self,
        vm: torch.Tensor,
        gap: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute total gap junction current for each cell.
        
        Uses 4-connected neighborhood (von Neumann).
        
        Args:
            vm: Membrane potential grid [batch, height, width]
            gap: Gap junction expression grid [batch, height, width]
            
        Returns:
            Current grid [batch, height, width]
        """
        batch, height, width = vm.shape
        total_current = torch.zeros_like(vm)
        
        for dy, dx in self.neighbor_offsets:
            # Shift grid to get neighbor values
            vm_neighbor = self._shift(vm, dy, dx)
            gap_neighbor = self._shift(gap, dy, dx)
            
            # Compute conductance to this neighbor
            G_ij = self.compute_conductance(vm, vm_neighbor, gap, gap_neighbor)
            
            # Compute current: I = G * (V_j - V_i)
            current = G_ij * (vm_neighbor - vm)
            
            total_current = total_current + current
        
        return total_current
    
    def _shift(
        self,
        x: torch.Tensor,
        dy: int,
        dx: int
    ) -> torch.Tensor:
        """Shift tensor with zero padding."""
        if dy > 0:
            x = F.pad(x[:, :-dy, :], (0, 0, dy, 0))
        elif dy < 0:
            x = F.pad(x[:, -dy:, :], (0, 0, 0, -dy))
        
        if dx > 0:
            x = F.pad(x[:, :, :-dx], (dx, 0, 0, 0))
        elif dx < 0:
            x = F.pad(x[:, :, -dx:], (0, -dx, 0, 0))
        
        return x
    
    def forward(
        self,
        vm: torch.Tensor,
        gap: torch.Tensor,
        dt: float = 0.1
    ) -> torch.Tensor:
        """
        Compute Vm update due to gap junction currents.
        
        dVm/dt = I_gap / C
        
        Args:
            vm: Membrane potential [batch, height, width]
            gap: Gap junction expression [batch, height, width]
            dt: Time step
            
        Returns:
            Vm change due to gap junctions
        """
        current = self.compute_current(vm, gap)
        # Assume unit capacitance
        dvm = current * dt
        return dvm


class IonChannelModule(nn.Module):
    """
    Simple ion channel dynamics.
    
    Models polarizing and depolarizing channels following
    Hodgkin-Huxley-style gating.
    """
    
    def __init__(
        self,
        E_pol: float = -0.7,   # Polarizing equilibrium (-70mV normalized)
        E_dep: float = -0.1,   # Depolarizing equilibrium (-10mV normalized)
        G_pol: float = 1.0,    # Polarizing conductance
        G_dep: float = 1.0,    # Depolarizing conductance
        V_half: float = -0.4,  # Half-activation voltage
        z: float = 2.0,        # Gating charge
        device: str = "cpu"
    ):
        super().__init__()
        
        self.E_pol = nn.Parameter(torch.tensor(E_pol))
        self.E_dep = nn.Parameter(torch.tensor(E_dep))
        self.G_pol = nn.Parameter(torch.tensor(G_pol))
        self.G_dep = nn.Parameter(torch.tensor(G_dep))
        self.V_half = nn.Parameter(torch.tensor(V_half))
        self.z = nn.Parameter(torch.tensor(z))
        
        self.VT = 0.026  # Thermal voltage (26mV normalized to 1)
        
        self.to(device)
    
    def compute_currents(
        self,
        vm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute polarizing and depolarizing currents.
        
        Based on Cervera et al. equations.
        """
        # Polarizing current (active when depolarized)
        g_pol = 1 / (1 + torch.exp(self.z * (vm + self.V_half) / self.VT))
        I_pol = self.G_pol * g_pol * (vm - self.E_pol)
        
        # Depolarizing current (active when polarized)
        g_dep = 1 / (1 + torch.exp(-self.z * (vm + self.V_half) / self.VT))
        I_dep = self.G_dep * g_dep * (vm - self.E_dep)
        
        return I_pol, I_dep
    
    def forward(
        self,
        vm: torch.Tensor,
        dt: float = 0.1
    ) -> torch.Tensor:
        """
        Compute Vm update due to ion channel currents.
        
        Args:
            vm: Membrane potential
            dt: Time step
            
        Returns:
            Vm change due to ion channels
        """
        I_pol, I_dep = self.compute_currents(vm)
        # Currents are outward (positive = hyperpolarizing)
        dvm = -(I_pol + I_dep) * dt
        return dvm


class BioelectricDynamics(nn.Module):
    """
    Combined bioelectric dynamics module.
    
    Integrates:
    - Ion channel currents
    - Gap junction communication
    - Pattern memory (Vm_target)
    """
    
    def __init__(
        self,
        device: str = "cpu"
    ):
        super().__init__()
        
        self.gap_junction = GapJunctionModule(device=device)
        self.ion_channel = IonChannelModule(device=device)
        
        # Memory strength: how strongly Vm drifts to Vm_target
        self.memory_strength = nn.Parameter(torch.tensor(0.1))
        
        self.to(device)
    
    def forward(
        self,
        vm: torch.Tensor,
        vm_target: torch.Tensor,
        gap: torch.Tensor,
        dt: float = 0.1
    ) -> torch.Tensor:
        """
        Compute total Vm dynamics.
        
        dVm/dt = I_channels + I_gap + memory_drift
        """
        # Ion channel contribution
        dvm_channels = self.ion_channel(vm, dt)
        
        # Gap junction contribution  
        dvm_gap = self.gap_junction(vm, gap, dt)
        
        # Memory contribution (drift to target)
        dvm_memory = self.memory_strength * (vm_target - vm) * dt
        
        return dvm_channels + dvm_gap + dvm_memory
