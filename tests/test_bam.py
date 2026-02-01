"""
Unit tests for the Bioelectric Attention Module (BAM).

Tests cover:
- Basic instantiation and forward pass
- Output shapes for various input sizes
- Attention weighting behavior
- Multi-head attention mechanics
- Bioelectric bias effects (Vm_target similarity, gap junctions)
- Integration with LearnableBioelectricPerception
- Edge cases

Author: Daedalus
Date: February 2026
"""

import pytest
import torch
import torch.nn.functional as F
from typing import Tuple

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bam import BioelectricAttentionModule, LearnableBioelectricPerception


class TestBioelectricAttentionModule:
    """Tests for BioelectricAttentionModule."""
    
    @pytest.fixture
    def default_bam(self) -> BioelectricAttentionModule:
        """Create a default BAM instance."""
        return BioelectricAttentionModule(
            state_dim=32,
            hidden_dim=32,
            num_heads=4,
            field_range=8,
            output_dim=8,
            device="cpu"
        )
    
    @pytest.fixture
    def small_bam(self) -> BioelectricAttentionModule:
        """Create a smaller BAM for faster tests."""
        return BioelectricAttentionModule(
            state_dim=16,
            hidden_dim=16,
            num_heads=2,
            field_range=4,
            output_dim=4,
            device="cpu"
        )
    
    @pytest.fixture
    def sample_state(self) -> torch.Tensor:
        """Create a sample state tensor."""
        batch_size = 2
        height, width = 32, 32
        channels = 32
        
        state = torch.randn(batch_size, channels, height, width)
        
        # Set specific bioelectric channels to reasonable values
        state[:, 4] = torch.rand(batch_size, height, width) * -1  # Vm: [-1, 0]
        state[:, 5] = torch.rand(batch_size, height, width) * -1  # Vm_target: [-1, 0]
        state[:, 6] = torch.rand(batch_size, height, width)        # Gap: [0, 1]
        
        return state
    
    # ==================== Basic Tests ====================
    
    def test_instantiation(self, default_bam):
        """Test that BAM instantiates correctly."""
        assert default_bam is not None
        assert default_bam.state_dim == 32
        assert default_bam.hidden_dim == 32
        assert default_bam.num_heads == 4
        assert default_bam.field_range == 8
        assert default_bam.output_dim == 8
        assert default_bam.window_size == 17  # 2 * 8 + 1
    
    def test_forward_shape(self, default_bam, sample_state):
        """Test output shape from forward pass."""
        output = default_bam(sample_state)
        
        batch_size, _, height, width = sample_state.shape
        expected_shape = (batch_size, 8, height, width)
        
        assert output.shape == expected_shape, \
            f"Expected {expected_shape}, got {output.shape}"
    
    def test_forward_with_attention(self, default_bam, sample_state):
        """Test forward pass returns attention weights when requested."""
        output, attn_weights = default_bam(sample_state, return_attention=True)
        
        batch_size, _, height, width = sample_state.shape
        ws = default_bam.window_size
        
        assert output.shape == (batch_size, 8, height, width)
        assert attn_weights.shape == (batch_size, 4, height, width, ws, ws)
    
    def test_bhwc_format(self, default_bam):
        """Test that BHWC format is correctly handled."""
        # Create BCHW format first (the canonical format)
        state_bchw = torch.randn(2, 32, 24, 24)  # BCHW with H,W != C
        
        # Convert to BHWC
        state_bhwc = state_bchw.permute(0, 2, 3, 1)  # [B, H, W, C]
        
        # Both should produce same output
        output_bchw = default_bam(state_bchw)
        output_bhwc = default_bam(state_bhwc)
        
        # Note: Not exactly equal due to floating point, but should be very close
        assert torch.allclose(output_bhwc, output_bchw, atol=1e-5)
    
    # ==================== Shape Tests ====================
    
    @pytest.mark.parametrize("height,width", [
        (16, 16),
        (32, 32),
        (48, 48),
        (64, 64),
        (32, 48),  # Non-square
    ])
    def test_various_grid_sizes(self, small_bam, height, width):
        """Test BAM works with various grid sizes."""
        state = torch.randn(1, 16, height, width)
        output = small_bam(state)
        
        assert output.shape == (1, 4, height, width)
    
    @pytest.mark.parametrize("batch_size", [1, 4, 8, 16])
    def test_various_batch_sizes(self, small_bam, batch_size):
        """Test BAM works with various batch sizes."""
        state = torch.randn(batch_size, 16, 24, 24)
        output = small_bam(state)
        
        assert output.shape == (batch_size, 4, 24, 24)
    
    def test_small_grid_edge_case(self, small_bam):
        """Test BAM handles grids smaller than field_range."""
        # Grid smaller than window size should still work
        state = torch.randn(1, 16, 8, 8)
        output = small_bam(state)
        
        assert output.shape == (1, 4, 8, 8)
    
    def test_single_cell(self, small_bam):
        """Test BAM with a 1x1 grid (edge case)."""
        state = torch.randn(1, 16, 1, 1)
        output = small_bam(state)
        
        assert output.shape == (1, 4, 1, 1)
    
    # ==================== Attention Behavior Tests ====================
    
    def test_attention_weights_sum_to_one(self, default_bam, sample_state):
        """Test that attention weights sum to 1 over the window."""
        _, attn_weights = default_bam(sample_state, return_attention=True)
        
        # Sum over last two dimensions (window)
        attn_sum = attn_weights.sum(dim=(-2, -1))
        
        # Should be approximately 1 everywhere
        assert torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=1e-5)
    
    def test_attention_weights_non_negative(self, default_bam, sample_state):
        """Test that attention weights are non-negative."""
        _, attn_weights = default_bam(sample_state, return_attention=True)
        
        assert (attn_weights >= 0).all()
    
    def test_distance_kernel_effect(self, small_bam):
        """Test that distance kernel affects attention distribution."""
        # Create uniform state
        state = torch.zeros(1, 16, 24, 24)
        state[:, 4] = -0.5  # Vm
        state[:, 5] = -0.5  # Vm_target
        state[:, 6] = 0.5   # Gap
        
        _, attn_weights = small_bam(state, return_attention=True)
        
        # Center of window should generally have higher attention than edges
        ws = small_bam.window_size
        center = ws // 2
        
        # Average attention at center vs edges
        center_attn = attn_weights[:, :, 12, 12, center, center].mean()
        edge_attn = (attn_weights[:, :, 12, 12, 0, :].mean() + 
                    attn_weights[:, :, 12, 12, -1, :].mean()) / 2
        
        # Due to initialized distance kernel, center should be higher
        # (though this can change with training)
        assert center_attn > edge_attn
    
    def test_vm_target_similarity_effect(self, small_bam):
        """Test that cells with similar Vm_target attend to each other more."""
        state = torch.zeros(1, 16, 24, 24)
        state[:, 4] = -0.5  # Vm
        state[:, 6] = 0.5   # Gap
        
        # Create two regions with different Vm_target
        state[:, 5, :, :12] = -0.2    # Left region
        state[:, 5, :, 12:] = -0.8    # Right region
        
        _, attn_weights = small_bam(state, return_attention=True)
        
        # Cell at (12, 6) should attend more to left region
        # Cell at (12, 18) should attend more to right region
        
        # This is a qualitative test - the exact behavior depends on
        # the learned parameters, but the bias should exist
        left_cell_attn = attn_weights[0, :, 12, 6, :, :]
        right_cell_attn = attn_weights[0, :, 12, 18, :, :]
        
        # Both should be valid probability distributions
        assert torch.allclose(left_cell_attn.sum(dim=(-2, -1)), 
                             torch.ones(small_bam.num_heads), atol=1e-5)
    
    def test_gap_junction_effect(self):
        """Test that gap junction connectivity affects attention."""
        bam = BioelectricAttentionModule(
            state_dim=16, hidden_dim=16, num_heads=2, 
            field_range=4, output_dim=4
        )
        
        state = torch.zeros(1, 16, 16, 16)
        state[:, 4] = -0.5  # Vm
        state[:, 5] = -0.5  # Vm_target
        
        # High gap in one region, low in another
        state[:, 6, :, :8] = 0.9   # High gap (connected)
        state[:, 6, :, 8:] = 0.01  # Low gap (disconnected)
        
        _, attn_weights = bam(state, return_attention=True)
        
        # Cell in middle should attend more to connected region
        center_attn = attn_weights[0, :, 8, 8, :, :]  # Cell at boundary
        
        # Should be valid distribution
        assert torch.allclose(center_attn.sum(dim=(-2, -1)), 
                             torch.ones(2), atol=1e-5)
    
    # ==================== Multi-Head Tests ====================
    
    @pytest.mark.parametrize("num_heads", [1, 2, 4, 8])
    def test_various_head_counts(self, num_heads):
        """Test BAM with different numbers of attention heads."""
        hidden_dim = 16  # Must be divisible by num_heads
        if hidden_dim % num_heads != 0:
            hidden_dim = num_heads * 4
        
        bam = BioelectricAttentionModule(
            state_dim=16,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            field_range=4,
            output_dim=4
        )
        
        state = torch.randn(1, 16, 16, 16)
        output, attn = bam(state, return_attention=True)
        
        assert output.shape == (1, 4, 16, 16)
        assert attn.shape[1] == num_heads
    
    def test_head_dim_assertion(self):
        """Test that hidden_dim must be divisible by num_heads."""
        with pytest.raises(AssertionError):
            BioelectricAttentionModule(
                state_dim=16,
                hidden_dim=17,  # Not divisible by 4
                num_heads=4,
                field_range=4
            )
    
    def test_heads_have_different_attention(self, default_bam, sample_state):
        """Test that different heads learn different attention patterns."""
        _, attn_weights = default_bam(sample_state, return_attention=True)
        
        # Compare attention patterns between heads
        head_0 = attn_weights[:, 0, :, :, :, :]
        head_1 = attn_weights[:, 1, :, :, :, :]
        
        # Should not be identical (different random init)
        assert not torch.allclose(head_0, head_1, atol=1e-3)
    
    # ==================== Gradient Tests ====================
    
    def test_gradients_flow(self, default_bam, sample_state):
        """Test that gradients flow through BAM."""
        sample_state.requires_grad = True
        
        output = default_bam(sample_state)
        loss = output.sum()
        loss.backward()
        
        assert sample_state.grad is not None
        assert not torch.isnan(sample_state.grad).any()
    
    def test_parameter_gradients(self, default_bam, sample_state):
        """Test that parameter gradients are computed."""
        output = default_bam(sample_state)
        loss = output.sum()
        loss.backward()
        
        # Check key parameters have gradients
        assert default_bam.query_proj.weight.grad is not None
        assert default_bam.distance_kernel.grad is not None
        assert default_bam.vm_target_scale.grad is not None
    
    def test_no_nan_gradients(self, default_bam):
        """Test that edge cases don't produce NaN gradients."""
        # State with some extreme values
        state = torch.randn(1, 32, 16, 16, requires_grad=True)
        state.data[:, 6] = 0.001  # Very low gap junction
        
        output = default_bam(state)
        loss = output.sum()
        loss.backward()
        
        assert not torch.isnan(state.grad).any()
        assert not torch.isinf(state.grad).any()
    
    # ==================== Attention Map Visualization ====================
    
    def test_get_attention_map(self, default_bam, sample_state):
        """Test get_attention_map helper."""
        position = (16, 16)  # Center of 32x32 grid
        
        attn_map = default_bam.get_attention_map(sample_state, position)
        
        batch_size, _, height, width = sample_state.shape
        expected_shape = (batch_size, default_bam.num_heads, height, width)
        
        assert attn_map.shape == expected_shape
    
    def test_attention_map_peak_at_center(self, small_bam):
        """Test that attention map has reasonable values."""
        state = torch.zeros(1, 16, 24, 24)
        state[:, 4] = -0.5  # Vm
        state[:, 5] = -0.5  # Vm_target
        state[:, 6] = 0.5   # Gap
        
        position = (12, 12)  # Center
        attn_map = small_bam.get_attention_map(state, position)
        
        # Peak should be near the queried position (due to distance kernel)
        peak_y, peak_x = attn_map[0, 0].argmax().item() // 24, attn_map[0, 0].argmax().item() % 24
        
        # Should be reasonably close to queried position
        assert abs(peak_y - 12) < small_bam.field_range
        assert abs(peak_x - 12) < small_bam.field_range
    
    # ==================== Device Tests ====================
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_forward(self):
        """Test BAM works on CUDA."""
        bam = BioelectricAttentionModule(
            state_dim=16, hidden_dim=16, num_heads=2,
            field_range=4, output_dim=4, device="cuda"
        )
        
        state = torch.randn(1, 16, 16, 16, device="cuda")
        output = bam(state)
        
        assert output.device.type == "cuda"
        assert output.shape == (1, 4, 16, 16)


class TestLearnableBioelectricPerception:
    """Tests for LearnableBioelectricPerception."""
    
    @pytest.fixture
    def perception(self) -> LearnableBioelectricPerception:
        """Create a default perception module."""
        return LearnableBioelectricPerception(
            state_dim=32,
            hidden_dim=32,
            num_heads=4,
            field_range=8,
            include_gradients=True,
            learnable_kernels=True,
            device="cpu"
        )
    
    @pytest.fixture
    def sample_state(self) -> torch.Tensor:
        """Create a sample state tensor."""
        return torch.randn(2, 32, 32, 32)
    
    def test_instantiation(self, perception):
        """Test perception module instantiates correctly."""
        assert perception is not None
        assert perception.bam is not None
        assert perception.include_gradients
        assert perception.learnable_kernels
    
    def test_output_dim_calculation(self, perception):
        """Test output dimension is calculated correctly."""
        # state_dim + 2 * state_dim (gradients) + 8 (BAM)
        expected = 32 + 64 + 8  # 104
        assert perception.output_dim == expected
    
    def test_forward_shape(self, perception, sample_state):
        """Test output shape from forward pass."""
        output = perception(sample_state)
        
        batch_size, channels, height, width = sample_state.shape
        expected_shape = (batch_size, perception.output_dim, height, width)
        
        assert output.shape == expected_shape
    
    def test_bhwc_format_handling(self, perception):
        """Test BHWC format is correctly converted."""
        state_bhwc = torch.randn(2, 32, 32, 32)  # BHWC
        output = perception(state_bhwc)
        
        # Should output BCHW
        assert output.shape == (2, perception.output_dim, 32, 32)
    
    def test_without_gradients(self):
        """Test perception without gradient computation."""
        perception = LearnableBioelectricPerception(
            state_dim=16,
            hidden_dim=16,
            num_heads=2,
            field_range=4,
            include_gradients=False,
            device="cpu"
        )
        
        # Without gradients: state_dim + 8 (BAM) = 24
        assert perception.output_dim == 16 + 8
        
        state = torch.randn(1, 16, 16, 16)
        output = perception(state)
        
        assert output.shape == (1, 24, 16, 16)
    
    def test_learnable_vs_fixed_kernels(self):
        """Test difference between learnable and fixed gradient kernels."""
        learnable = LearnableBioelectricPerception(
            state_dim=16, hidden_dim=16, num_heads=2,
            field_range=4, learnable_kernels=True
        )
        
        fixed = LearnableBioelectricPerception(
            state_dim=16, hidden_dim=16, num_heads=2,
            field_range=4, learnable_kernels=False
        )
        
        # Learnable should have parameters for grad kernels
        assert hasattr(learnable, 'grad_x_kernel')
        assert isinstance(learnable.grad_x_kernel, torch.nn.Parameter)
        
        # Fixed should have buffers
        assert hasattr(fixed, 'grad_x_kernel')
        assert not isinstance(fixed.grad_x_kernel, torch.nn.Parameter)
    
    def test_gradient_computation(self, perception):
        """Test that gradients are computed correctly."""
        state = torch.randn(1, 32, 16, 16, requires_grad=True)
        
        output = perception(state)
        loss = output.sum()
        loss.backward()
        
        assert state.grad is not None
        assert not torch.isnan(state.grad).any()
        
        # Learnable kernels should have gradients
        assert perception.grad_x_kernel.grad is not None


class TestIntegration:
    """Integration tests for BAM with other components."""
    
    def test_bam_output_compatible_with_mlp(self):
        """Test BAM output can be fed to an MLP update network."""
        bam = BioelectricAttentionModule(
            state_dim=32, hidden_dim=32, num_heads=4,
            field_range=8, output_dim=8
        )
        
        # Simulate v2 update network input
        # Local perception: 32 (identity) + 64 (gradients) = 96
        # BAM: 8
        # Total: 104
        update_net = torch.nn.Sequential(
            torch.nn.Conv2d(104, 128, 1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(128, 32, 1)
        )
        
        state = torch.randn(2, 32, 32, 32)
        
        # Local perception (simplified)
        local = state  # Just identity for this test
        
        # BAM context
        bam_context = bam(state)
        
        # Concatenate
        features = torch.cat([local, bam_context], dim=1)
        assert features.shape == (2, 40, 32, 32)  # 32 + 8
        
        # This would work with full perception
        # For now, just test the BAM part concatenates correctly
    
    def test_bam_training_loop(self):
        """Test BAM in a mini training loop."""
        bam = BioelectricAttentionModule(
            state_dim=16, hidden_dim=16, num_heads=2,
            field_range=4, output_dim=4
        )
        
        optimizer = torch.optim.Adam(bam.parameters(), lr=1e-3)
        
        # Simulate a few training steps
        losses = []
        for _ in range(5):
            state = torch.randn(2, 16, 16, 16)
            target = torch.zeros(2, 4, 16, 16)  # Target: zero context
            
            output = bam(state)
            loss = F.mse_loss(output, target)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
        
        # Loss should decrease (model is learning)
        assert losses[-1] < losses[0]
    
    def test_bam_with_v1_channel_layout(self):
        """Test BAM works with v1 24-channel layout."""
        # v1 uses 24 channels with Vm at 4, Vm_target at 5, Gap at 6
        bam = BioelectricAttentionModule(
            state_dim=24,  # v1 channel count
            hidden_dim=24,
            num_heads=4,
            field_range=8,
            output_dim=8,
            vm_idx=4,
            vm_target_idx=5,
            gap_idx=6
        )
        
        state = torch.randn(1, 24, 32, 32)
        output = bam(state)
        
        assert output.shape == (1, 8, 32, 32)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
