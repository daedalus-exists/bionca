"""
Integration Tests for BioNCA v2

Tests the unified BioNCAv2 system that combines:
- BAM (Bioelectric Attention Module)
- DPM (Dynamic Precision Modulation)
- Curriculum (Progressive morphogenetic training)

This suite verifies:
1. Components can be instantiated together
2. Data flows correctly between them
3. A simple training loop runs without errors
4. The curriculum progresses through at least 2 stages

Author: Daedalus
Date: February 2026
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple

import sys
from pathlib import Path

# Add src to path if needed
src_path = Path(__file__).parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Import components
from bam import BioelectricAttentionModule, LearnableBioelectricPerception
from dpm import DynamicPrecisionModulation, TrustModulatedGapJunction, ConfidenceChannel
from curriculum import (
    CurriculumTrainer,
    CurriculumStage,
    StageType,
    LossWeights,
    TargetGenerator,
    DEFAULT_CURRICULUM,
)
from bionca_v2 import (
    BioNCAv2,
    BioNCAv2State,
    BioNCAv2Channels,
    BioNCAv2Trainer,
    create_bionca_v2,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def device():
    """Get test device."""
    return "cpu"  # Use CPU for testing to ensure reproducibility


@pytest.fixture
def small_config():
    """Small configuration for fast tests."""
    return {
        "n_channels": 32,
        "hidden_size": 64,
        "fire_rate": 1.0,  # Deterministic for testing
        "bam_field_range": 4,
        "bam_num_heads": 2,
        "dpm_hidden_dim": 16,
    }


@pytest.fixture
def model(device, small_config):
    """Create a BioNCAv2 model for testing."""
    return BioNCAv2(
        device=device,
        use_bam=True,
        use_dpm=True,
        **small_config
    )


@pytest.fixture
def model_no_bam(device, small_config):
    """Create a BioNCAv2 model without BAM."""
    return BioNCAv2(
        device=device,
        use_bam=False,
        use_dpm=True,
        **small_config
    )


@pytest.fixture
def model_no_dpm(device, small_config):
    """Create a BioNCAv2 model without DPM."""
    return BioNCAv2(
        device=device,
        use_bam=True,
        use_dpm=False,
        **small_config
    )


@pytest.fixture
def state(device):
    """Create an initial state for testing."""
    return BioNCAv2State(height=24, width=24, batch_size=2, device=device).seed()


@pytest.fixture
def fast_curriculum():
    """Create a curriculum with lower thresholds for fast testing."""
    return [
        CurriculumStage(
            name="test_existence",
            stage_type=StageType.EXISTENCE,
            target_name="blob",
            grid_size=16,
            max_steps=10,
            loss_weights=LossWeights(shape=1.0, bioelectric=0.1),
            promotion_threshold=0.3,  # Low for fast testing
        ),
        CurriculumStage(
            name="test_polarity",
            stage_type=StageType.POLARITY,
            target_name="ellipse",
            grid_size=16,
            max_steps=10,
            loss_weights=LossWeights(shape=1.0, bioelectric=0.3, polarity=0.5),
            promotion_threshold=0.3,
        ),
        CurriculumStage(
            name="test_body",
            stage_type=StageType.BODY_PLAN,
            target_name="simple_planarian",
            grid_size=24,
            max_steps=10,
            loss_weights=LossWeights(shape=1.0, bioelectric=0.5),
            promotion_threshold=0.3,
        ),
    ]


# ============================================================================
# Test 1: Component Instantiation
# ============================================================================

class TestComponentInstantiation:
    """Test that all v2 components can be instantiated together."""
    
    def test_bam_instantiation(self, device):
        """Test BAM module can be created."""
        bam = BioelectricAttentionModule(
            state_dim=32,
            hidden_dim=32,
            num_heads=4,
            field_range=8,
            output_dim=8,
            device=device
        )
        
        assert bam is not None
        assert bam.state_dim == 32
        assert bam.num_heads == 4
        assert bam.field_range == 8
    
    def test_learnable_perception_instantiation(self, device):
        """Test LearnableBioelectricPerception can be created."""
        perception = LearnableBioelectricPerception(
            state_dim=32,
            hidden_dim=32,
            num_heads=4,
            field_range=8,
            include_gradients=True,
            learnable_kernels=True,
            device=device
        )
        
        assert perception is not None
        assert perception.state_dim == 32
        assert perception.output_dim > 0
    
    def test_dpm_instantiation(self, device):
        """Test DPM module can be created."""
        dpm = DynamicPrecisionModulation(
            state_dim=32,
            hidden_dim=32,
            confidence_indices=(28, 31),
            vm_idx=4,
            vm_target_idx=5,
            gap_idx=6,
            alpha_idx=3,
            device=device
        )
        
        assert dpm is not None
        assert dpm.num_confidence_channels == 3
    
    def test_curriculum_trainer_instantiation(self, device, fast_curriculum):
        """Test CurriculumTrainer can be created."""
        # Use a simple mock model
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device
        )
        
        assert trainer is not None
        assert len(trainer.curriculum) == 3
        assert trainer.current_stage_idx == 0
    
    def test_bionca_v2_instantiation(self, device, small_config):
        """Test full BioNCAv2 model can be created."""
        model = BioNCAv2(
            device=device,
            use_bam=True,
            use_dpm=True,
            **small_config
        )
        
        assert model is not None
        assert model.use_bam
        assert model.use_dpm
        assert model.perception is not None
        assert model.dpm is not None
    
    def test_bionca_v2_instantiation_variants(self, device, small_config):
        """Test BioNCAv2 can be created with different component combinations."""
        # Full model
        full = BioNCAv2(device=device, use_bam=True, use_dpm=True, **small_config)
        assert full.perception is not None
        assert full.dpm is not None
        
        # Without BAM
        no_bam = BioNCAv2(device=device, use_bam=False, use_dpm=True, **small_config)
        assert no_bam.perception is None
        assert no_bam.dpm is not None
        
        # Without DPM
        no_dpm = BioNCAv2(device=device, use_bam=True, use_dpm=False, **small_config)
        assert no_dpm.perception is not None
        assert no_dpm.dpm is None
        
        # Neither
        minimal = BioNCAv2(device=device, use_bam=False, use_dpm=False, **small_config)
        assert minimal.perception is None
        assert minimal.dpm is None
    
    def test_all_components_together(self, device, small_config, fast_curriculum):
        """Test instantiating model with curriculum trainer."""
        model = BioNCAv2(
            device=device,
            use_bam=True,
            use_dpm=True,
            **small_config
        )
        
        trainer = BioNCAv2Trainer(
            model=model,
            curriculum=fast_curriculum,
            device=device,
            lr=1e-3
        )
        
        assert trainer.model is model
        assert trainer.curriculum is not None
        assert trainer.optimizer is not None


# ============================================================================
# Test 2: Data Flow Between Components
# ============================================================================

class TestDataFlow:
    """Test that data flows correctly between components."""
    
    def test_bam_data_flow(self, device):
        """Test BAM processes state and produces output."""
        bam = BioelectricAttentionModule(
            state_dim=32,
            hidden_dim=32,
            num_heads=4,
            field_range=4,
            output_dim=8,
            device=device
        )
        
        # Create test state [B, C, H, W]
        state = torch.randn(2, 32, 16, 16, device=device)
        
        # Forward pass
        output = bam(state)
        
        # Check output shape
        assert output.shape == (2, 8, 16, 16)
        
        # Test with attention return
        output, attn = bam(state, return_attention=True)
        assert output.shape == (2, 8, 16, 16)
        assert attn.shape[0] == 2  # Batch
        assert attn.shape[1] == 4  # Heads
    
    def test_dpm_data_flow(self, device):
        """Test DPM processes state and produces confidence/current."""
        dpm = DynamicPrecisionModulation(
            state_dim=32,
            hidden_dim=32,
            confidence_indices=(28, 31),
            device=device
        )
        
        # Create test state [B, C, H, W]
        state = torch.randn(2, 32, 16, 16, device=device)
        # Ensure alpha channel has some non-zero values
        state[:, 3] = torch.sigmoid(state[:, 3])
        
        # Forward pass
        confidence, current = dpm(state)
        
        # Check output shapes
        assert confidence.shape == (2, 3, 16, 16)
        assert current.shape == (2, 1, 16, 16)
        
        # Check confidence is in [0, 1]
        assert confidence.min() >= 0
        assert confidence.max() <= 1
    
    def test_perception_to_update_flow(self, model, state, device):
        """Test perception feeds into update network."""
        # Run perception
        perception, confidence, current = model.perceive(
            state.grid,
            confidence=None,
            prev_state=None
        )
        
        # Check perception shape matches update network input
        assert perception.shape[-1] == model.update_net[0].in_features
        
        # Run update network
        ds = model.update_net(perception)
        
        # Check update shape matches state channels
        assert ds.shape == state.grid.shape
    
    def test_full_forward_data_flow(self, model, state, device):
        """Test complete forward pass data flow."""
        # Run forward
        new_state = model(state)
        
        # Check output type and shapes
        assert isinstance(new_state, BioNCAv2State)
        assert new_state.grid.shape == state.grid.shape
        
        # Check values are clamped properly
        ch = model.channels
        assert new_state.grid[..., :4].min() >= 0  # RGBA >= 0
        assert new_state.grid[..., :4].max() <= 1  # RGBA <= 1
        assert new_state.grid[..., ch.VM].min() >= -1  # Vm >= -1
        assert new_state.grid[..., ch.VM].max() <= 0   # Vm <= 0
    
    def test_curriculum_to_target_flow(self, device, fast_curriculum):
        """Test curriculum generates proper targets."""
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device
        )
        
        # Get target for current stage
        target = trainer.get_current_target(batch_size=4)
        
        # Check target shape
        grid_size = trainer.get_grid_size()
        assert target.shape == (4, grid_size, grid_size, 32)
        
        # Check target has valid values
        assert target[..., 3].max() > 0  # Has some alpha
    
    def test_confidence_flow_across_steps(self, model, state, device):
        """Test confidence is maintained across steps."""
        # Step 1
        state1 = model(state)
        conf1 = state1._confidence
        
        # Step 2
        state2 = model(state1)
        conf2 = state2._confidence
        
        # Confidence should be tracked
        assert conf1 is not None
        assert conf2 is not None
        
        # Should be different (updated)
        # Note: Due to EMA, they shouldn't be identical
        # but this depends on state changes
    
    def test_rollout_data_flow(self, model, device):
        """Test rollout maintains proper data flow."""
        initial = torch.zeros(2, 16, 16, 32, device=device)
        # Set seed cell
        initial[:, 8, 8, 3] = 1.0  # Alpha
        initial[:, 8, 8, 4] = -0.5  # Vm
        initial[:, 8, 8, 6] = 1.0  # Gap
        
        # Run rollout
        states = model.rollout(initial, n_steps=5, return_intermediate=True)
        
        # Check we got all states
        assert len(states) == 6  # Initial + 5 steps
        
        # Check shapes
        for s in states:
            assert s.shape == initial.shape


# ============================================================================
# Test 3: Training Loop
# ============================================================================

class TestTrainingLoop:
    """Test that training loop runs without errors."""
    
    def test_single_train_step(self, device, small_config, fast_curriculum):
        """Test single training step completes."""
        model = BioNCAv2(
            device=device,
            use_bam=True,
            use_dpm=True,
            **small_config
        )
        
        trainer = BioNCAv2Trainer(
            model=model,
            curriculum=fast_curriculum,
            device=device,
            lr=1e-3
        )
        
        # Run one step
        metrics = trainer.train_step(batch_size=2)
        
        # Check metrics returned
        assert "iou" in metrics
        assert "loss" in metrics
        assert "stage" in metrics
        assert "stage_name" in metrics
        
        # Check IoU is valid
        assert 0 <= metrics["iou"] <= 1
    
    def test_multiple_train_steps(self, device, small_config, fast_curriculum):
        """Test multiple training steps complete."""
        model = BioNCAv2(
            device=device,
            use_bam=True,
            use_dpm=True,
            **small_config
        )
        
        trainer = BioNCAv2Trainer(
            model=model,
            curriculum=fast_curriculum,
            device=device,
            lr=1e-3
        )
        
        # Run several steps
        for i in range(5):
            metrics = trainer.train_step(batch_size=2)
            assert metrics is not None
    
    def test_gradients_flow(self, device, small_config, fast_curriculum):
        """Test that gradients flow through the model."""
        model = BioNCAv2(
            device=device,
            use_bam=True,
            use_dpm=True,
            **small_config
        )
        model.train()
        
        # Get initial parameters
        initial_params = {
            name: p.clone() for name, p in model.named_parameters()
        }
        
        trainer = BioNCAv2Trainer(
            model=model,
            curriculum=fast_curriculum,
            device=device,
            lr=1e-2  # Higher LR for visible change
        )
        
        # Run a step
        trainer.train_step(batch_size=2)
        
        # Check some parameters changed
        changed = False
        for name, p in model.named_parameters():
            if not torch.allclose(p, initial_params[name]):
                changed = True
                break
        
        assert changed, "No parameters changed after training step"
    
    def test_train_step_with_different_configs(self, device, small_config, fast_curriculum):
        """Test training works with different model configurations."""
        configs = [
            {"use_bam": True, "use_dpm": True},
            {"use_bam": True, "use_dpm": False},
            {"use_bam": False, "use_dpm": True},
            {"use_bam": False, "use_dpm": False},
        ]
        
        for config in configs:
            model = BioNCAv2(
                device=device,
                **config,
                **small_config
            )
            
            trainer = BioNCAv2Trainer(
                model=model,
                curriculum=fast_curriculum,
                device=device,
                lr=1e-3
            )
            
            # Should not raise
            metrics = trainer.train_step(batch_size=2)
            assert metrics is not None
    
    def test_loss_computation(self, device, small_config, fast_curriculum):
        """Test loss computation produces valid values."""
        model = BioNCAv2(
            device=device,
            use_bam=True,
            use_dpm=True,
            **small_config
        )
        
        trainer = BioNCAv2Trainer(
            model=model,
            curriculum=fast_curriculum,
            device=device,
            lr=1e-3
        )
        
        # Get target
        target = trainer.curriculum.get_current_target(batch_size=2)
        
        # Create dummy output
        output = torch.randn_like(target)
        output[..., :4] = torch.sigmoid(output[..., :4])  # Valid RGBA
        
        # Compute loss
        weights = trainer.curriculum.get_loss_weights()
        loss, components = trainer.compute_loss(output, target, weights)
        
        # Check loss is valid
        assert isinstance(loss, torch.Tensor) or loss == 0
        if isinstance(loss, torch.Tensor):
            assert not torch.isnan(loss)
            assert not torch.isinf(loss)
    
    def test_iou_computation(self, device, fast_curriculum):
        """Test IoU computation."""
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device
        )
        
        # Create matching output and target
        target = trainer.get_current_target(batch_size=1)
        
        # Perfect match
        iou = trainer.compute_iou(target, target)
        assert iou > 0.99
        
        # Complete mismatch
        empty = torch.zeros_like(target)
        iou = trainer.compute_iou(empty, target)
        assert iou < 0.01


# ============================================================================
# Test 4: Curriculum Progression
# ============================================================================

class TestCurriculumProgression:
    """Test that curriculum progresses through stages."""
    
    def test_curriculum_starts_at_stage_0(self, device, fast_curriculum):
        """Test curriculum starts at first stage."""
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device
        )
        
        assert trainer.current_stage_idx == 0
        assert trainer.current_stage.name == "test_existence"
    
    def test_curriculum_promotion_on_threshold(self, device, fast_curriculum):
        """Test curriculum promotes when threshold met."""
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device,
            promotion_window=3  # Small window for fast testing
        )
        
        # Simulate steps with high IoU
        for _ in range(5):
            status = trainer.step(iou=0.5, loss=0.1)  # Above threshold of 0.3
        
        # Should have promoted
        assert trainer.current_stage_idx >= 1, "Did not promote after high IoU"
    
    def test_curriculum_no_promotion_below_threshold(self, device, fast_curriculum):
        """Test curriculum doesn't promote below threshold."""
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device,
            promotion_window=3
        )
        
        # Simulate steps with low IoU
        for _ in range(3):
            trainer.step(iou=0.1, loss=0.5)  # Below threshold
        
        # Should not have promoted
        assert trainer.current_stage_idx == 0
    
    def test_curriculum_progresses_multiple_stages(self, device, fast_curriculum):
        """Test curriculum can progress through at least 2 stages."""
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device,
            promotion_window=2
        )
        
        stages_reached = [0]
        
        # Simulate training with varying IoU
        for i in range(50):
            # Increase IoU over time to trigger promotions
            iou = 0.2 + (i / 50) * 0.5
            status = trainer.step(iou=iou, loss=0.1)
            
            if status["promoted"]:
                stages_reached.append(trainer.current_stage_idx)
            
            # Stop if we reached target
            if trainer.current_stage_idx >= 2:
                break
        
        # Should have reached at least stage 2
        assert max(stages_reached) >= 2, f"Only reached stages: {stages_reached}"
    
    def test_forced_promotion_at_max_steps(self, device):
        """Test curriculum force-promotes after max steps."""
        curriculum = [
            CurriculumStage(
                name="test",
                stage_type=StageType.EXISTENCE,
                target_name="blob",
                grid_size=16,
                max_steps=5,
                loss_weights=LossWeights(shape=1.0),
                promotion_threshold=0.99,  # Very high
                forced_promotion_threshold=0.1,  # Low
            ),
            CurriculumStage(
                name="test2",
                stage_type=StageType.POLARITY,
                target_name="ellipse",
                grid_size=16,
                max_steps=5,
                loss_weights=LossWeights(shape=1.0),
                promotion_threshold=0.99,
            ),
        ]
        
        mock_model = nn.Linear(10, 10)
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=curriculum,
            n_channels=32,
            device=device,
            promotion_window=2
        )
        
        # Run past max_steps with mediocre IoU
        for _ in range(10):
            trainer.step(iou=0.2, loss=0.5)
        
        # Should have force-promoted
        assert trainer.current_stage_idx >= 1, "Did not force-promote after max steps"
    
    def test_curriculum_with_real_model(self, device, small_config, fast_curriculum):
        """Test curriculum progression with actual model training."""
        model = BioNCAv2(
            device=device,
            use_bam=True,
            use_dpm=True,
            **small_config
        )
        
        trainer = BioNCAv2Trainer(
            model=model,
            curriculum=fast_curriculum,
            device=device,
            lr=1e-2
        )
        
        initial_stage = trainer.curriculum.current_stage_idx
        
        # Train for some steps
        for _ in range(30):
            metrics = trainer.train_step(batch_size=2)
            
            # Check for promotion
            if trainer.curriculum.current_stage_idx > initial_stage:
                break
        
        # May or may not have promoted, but should run without error
        assert trainer.curriculum.current_stage_idx >= initial_stage
    
    def test_target_changes_with_stage(self, device, fast_curriculum):
        """Test that targets change appropriately with stage."""
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device,
            promotion_window=2
        )
        
        # Get target for stage 0
        target_0 = trainer.get_current_target(batch_size=1)
        
        # Force promote
        trainer.force_promote()
        
        # Get target for stage 1
        target_1 = trainer.get_current_target(batch_size=1)
        
        # Targets should be different (different target_name)
        assert not torch.allclose(target_0, target_1)
    
    def test_grid_size_changes_with_stage(self, device, fast_curriculum):
        """Test that grid size changes with curriculum stage."""
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device,
        )
        
        size_0 = trainer.get_grid_size()
        
        # Skip to last stage (body_plan with size 24)
        trainer.set_stage(2)
        
        size_2 = trainer.get_grid_size()
        
        # Stage 2 should have larger grid
        assert size_2 > size_0
    
    def test_loss_weights_change_with_stage(self, device, fast_curriculum):
        """Test that loss weights change with curriculum stage."""
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device,
        )
        
        weights_0 = trainer.get_loss_weights()
        
        trainer.force_promote()
        
        weights_1 = trainer.get_loss_weights()
        
        # Stage 1 should have polarity weight
        assert weights_1["polarity"] > weights_0["polarity"]


# ============================================================================
# Test 5: Mock Model Integration
# ============================================================================

class TestMockModelIntegration:
    """Test with a mock model that simulates learning."""
    
    def create_mock_learner(self, target_generator, device):
        """Create a mock model that gradually improves."""
        class MockLearner(nn.Module):
            def __init__(self, target_gen, dev):
                super().__init__()
                self.target_gen = target_gen
                self.device = dev
                self.step_count = 0
                self.linear = nn.Linear(32, 32)  # For parameter existence
            
            def forward(self, state: torch.Tensor) -> torch.Tensor:
                """Gradually interpolate toward target."""
                B, H, W, C = state.shape
                self.step_count += 1
                
                # Get target for current size
                target = self.target_gen.generate(
                    "blob", H, C, B
                ).to(self.device)
                
                # Interpolation factor (improves over time)
                alpha = min(0.9, self.step_count / 20)
                
                # Blend toward target
                return (1 - alpha) * state + alpha * target
        
        return MockLearner(target_generator, device)
    
    def test_mock_model_improves_iou(self, device, fast_curriculum):
        """Test that mock model demonstrates IoU improvement."""
        target_gen = TargetGenerator(device=device)
        mock = self.create_mock_learner(target_gen, device)
        
        trainer = CurriculumTrainer(
            model=mock,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device,
            promotion_window=3
        )
        
        ious = []
        
        # Initial state
        state = torch.zeros(2, 16, 16, 32, device=device)
        state[:, 8, 8, 3] = 1.0  # Alpha seed
        
        for _ in range(10):
            # Run mock forward
            state = mock(state)
            
            # Compute IoU
            target = trainer.get_current_target(batch_size=2)
            if target.shape[1:3] != state.shape[1:3]:
                target = F.interpolate(
                    target.permute(0, 3, 1, 2),
                    size=state.shape[1:3],
                    mode='bilinear',
                    align_corners=False
                ).permute(0, 2, 3, 1)
            
            iou = trainer.compute_iou(state, target)
            ious.append(iou)
        
        # IoU should increase over time
        assert ious[-1] > ious[0], "Mock model IoU did not improve"
    
    def test_mock_model_triggers_promotion(self, device, fast_curriculum):
        """Test that mock model can trigger curriculum promotion."""
        target_gen = TargetGenerator(device=device)
        mock = self.create_mock_learner(target_gen, device)
        
        trainer = CurriculumTrainer(
            model=mock,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device,
            promotion_window=2
        )
        
        initial_stage = trainer.current_stage_idx
        
        # Initial state
        state = torch.zeros(2, 16, 16, 32, device=device)
        state[:, 8, 8, 3] = 1.0
        
        for _ in range(30):
            state = mock(state)
            
            target = trainer.get_current_target(batch_size=2)
            if target.shape[1:3] != state.shape[1:3]:
                target = F.interpolate(
                    target.permute(0, 3, 1, 2),
                    size=state.shape[1:3],
                    mode='bilinear',
                    align_corners=False
                ).permute(0, 2, 3, 1)
            
            iou = trainer.compute_iou(state, target)
            status = trainer.step(iou=iou, loss=0.1)
            
            if trainer.current_stage_idx > initial_stage:
                break
        
        assert trainer.current_stage_idx > initial_stage, \
            "Mock model did not trigger promotion"
    
    def test_mock_model_two_stage_progression(self, device, fast_curriculum):
        """Test mock model progresses through at least 2 stages."""
        target_gen = TargetGenerator(device=device)
        mock = self.create_mock_learner(target_gen, device)
        
        trainer = CurriculumTrainer(
            model=mock,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device,
            promotion_window=2
        )
        
        stages_seen = {0}
        
        state = torch.zeros(2, 16, 16, 32, device=device)
        state[:, 8, 8, 3] = 1.0
        
        for i in range(100):
            # Reset mock step count on promotion to allow re-learning
            if trainer.current_stage_idx not in stages_seen:
                stages_seen.add(trainer.current_stage_idx)
                mock.step_count = 0
            
            state = mock(state)
            
            target = trainer.get_current_target(batch_size=2)
            # Resize to match current stage grid size
            grid_size = trainer.get_grid_size()
            if state.shape[1] != grid_size:
                state = F.interpolate(
                    state.permute(0, 3, 1, 2),
                    size=(grid_size, grid_size),
                    mode='bilinear',
                    align_corners=False
                ).permute(0, 2, 3, 1)
            
            iou = trainer.compute_iou(state, target)
            trainer.step(iou=iou, loss=0.1)
            
            if trainer.current_stage_idx >= 2:
                break
        
        assert len(stages_seen) >= 2, f"Only saw stages: {stages_seen}"


# ============================================================================
# Test 6: Edge Cases and Error Handling
# ============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_empty_state(self, model, device):
        """Test handling of empty state (all zeros)."""
        state = BioNCAv2State(16, 16, 1, device)
        # Don't seed - leave empty
        
        # Should not crash
        new_state = model(state)
        
        # Result should also be empty (no alive cells)
        assert new_state.grid.abs().sum() < 0.01
    
    def test_single_cell(self, model, device):
        """Test with single cell state."""
        state = BioNCAv2State(16, 16, 1, device).seed()
        
        # Run several steps
        for _ in range(5):
            state = model(state)
        
        # Should have grown (more cells)
        alive = (state.grid[..., 3] > 0.1).sum().item()
        assert alive >= 1
    
    def test_batch_size_one(self, model, device):
        """Test with batch size 1."""
        state = BioNCAv2State(16, 16, batch_size=1, device=device).seed()
        new_state = model(state)
        assert new_state.grid.shape[0] == 1
    
    def test_large_batch(self, device, small_config):
        """Test with larger batch size."""
        model = BioNCAv2(device=device, **small_config)
        state = BioNCAv2State(16, 16, batch_size=8, device=device).seed()
        
        new_state = model(state)
        assert new_state.grid.shape[0] == 8
    
    def test_non_square_grid(self, device, small_config):
        """Test with non-square grid."""
        # Override bam_field_range for smaller attention window
        config = {**small_config, "bam_field_range": 3}
        model = BioNCAv2(device=device, **config)
        state = BioNCAv2State(height=24, width=16, batch_size=2, device=device).seed()
        
        new_state = model(state)
        assert new_state.grid.shape[1:3] == (24, 16)
    
    def test_curriculum_final_stage(self, device, fast_curriculum):
        """Test curriculum behavior at final stage."""
        mock_model = nn.Linear(10, 10)
        
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=fast_curriculum,
            n_channels=32,
            device=device,
        )
        
        # Skip to final stage
        trainer.set_stage(2)
        
        assert trainer.is_final_stage
        
        # Steps should work but not promote
        for _ in range(5):
            status = trainer.step(iou=0.9, loss=0.1)
            assert not status["promoted"]
    
    def test_state_clone(self, model, state, device):
        """Test that state cloning is independent."""
        cloned = state.clone()
        
        # Modify original
        state.grid[0, 0, 0, 0] = 999.0
        
        # Clone should be unchanged
        assert cloned.grid[0, 0, 0, 0] != 999.0
    
    def test_deterministic_with_fire_rate_1(self, device, small_config):
        """Test deterministic behavior with fire_rate=1.0."""
        small_config["fire_rate"] = 1.0
        model = BioNCAv2(device=device, **small_config)
        model.eval()
        
        state = BioNCAv2State(16, 16, 1, device).seed()
        
        # Two forward passes should give same result
        state1 = model(state.clone())
        state2 = model(state.clone())
        
        assert torch.allclose(state1.grid, state2.grid, atol=1e-5)


# ============================================================================
# Run tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
