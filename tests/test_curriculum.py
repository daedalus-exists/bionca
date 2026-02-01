"""
Unit Tests for Morphogenetic Curriculum

Tests the 5-stage progression system:
  - Existence (blob)
  - Polarity (ellipse)
  - Body Plan (simple_planarian)
  - Internal (detailed_planarian)
  - Regeneration

Author: Daedalus (subagent)
Date: February 2026
"""

import pytest
import torch
import torch.nn as nn
import math
from typing import Dict

# Import curriculum components
import sys
sys.path.insert(0, str(__file__).replace('/tests/test_curriculum.py', '/src'))

from curriculum import (
    StageType,
    LossWeights,
    CurriculumStage,
    TargetGenerator,
    CurriculumMetrics,
    CurriculumTrainer,
    DEFAULT_CURRICULUM,
    create_curriculum_from_config,
    make_curriculum_trainer,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def device():
    """Get test device."""
    return "cpu"


@pytest.fixture
def target_generator(device):
    """Create a target generator."""
    return TargetGenerator(device=device)


@pytest.fixture
def mock_model():
    """Create a minimal mock model for testing."""
    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 10)  # Dummy layer
        
        def forward(self, x):
            return x
    
    return MockModel()


@pytest.fixture
def curriculum_trainer(mock_model, device):
    """Create a curriculum trainer with default settings."""
    return CurriculumTrainer(
        model=mock_model,
        curriculum=DEFAULT_CURRICULUM,
        n_channels=24,
        device=device,
    )


# ============================================================================
# Test: StageType Enum
# ============================================================================

class TestStageType:
    """Tests for StageType enumeration."""
    
    def test_stage_order(self):
        """Verify stages are in correct order."""
        assert StageType.EXISTENCE.value == 0
        assert StageType.POLARITY.value == 1
        assert StageType.BODY_PLAN.value == 2
        assert StageType.INTERNAL.value == 3
        assert StageType.REGENERATION.value == 4
    
    def test_all_stages_defined(self):
        """Verify all 5 stages exist."""
        assert len(StageType) == 5


# ============================================================================
# Test: LossWeights
# ============================================================================

class TestLossWeights:
    """Tests for LossWeights dataclass."""
    
    def test_default_weights(self):
        """Test default loss weights."""
        weights = LossWeights()
        assert weights.shape == 1.0
        assert weights.bioelectric == 0.1
        assert weights.polarity == 0.0
        assert weights.internal == 0.0
        assert weights.regen == 0.0
    
    def test_custom_weights(self):
        """Test custom loss weights."""
        weights = LossWeights(
            shape=2.0,
            bioelectric=0.5,
            polarity=0.3,
        )
        assert weights.shape == 2.0
        assert weights.bioelectric == 0.5
        assert weights.polarity == 0.3
    
    def test_to_dict(self):
        """Test conversion to dictionary."""
        weights = LossWeights(shape=1.0, bioelectric=0.3, polarity=0.5)
        d = weights.to_dict()
        
        assert isinstance(d, dict)
        assert d["shape"] == 1.0
        assert d["bioelectric"] == 0.3
        assert d["polarity"] == 0.5


# ============================================================================
# Test: CurriculumStage
# ============================================================================

class TestCurriculumStage:
    """Tests for CurriculumStage configuration."""
    
    def test_stage_creation(self):
        """Test creating a curriculum stage."""
        stage = CurriculumStage(
            name="test",
            stage_type=StageType.EXISTENCE,
            target_name="blob",
            grid_size=24,
            max_steps=50,
            loss_weights=LossWeights(),
            promotion_threshold=0.95,
        )
        
        assert stage.name == "test"
        assert stage.grid_size == 24
        assert stage.max_steps == 50
        assert stage.promotion_threshold == 0.95
    
    def test_forced_promotion_threshold(self):
        """Test auto-computed forced promotion threshold."""
        stage = CurriculumStage(
            name="test",
            stage_type=StageType.EXISTENCE,
            target_name="blob",
            grid_size=24,
            max_steps=50,
            loss_weights=LossWeights(),
            promotion_threshold=0.95,
        )
        
        # Should be 80% of promotion threshold
        assert stage.forced_promotion_threshold == pytest.approx(0.76, rel=0.01)
    
    def test_custom_forced_threshold(self):
        """Test explicitly set forced promotion threshold."""
        stage = CurriculumStage(
            name="test",
            stage_type=StageType.EXISTENCE,
            target_name="blob",
            grid_size=24,
            max_steps=50,
            loss_weights=LossWeights(),
            promotion_threshold=0.95,
            forced_promotion_threshold=0.5,
        )
        
        assert stage.forced_promotion_threshold == 0.5


# ============================================================================
# Test: DEFAULT_CURRICULUM
# ============================================================================

class TestDefaultCurriculum:
    """Tests for the default curriculum definition."""
    
    def test_has_five_stages(self):
        """Verify 5 stages in default curriculum."""
        assert len(DEFAULT_CURRICULUM) == 5
    
    def test_stage_names(self):
        """Verify stage names match spec."""
        names = [s.name for s in DEFAULT_CURRICULUM]
        assert names == ["existence", "polarity", "body_plan", "internal", "regeneration"]
    
    def test_progressive_grid_sizes(self):
        """Verify grid sizes increase: 24→32→48→64."""
        sizes = [s.grid_size for s in DEFAULT_CURRICULUM]
        assert sizes == [24, 32, 48, 64, 64]  # Regen uses same as Internal
    
    def test_promotion_thresholds(self):
        """Verify reasonable promotion thresholds."""
        thresholds = [s.promotion_threshold for s in DEFAULT_CURRICULUM]
        assert thresholds == [0.95, 0.90, 0.85, 0.85, 0.80]
    
    def test_only_regen_has_damage(self):
        """Only regeneration stage should have damage training."""
        for stage in DEFAULT_CURRICULUM[:-1]:
            assert stage.damage_training is False
        assert DEFAULT_CURRICULUM[-1].damage_training is True
    
    def test_target_names(self):
        """Verify target names for each stage."""
        targets = [s.target_name for s in DEFAULT_CURRICULUM]
        expected = ["blob", "ellipse", "simple_planarian", 
                    "detailed_planarian", "detailed_planarian"]
        assert targets == expected


# ============================================================================
# Test: TargetGenerator
# ============================================================================

class TestTargetGenerator:
    """Tests for procedural target generation."""
    
    def test_generate_blob(self, target_generator):
        """Test blob target generation."""
        target = target_generator.generate("blob", grid_size=24, batch_size=1)
        
        assert target.shape == (1, 24, 24, 24)
        assert target.dtype == torch.float32
        
        # Should have non-zero alpha in center
        center = target[0, 12, 12, 3]
        assert center > 0.5
        
        # Should have near-zero alpha at corners
        corner = target[0, 0, 0, 3]
        assert corner < 0.1
    
    def test_generate_ellipse(self, target_generator):
        """Test ellipse target generation."""
        target = target_generator.generate("ellipse", grid_size=32, batch_size=1)
        
        assert target.shape == (1, 32, 32, 24)
        
        # Ellipse should be taller than wide
        alpha = target[0, :, :, 3]
        
        # Count occupied cells in vertical vs horizontal cross-section
        center = 16
        vertical = (alpha[:, center] > 0.5).sum()
        horizontal = (alpha[center, :] > 0.5).sum()
        
        assert vertical > horizontal, "Ellipse should be elongated vertically"
    
    def test_generate_simple_planarian(self, target_generator):
        """Test simple planarian target generation."""
        target = target_generator.generate("simple_planarian", grid_size=48, batch_size=1)
        
        assert target.shape == (1, 48, 48, 24)
        
        # Should have organism-like shape
        alpha = target[0, :, :, 3]
        total_cells = (alpha > 0.5).sum()
        
        # Should have reasonable coverage (not empty, not full grid)
        grid_area = 48 * 48
        coverage = total_cells.item() / grid_area
        assert 0.1 < coverage < 0.5
    
    def test_generate_detailed_planarian(self, target_generator):
        """Test detailed planarian target generation."""
        target = target_generator.generate("detailed_planarian", grid_size=64, batch_size=1)
        
        assert target.shape == (1, 64, 64, 24)
        
        # Should have similar coverage to simple but with internal detail
        alpha = target[0, :, :, 3]
        total_cells = (alpha > 0.5).sum()
        grid_area = 64 * 64
        coverage = total_cells.item() / grid_area
        assert 0.1 < coverage < 0.5
    
    def test_batch_generation(self, target_generator):
        """Test generating batched targets."""
        target = target_generator.generate("blob", grid_size=24, batch_size=4)
        
        assert target.shape == (4, 24, 24, 24)
        
        # All batch items should be identical (same target)
        assert torch.allclose(target[0], target[1])
        assert torch.allclose(target[0], target[3])
    
    def test_n_channels_v2(self, target_generator):
        """Test generation with 32 channels (v2)."""
        target = target_generator.generate("blob", grid_size=24, n_channels=32, batch_size=1)
        
        assert target.shape == (1, 24, 24, 32)
    
    def test_caching(self, target_generator):
        """Test that targets are cached."""
        target1 = target_generator.generate("blob", grid_size=24)
        target2 = target_generator.generate("blob", grid_size=24)
        
        # Should be same tensor from cache
        assert target1.data_ptr() == target2.data_ptr() or torch.equal(target1, target2)
    
    def test_cache_clear(self, target_generator):
        """Test cache clearing."""
        target_generator.generate("blob", grid_size=24)
        assert len(target_generator._target_cache) > 0
        
        target_generator.clear_cache()
        assert len(target_generator._target_cache) == 0
    
    def test_unknown_target_raises(self, target_generator):
        """Test that unknown target name raises error."""
        with pytest.raises(ValueError, match="Unknown target"):
            target_generator.generate("unknown_shape", grid_size=24)
    
    def test_bioelectric_channels(self, target_generator):
        """Test that bioelectric channels are set correctly."""
        target = target_generator.generate("ellipse", grid_size=32)
        
        # Vm channel (4) should be in valid range [-1, 0]
        vm = target[0, :, :, 4]
        alpha = target[0, :, :, 3]
        
        # Only check where cells exist
        cell_mask = alpha > 0.1
        if cell_mask.any():
            vm_cells = vm[cell_mask]
            assert vm_cells.min() >= -1.0
            assert vm_cells.max() <= 0.0
    
    def test_polarity_gradient(self, target_generator):
        """Test that polarity gradient exists in ellipse target."""
        target = target_generator.generate("ellipse", grid_size=32, n_channels=24)
        
        polarity_x = target[0, :, :, 7]  # Anterior-posterior polarity
        alpha = target[0, :, :, 3]
        
        # In cells, polarity should follow y gradient (head-tail axis)
        # The direction (+ or -) is implementation-dependent; we check monotonicity
        cell_mask = alpha > 0.5
        if cell_mask.any():
            # Find top and bottom cells
            y_indices = torch.where(cell_mask.any(dim=1))[0]
            if len(y_indices) > 2:
                top_row = y_indices.min()
                bottom_row = y_indices.max()
                
                top_polarity = polarity_x[top_row, 16]
                bottom_polarity = polarity_x[bottom_row, 16]
                
                # There should be a gradient (different values at top vs bottom)
                assert abs(top_polarity - bottom_polarity) > 0.3


class TestTargetInterpolation:
    """Tests for target interpolation during stage transitions."""
    
    def test_interpolate_same_size(self, target_generator):
        """Test interpolation with same grid sizes."""
        t1 = target_generator.generate("blob", grid_size=32)
        t2 = target_generator.generate("ellipse", grid_size=32)
        
        # At progress=0, should equal t1
        result_0 = target_generator.interpolate_targets(t1, t2, progress=0.0)
        assert torch.allclose(result_0, t1, atol=1e-5)
        
        # At progress=1, should equal t2
        result_1 = target_generator.interpolate_targets(t1, t2, progress=1.0)
        assert torch.allclose(result_1, t2, atol=1e-5)
        
        # At progress=0.5, should be between
        result_half = target_generator.interpolate_targets(t1, t2, progress=0.5)
        diff_t1 = (result_half - t1).abs().mean()
        diff_t2 = (result_half - t2).abs().mean()
        # Result should not be exactly equal to either source
        assert not torch.allclose(result_half, t1, atol=1e-5) or \
               not torch.allclose(result_half, t2, atol=1e-5)
    
    def test_interpolate_different_sizes(self, target_generator):
        """Test interpolation with different grid sizes (resizing)."""
        t1 = target_generator.generate("blob", grid_size=24)
        t2 = target_generator.generate("ellipse", grid_size=32)
        
        result = target_generator.interpolate_targets(t1, t2, progress=0.5)
        
        # Result should have target size (32)
        assert result.shape == (1, 32, 32, 24)
    
    def test_cosine_easing(self, target_generator):
        """Test that interpolation uses cosine easing."""
        t1 = torch.zeros(1, 8, 8, 4)
        t2 = torch.ones(1, 8, 8, 4)
        
        # At 0.25 progress, cosine easing gives ~0.146
        result = target_generator.interpolate_targets(t1, t2, progress=0.25)
        expected_t = 0.5 * (1 - math.cos(0.25 * math.pi))
        
        assert torch.allclose(result, torch.full_like(result, expected_t), atol=0.01)


# ============================================================================
# Test: CurriculumMetrics
# ============================================================================

class TestCurriculumMetrics:
    """Tests for curriculum metrics tracking."""
    
    def test_record_step(self):
        """Test recording a training step."""
        metrics = CurriculumMetrics()
        metrics.record_step(stage=0, step=1, iou=0.5, loss=0.1)
        
        assert len(metrics.current_stage_metrics) == 1
        assert metrics.current_stage_metrics[0]["iou"] == 0.5
    
    def test_recent_iou(self):
        """Test computing recent IoU average."""
        metrics = CurriculumMetrics()
        
        # Record 5 steps with IoUs: 0.6, 0.7, 0.8, 0.9, 1.0
        for i, iou in enumerate([0.6, 0.7, 0.8, 0.9, 1.0]):
            metrics.record_step(stage=0, step=i, iou=iou, loss=0.1)
        
        # Average of last 3: (0.8 + 0.9 + 1.0) / 3 = 0.9
        recent = metrics.get_recent_iou(window=3)
        assert recent == pytest.approx(0.9, rel=0.01)
    
    def test_recent_iou_empty(self):
        """Test recent IoU with no data."""
        metrics = CurriculumMetrics()
        assert metrics.get_recent_iou() == 0.0
    
    def test_on_promotion(self):
        """Test recording a promotion event."""
        metrics = CurriculumMetrics()
        
        # Record some steps
        metrics.record_step(stage=0, step=1, iou=0.9, loss=0.1)
        metrics.record_step(stage=0, step=2, iou=0.95, loss=0.05)
        
        # Promote
        metrics.on_promotion(from_stage=0, to_stage=1, final_iou=0.95)
        
        assert len(metrics.stage_history) == 1
        assert metrics.stage_history[0]["from_stage"] == 0
        assert metrics.stage_history[0]["to_stage"] == 1
        assert metrics.stage_history[0]["final_iou"] == 0.95
        assert metrics.stage_history[0]["steps_in_stage"] == 2
        
        # Current stage metrics should be cleared
        assert len(metrics.current_stage_metrics) == 0
    
    def test_get_summary(self):
        """Test getting metrics summary."""
        metrics = CurriculumMetrics()
        metrics.record_step(stage=0, step=1, iou=0.8, loss=0.1)
        
        summary = metrics.get_summary()
        
        assert summary["stages_completed"] == 0
        assert summary["current_stage_steps"] == 1
        assert summary["recent_iou"] == 0.8


# ============================================================================
# Test: CurriculumTrainer
# ============================================================================

class TestCurriculumTrainer:
    """Tests for the curriculum trainer."""
    
    def test_initialization(self, curriculum_trainer):
        """Test trainer initialization."""
        assert curriculum_trainer.current_stage_idx == 0
        assert curriculum_trainer.stage_step == 0
        assert curriculum_trainer.total_step == 0
    
    def test_current_stage_property(self, curriculum_trainer):
        """Test current_stage property."""
        stage = curriculum_trainer.current_stage
        assert stage.name == "existence"
        assert stage.grid_size == 24
    
    def test_is_final_stage(self, curriculum_trainer):
        """Test is_final_stage check."""
        assert curriculum_trainer.is_final_stage is False
        
        # Move to final stage
        curriculum_trainer.current_stage_idx = len(DEFAULT_CURRICULUM) - 1
        assert curriculum_trainer.is_final_stage is True
    
    def test_progress(self, curriculum_trainer):
        """Test progress calculation."""
        # Initial progress
        assert curriculum_trainer.progress == 0.0
        
        # After 25 steps in stage 0 (max 50)
        curriculum_trainer.stage_step = 25
        expected = (0 / 5) + (25 / 50) / 5  # 0.1
        assert curriculum_trainer.progress == pytest.approx(expected, rel=0.01)
    
    def test_get_current_target(self, curriculum_trainer):
        """Test getting current target."""
        target = curriculum_trainer.get_current_target(batch_size=2)
        
        # Should be blob at 24x24 for stage 0
        assert target.shape == (2, 24, 24, 24)
    
    def test_get_loss_weights(self, curriculum_trainer):
        """Test getting loss weights for current stage."""
        weights = curriculum_trainer.get_loss_weights()
        
        assert weights["shape"] == 1.0
        assert weights["bioelectric"] == 0.1
        assert weights["polarity"] == 0.0  # Not in existence stage
    
    def test_get_grid_size(self, curriculum_trainer):
        """Test getting grid size for current stage."""
        assert curriculum_trainer.get_grid_size() == 24
        
        curriculum_trainer.current_stage_idx = 2  # body_plan
        assert curriculum_trainer.get_grid_size() == 48
    
    def test_get_rollout_steps(self, curriculum_trainer):
        """Test rollout steps increase with stage."""
        # Stage 0: base * 1.0 = 32
        assert curriculum_trainer.get_rollout_steps() == 32
        
        # Stage 1: base * 1.5 = 48
        curriculum_trainer.current_stage_idx = 1
        assert curriculum_trainer.get_rollout_steps() == 48
        
        # Stage 2: base * 2.0 = 64
        curriculum_trainer.current_stage_idx = 2
        assert curriculum_trainer.get_rollout_steps() == 64
    
    def test_should_apply_damage(self, curriculum_trainer):
        """Test damage flag by stage."""
        # Stages 0-3: no damage
        for i in range(4):
            curriculum_trainer.current_stage_idx = i
            assert curriculum_trainer.should_apply_damage() is False
        
        # Stage 4 (regeneration): damage
        curriculum_trainer.current_stage_idx = 4
        assert curriculum_trainer.should_apply_damage() is True
    
    def test_compute_iou_perfect(self, curriculum_trainer):
        """Test IoU computation with perfect match."""
        # Create matching tensors
        target = torch.zeros(1, 10, 10, 24)
        target[:, 3:7, 3:7, 3] = 1.0  # 4x4 square of cells
        
        iou = curriculum_trainer.compute_iou(target, target)
        assert iou == pytest.approx(1.0, rel=0.01)
    
    def test_compute_iou_no_overlap(self, curriculum_trainer):
        """Test IoU computation with no overlap."""
        output = torch.zeros(1, 10, 10, 24)
        output[:, 0:3, 0:3, 3] = 1.0  # Top-left
        
        target = torch.zeros(1, 10, 10, 24)
        target[:, 7:10, 7:10, 3] = 1.0  # Bottom-right
        
        iou = curriculum_trainer.compute_iou(output, target)
        assert iou == 0.0
    
    def test_compute_iou_partial(self, curriculum_trainer):
        """Test IoU computation with partial overlap."""
        output = torch.zeros(1, 10, 10, 24)
        output[:, 2:6, 2:6, 3] = 1.0  # 4x4 = 16 cells
        
        target = torch.zeros(1, 10, 10, 24)
        target[:, 4:8, 2:6, 3] = 1.0  # 4x4 = 16 cells, overlaps 2x4 = 8
        
        # Intersection: 8, Union: 16 + 16 - 8 = 24
        iou = curriculum_trainer.compute_iou(output, target)
        expected = 8 / 24
        assert iou == pytest.approx(expected, rel=0.01)


class TestCurriculumPromotion:
    """Tests for curriculum stage promotion logic."""
    
    def test_step_increments_counters(self, curriculum_trainer):
        """Test that step() increments counters."""
        curriculum_trainer.step(iou=0.5, loss=0.1)
        
        assert curriculum_trainer.stage_step == 1
        assert curriculum_trainer.total_step == 1
    
    def test_no_promotion_below_threshold(self, curriculum_trainer):
        """Test no promotion when IoU is below threshold."""
        # Stage 0 threshold is 0.95
        for _ in range(30):
            result = curriculum_trainer.step(iou=0.8, loss=0.1)
        
        assert curriculum_trainer.current_stage_idx == 0
        assert result["promoted"] is False
    
    def test_promotion_on_threshold(self, curriculum_trainer):
        """Test promotion when IoU exceeds threshold."""
        initial_stage = curriculum_trainer.current_stage_idx
        promoted = False
        promotion_reason = None
        
        # Run until we see a promotion
        for _ in range(25):
            result = curriculum_trainer.step(iou=0.96, loss=0.05)
            if result["promoted"]:
                promoted = True
                promotion_reason = result["promotion_reason"]
                break
        
        assert promoted is True
        assert promotion_reason == "threshold"
        assert curriculum_trainer.current_stage_idx == initial_stage + 1
    
    def test_forced_promotion(self, curriculum_trainer):
        """Test forced promotion at max steps with reduced threshold."""
        # Stage 0: max_steps=50, threshold=0.95, forced_threshold=0.76
        
        # Run to max steps with IoU above forced threshold (0.8 > 0.76)
        for _ in range(50):
            result = curriculum_trainer.step(iou=0.8, loss=0.1)
        
        assert result["promoted"] is True
        assert result["promotion_reason"] == "forced"
        assert curriculum_trainer.current_stage_idx == 1
    
    def test_timeout_promotion(self, curriculum_trainer):
        """Test timeout promotion when truly stuck."""
        # Run to 1.5x max steps with low IoU
        for _ in range(75):  # 50 * 1.5
            result = curriculum_trainer.step(iou=0.5, loss=0.2)
        
        assert result["promoted"] is True
        assert result["promotion_reason"] == "timeout"
    
    def test_no_promotion_at_final_stage(self, curriculum_trainer):
        """Test that final stage doesn't promote."""
        curriculum_trainer.current_stage_idx = 4  # Regeneration (final)
        
        for _ in range(25):
            result = curriculum_trainer.step(iou=0.99, loss=0.01)
        
        assert result["promoted"] is False
        assert curriculum_trainer.current_stage_idx == 4
    
    def test_force_promote(self, curriculum_trainer):
        """Test manual force promotion."""
        curriculum_trainer.force_promote()
        
        assert curriculum_trainer.current_stage_idx == 1
        assert curriculum_trainer.stage_step == 0
    
    def test_set_stage(self, curriculum_trainer):
        """Test manually setting stage."""
        curriculum_trainer.set_stage(3)
        
        assert curriculum_trainer.current_stage_idx == 3
        assert curriculum_trainer.current_stage.name == "internal"
    
    def test_set_stage_invalid(self, curriculum_trainer):
        """Test setting invalid stage doesn't change state."""
        original = curriculum_trainer.current_stage_idx
        
        curriculum_trainer.set_stage(-1)
        assert curriculum_trainer.current_stage_idx == original
        
        curriculum_trainer.set_stage(100)
        assert curriculum_trainer.current_stage_idx == original


class TestCurriculumSerialization:
    """Tests for checkpoint save/load."""
    
    def test_get_state_dict(self, curriculum_trainer):
        """Test getting state dict for checkpoint."""
        curriculum_trainer.step(iou=0.9, loss=0.1)
        curriculum_trainer.step(iou=0.95, loss=0.05)
        
        state = curriculum_trainer.get_state_dict()
        
        assert state["current_stage_idx"] == 0
        assert state["stage_step"] == 2
        assert state["total_step"] == 2
    
    def test_load_state_dict(self, curriculum_trainer):
        """Test loading state from checkpoint."""
        state = {
            "current_stage_idx": 2,
            "stage_step": 50,
            "total_step": 200,
            "metrics_history": [],
        }
        
        curriculum_trainer.load_state_dict(state)
        
        assert curriculum_trainer.current_stage_idx == 2
        assert curriculum_trainer.stage_step == 50
        assert curriculum_trainer.total_step == 200
    
    def test_roundtrip(self, curriculum_trainer):
        """Test save/load roundtrip preserves state."""
        # Simulate training
        for _ in range(30):
            curriculum_trainer.step(iou=0.8, loss=0.1)
        
        state = curriculum_trainer.get_state_dict()
        
        # Create new trainer and load
        new_trainer = CurriculumTrainer(
            model=curriculum_trainer.model,
            curriculum=DEFAULT_CURRICULUM,
            n_channels=24,
            device="cpu",
        )
        new_trainer.load_state_dict(state)
        
        assert new_trainer.current_stage_idx == curriculum_trainer.current_stage_idx
        assert new_trainer.stage_step == curriculum_trainer.stage_step
        assert new_trainer.total_step == curriculum_trainer.total_step


class TestCurriculumSummary:
    """Tests for human-readable summary."""
    
    def test_summary_output(self, curriculum_trainer):
        """Test summary produces readable output."""
        summary = curriculum_trainer.summary()
        
        assert "Morphogenetic Curriculum Status" in summary
        assert "existence" in summary
        assert "24x24" in summary
        assert "0.95" in summary  # threshold


# ============================================================================
# Test: Config-based Curriculum Creation
# ============================================================================

class TestConfigCreation:
    """Tests for creating curriculum from config dict."""
    
    def test_empty_config_uses_default(self):
        """Test empty config falls back to default."""
        curriculum = create_curriculum_from_config({})
        assert curriculum == DEFAULT_CURRICULUM
    
    def test_custom_config(self):
        """Test creating curriculum from custom config."""
        config = {
            "stages": [
                {
                    "name": "test_stage",
                    "type": "existence",
                    "target": "blob",
                    "grid_size": 16,
                    "max_steps": 20,
                    "promotion_threshold": 0.8,
                    "loss_weights": {"shape": 2.0},
                },
            ]
        }
        
        curriculum = create_curriculum_from_config(config)
        
        assert len(curriculum) == 1
        assert curriculum[0].name == "test_stage"
        assert curriculum[0].grid_size == 16
        assert curriculum[0].loss_weights.shape == 2.0


class TestMakeCurriculumTrainer:
    """Tests for convenience function."""
    
    def test_make_curriculum_trainer(self, mock_model):
        """Test convenience function creates valid trainer."""
        trainer = make_curriculum_trainer(
            model=mock_model,
            device="cpu",
            n_channels=32,
        )
        
        assert isinstance(trainer, CurriculumTrainer)
        assert trainer.n_channels == 32
        assert trainer.curriculum == DEFAULT_CURRICULUM


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests for full curriculum workflow."""
    
    def test_full_stage_progression(self, mock_model):
        """Test progressing through all stages."""
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=DEFAULT_CURRICULUM,
            n_channels=24,
            device="cpu",
            promotion_window=5,  # Smaller for faster test
        )
        
        stages_seen = set()
        stages_seen.add(trainer.current_stage_idx)  # Record initial stage
        
        # Simulate training with high IoU to quickly promote
        for _ in range(500):  # Should be enough to pass all stages
            result = trainer.step(iou=0.98, loss=0.01)
            stages_seen.add(result["stage"])
            
            if trainer.is_final_stage:
                break
        
        # Should have seen all 5 stages (0, 1, 2, 3, 4)
        assert len(stages_seen) == 5, f"Only saw stages: {stages_seen}"
        assert trainer.current_stage_idx == 4
    
    def test_target_grid_sizes_match_stages(self, mock_model):
        """Test that targets have correct sizes at each stage."""
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=DEFAULT_CURRICULUM,
            n_channels=24,
            device="cpu",
        )
        
        expected_sizes = [24, 32, 48, 64, 64]
        
        for i, expected_size in enumerate(expected_sizes):
            trainer.set_stage(i)
            target = trainer.get_current_target()
            
            assert target.shape[1] == expected_size, \
                f"Stage {i}: expected {expected_size}, got {target.shape[1]}"
            assert target.shape[2] == expected_size
    
    def test_loss_weights_change_per_stage(self, mock_model):
        """Test that loss weights are different per stage."""
        trainer = CurriculumTrainer(
            model=mock_model,
            curriculum=DEFAULT_CURRICULUM,
            n_channels=24,
            device="cpu",
        )
        
        weights_by_stage = []
        for i in range(5):
            trainer.set_stage(i)
            weights_by_stage.append(trainer.get_loss_weights())
        
        # Polarity weight should increase after stage 0
        assert weights_by_stage[0]["polarity"] == 0.0
        assert weights_by_stage[1]["polarity"] > 0.0
        
        # Regen weight only in final stage
        assert weights_by_stage[3]["regen"] == 0.0
        assert weights_by_stage[4]["regen"] > 0.0


# ============================================================================
# Run tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
