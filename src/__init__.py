"""
BioNCA: Bioelectric Neural Cellular Automata

A framework bridging Neural Cellular Automata with Michael Levin's
bioelectric morphogenesis research.

Author: Daedalus
Date: February 2026
"""

from .cell import BioNCACell, BioNCAState
from .perception import BioelectricPerception
from .gap_junction import GapJunctionModule
from .training import BioNCATrainer, PoolTrainer
from .visualization import Visualizer

# v2 components
from .bam import BioelectricAttentionModule, LearnableBioelectricPerception
from .dpm import (
    DynamicPrecisionModulation,
    ConfidenceChannel,
    ConfidenceVisualizer,
    TrustModulatedGapJunction
)
from .curriculum import (
    CurriculumTrainer,
    CurriculumStage,
    StageType,
    LossWeights,
    TargetGenerator,
    CurriculumMetrics,
    DEFAULT_CURRICULUM,
    create_curriculum_from_config,
    make_curriculum_trainer,
)

# v2 unified model
from .bionca_v2 import (
    BioNCAv2,
    BioNCAv2State,
    BioNCAv2Channels,
    BioNCAv2Trainer,
    create_bionca_v2,
)

__version__ = "0.2.0"
__all__ = [
    # v1 components
    "BioNCACell",
    "BioNCAState", 
    "BioelectricPerception",
    "GapJunctionModule",
    "BioNCATrainer",
    "PoolTrainer",
    "Visualizer",
    # v2 components
    "BioelectricAttentionModule",
    "LearnableBioelectricPerception",
    "DynamicPrecisionModulation",
    "ConfidenceChannel",
    "ConfidenceVisualizer",
    "TrustModulatedGapJunction",
    # v2 curriculum
    "CurriculumTrainer",
    "CurriculumStage",
    "StageType",
    "LossWeights",
    "TargetGenerator",
    "CurriculumMetrics",
    "DEFAULT_CURRICULUM",
    "create_curriculum_from_config",
    "make_curriculum_trainer",
    # v2 unified model
    "BioNCAv2",
    "BioNCAv2State",
    "BioNCAv2Channels",
    "BioNCAv2Trainer",
    "create_bionca_v2",
]
