#!/usr/bin/env python3
"""
BioNCA v2 Training Script

Trains the unified BioNCAv2 model using the morphogenetic curriculum.
Supports checkpointing, metric logging (CSV/TensorBoard), and CLI configuration.

Features:
- Loads the unified BioNCAv2 model with BAM and DPM modules
- Uses progressive curriculum training (blob → ellipse → planarian → detail → regen)
- Saves checkpoints at stage promotions and periodic intervals
- Logs metrics (IoU, loss, stage) to CSV and optionally TensorBoard
- Configurable via CLI arguments

Usage:
    # Quick test on CPU (default)
    python scripts/train_v2.py --steps 100 --device cpu

    # Full training on GPU
    python scripts/train_v2.py --steps 5000 --device cuda --batch-size 8

    # Resume from checkpoint
    python scripts/train_v2.py --resume checkpoints/stage_2.pt

    # Custom hyperparameters
    python scripts/train_v2.py --lr 1e-3 --hidden-size 128 --fire-rate 0.6

GPU Usage Notes:
    - For CUDA: --device cuda (requires PyTorch with CUDA support)
    - For Apple Silicon MPS: --device mps
    - Recommended batch sizes: CPU=4, GPU=8-16
    - Memory usage scales with grid_size^2 and batch_size

Author: Daedalus
Date: February 2026
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.bionca_v2 import (
    BioNCAv2,
    BioNCAv2State,
    BioNCAv2Channels,
    create_bionca_v2,
)
from src.curriculum import (
    CurriculumTrainer,
    CurriculumStage,
    DEFAULT_CURRICULUM,
    TargetGenerator,
    LossWeights,
)


# =============================================================================
# Metric Logger
# =============================================================================

class MetricLogger:
    """
    Logs training metrics to CSV and optionally TensorBoard.
    
    Creates a structured log file with columns:
    - step, stage, stage_name, stage_step, iou, loss_total, loss_shape, 
      loss_bioelectric, grid_size, rollout_steps, promoted, timestamp
    """
    
    def __init__(
        self,
        log_dir: Path,
        run_name: str,
        use_tensorboard: bool = False,
    ):
        self.log_dir = Path(log_dir)
        self.run_name = run_name
        self.use_tensorboard = use_tensorboard
        
        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # CSV logging
        self.csv_path = self.log_dir / f"{run_name}_metrics.csv"
        self.csv_file = open(self.csv_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        
        # Write header
        self.csv_writer.writerow([
            "step", "stage", "stage_name", "stage_step",
            "iou", "loss_total", "loss_shape", "loss_bioelectric",
            "grid_size", "rollout_steps", "promoted", "timestamp"
        ])
        self.csv_file.flush()
        
        # TensorBoard (optional)
        self.tb_writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                tb_log_dir = self.log_dir / "tensorboard" / run_name
                self.tb_writer = SummaryWriter(log_dir=str(tb_log_dir))
                print(f"📊 TensorBoard logging to: {tb_log_dir}")
            except ImportError:
                print("⚠️  TensorBoard not available. Install with: pip install tensorboard")
                self.use_tensorboard = False
    
    def log(
        self,
        step: int,
        stage: int,
        stage_name: str,
        stage_step: int,
        iou: float,
        loss: Dict[str, float],
        grid_size: int,
        rollout_steps: int,
        promoted: bool = False,
    ):
        """Log a training step."""
        timestamp = datetime.now().isoformat()
        
        # CSV
        self.csv_writer.writerow([
            step,
            stage,
            stage_name,
            stage_step,
            f"{iou:.4f}",
            f"{loss.get('total', 0):.4f}",
            f"{loss.get('shape', 0):.4f}",
            f"{loss.get('bioelectric', 0):.4f}",
            grid_size,
            rollout_steps,
            int(promoted),
            timestamp,
        ])
        self.csv_file.flush()
        
        # TensorBoard
        if self.tb_writer:
            self.tb_writer.add_scalar("IoU/total", iou, step)
            self.tb_writer.add_scalar("Loss/total", loss.get("total", 0), step)
            self.tb_writer.add_scalar("Loss/shape", loss.get("shape", 0), step)
            self.tb_writer.add_scalar("Loss/bioelectric", loss.get("bioelectric", 0), step)
            self.tb_writer.add_scalar("Curriculum/stage", stage, step)
            self.tb_writer.add_scalar("Curriculum/grid_size", grid_size, step)
            self.tb_writer.add_scalar("Curriculum/rollout_steps", rollout_steps, step)
            
            if promoted:
                self.tb_writer.add_scalar("Curriculum/promoted", 1, step)
    
    def log_image(self, tag: str, image: torch.Tensor, step: int):
        """Log an image to TensorBoard."""
        if self.tb_writer and image is not None:
            # Ensure NCHW format
            if image.dim() == 3:
                image = image.unsqueeze(0)
            if image.shape[-1] in (3, 4):  # NHWC -> NCHW
                image = image.permute(0, 3, 1, 2)
            self.tb_writer.add_images(tag, image[:, :3], step)
    
    def close(self):
        """Close log files."""
        self.csv_file.close()
        if self.tb_writer:
            self.tb_writer.close()


# =============================================================================
# Checkpoint Manager
# =============================================================================

class CheckpointManager:
    """Manages model checkpoints."""
    
    def __init__(self, checkpoint_dir: Path, run_name: str):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.run_name = run_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        curriculum: CurriculumTrainer,
        step: int,
        metrics: Dict,
        tag: str = "checkpoint",
    ) -> Path:
        """Save a checkpoint."""
        filename = f"{self.run_name}_{tag}_step{step}.pt"
        path = self.checkpoint_dir / filename
        
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "curriculum_state": curriculum.get_state_dict(),
            "step": step,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
        }
        
        torch.save(checkpoint, path)
        print(f"💾 Saved checkpoint: {path}")
        
        return path
    
    def save_stage(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        curriculum: CurriculumTrainer,
        step: int,
        stage: int,
        metrics: Dict,
    ) -> Path:
        """Save a checkpoint at stage promotion."""
        return self.save(
            model, optimizer, curriculum, step, metrics,
            tag=f"stage{stage}"
        )
    
    def load(
        self,
        path: Path,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        curriculum: Optional[CurriculumTrainer] = None,
    ) -> Tuple[int, Dict]:
        """
        Load a checkpoint.
        
        Returns:
            Tuple of (step, metrics)
        """
        checkpoint = torch.load(path, map_location="cpu")
        
        model.load_state_dict(checkpoint["model_state_dict"])
        
        if optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if curriculum and "curriculum_state" in checkpoint:
            curriculum.load_state_dict(checkpoint["curriculum_state"])
        
        print(f"📂 Loaded checkpoint: {path}")
        print(f"   Step: {checkpoint['step']}, Stage: {checkpoint.get('curriculum_state', {}).get('current_stage_idx', 0)}")
        
        return checkpoint["step"], checkpoint.get("metrics", {})


# =============================================================================
# Trainer
# =============================================================================

class BioNCAv2TrainerFull:
    """
    Full training orchestrator for BioNCA v2.
    
    Combines model, curriculum, optimizer, logging, and checkpointing.
    """
    
    def __init__(
        self,
        model: BioNCAv2,
        curriculum: CurriculumTrainer,
        optimizer: torch.optim.Optimizer,
        logger: MetricLogger,
        checkpoint_manager: CheckpointManager,
        device: str = "cpu",
        checkpoint_interval: int = 500,
    ):
        self.model = model
        self.curriculum = curriculum
        self.optimizer = optimizer
        self.logger = logger
        self.checkpoint_manager = checkpoint_manager
        self.device = device
        self.checkpoint_interval = checkpoint_interval
        
        self.step = 0
        self.loss_fn = nn.MSELoss()
    
    def compute_loss(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
        weights: Dict[str, float],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute curriculum-weighted loss."""
        ch = self.model.channels
        losses = {}
        
        # Resize target if needed
        if output.shape[1:3] != target.shape[1:3]:
            target = F.interpolate(
                target.permute(0, 3, 1, 2),
                size=output.shape[1:3],
                mode='bilinear',
                align_corners=False
            ).permute(0, 2, 3, 1)
        
        # Shape loss (RGBA)
        shape_loss = self.loss_fn(output[..., :4], target[..., :4])
        losses["shape"] = shape_loss.item()
        
        # Bioelectric loss (Vm where alpha > 0)
        mask = (target[..., ch.ALPHA] > 0.1).float()
        if mask.sum() > 0:
            bio_loss = ((output[..., ch.VM] - target[..., ch.VM]) ** 2 * mask).sum() / (mask.sum() + 1e-6)
            losses["bioelectric"] = bio_loss.item()
        else:
            bio_loss = torch.tensor(0.0, device=self.device)
            losses["bioelectric"] = 0.0
        
        # Weighted total
        total = (
            weights.get("shape", 0) * shape_loss +
            weights.get("bioelectric", 0) * bio_loss
        )
        losses["total"] = total.item()
        
        return total, losses
    
    def compute_iou(self, output: torch.Tensor, target: torch.Tensor) -> float:
        """Compute IoU between output and target alpha channels."""
        # Resize target if needed
        if output.shape[1:3] != target.shape[1:3]:
            target = F.interpolate(
                target.permute(0, 3, 1, 2),
                size=output.shape[1:3],
                mode='bilinear',
                align_corners=False
            ).permute(0, 2, 3, 1)
        
        output_mask = (output[..., 3] > 0.5).float()
        target_mask = (target[..., 3] > 0.5).float()
        
        intersection = (output_mask * target_mask).sum()
        union = ((output_mask + target_mask) > 0).float().sum()
        
        return (intersection / (union + 1e-6)).item()
    
    def train_step(self, batch_size: int = 4) -> Dict:
        """Execute one training step."""
        self.model.train()
        
        # Get curriculum parameters
        grid_size = self.curriculum.get_grid_size()
        rollout_steps = self.curriculum.get_rollout_steps()
        loss_weights = self.curriculum.get_loss_weights()
        target = self.curriculum.get_current_target(batch_size)
        
        # Initialize seed state
        state = torch.zeros(
            batch_size, grid_size, grid_size, self.model.n_channels,
            device=self.device
        )
        
        # Seed center cell
        cx, cy = grid_size // 2, grid_size // 2
        ch = self.model.channels
        state[:, cy, cx, ch.ALPHA] = 1.0
        state[:, cy, cx, ch.VM] = -0.5
        state[:, cy, cx, ch.VM_TARGET] = -0.5
        state[:, cy, cx, ch.GAP] = 1.0
        state[:, cy, cx, ch.PROLIFERATIVE] = 1.0
        
        # Rollout
        self.optimizer.zero_grad()
        confidence = None
        prev_state = None
        
        for _ in range(rollout_steps):
            new_state, confidence = self.model.forward_tensor(
                state,
                confidence=confidence,
                prev_state=prev_state,
            )
            prev_state = state
            state = new_state
        
        # Compute loss
        loss, loss_components = self.compute_loss(state, target, loss_weights)
        
        # Backprop
        if loss.requires_grad:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
        
        # Compute IoU
        iou = self.compute_iou(state.detach(), target)
        
        # Update curriculum
        curriculum_status = self.curriculum.step(iou, loss_components.get("total", 0))
        
        self.step += 1
        
        return {
            **curriculum_status,
            "loss": loss_components,
            "iou": iou,
            "grid_size": grid_size,
            "rollout_steps": rollout_steps,
            "output": state.detach(),
            "target": target,
        }
    
    def train(
        self,
        n_steps: int,
        batch_size: int = 4,
        log_interval: int = 10,
        image_interval: int = 100,
    ) -> List[Dict]:
        """
        Train for multiple steps.
        
        Args:
            n_steps: Total training steps
            batch_size: Batch size per step
            log_interval: Steps between log prints
            image_interval: Steps between image logging
        """
        history = []
        last_stage = self.curriculum.current_stage_idx
        
        print("\n" + "=" * 60)
        print(f"Starting BioNCA v2 Training")
        print(f"Device: {self.device}")
        print(f"Steps: {n_steps}")
        print(f"Batch size: {batch_size}")
        print("=" * 60 + "\n")
        
        print(self.curriculum.summary())
        print()
        
        for i in range(n_steps):
            metrics = self.train_step(batch_size)
            history.append(metrics)
            
            # Log metrics
            self.logger.log(
                step=self.step,
                stage=metrics["stage"],
                stage_name=metrics["stage_name"],
                stage_step=metrics["stage_step"],
                iou=metrics["iou"],
                loss=metrics["loss"],
                grid_size=metrics["grid_size"],
                rollout_steps=metrics["rollout_steps"],
                promoted=metrics.get("promoted", False),
            )
            
            # Print progress
            if (i + 1) % log_interval == 0:
                print(
                    f"[Step {self.step:4d}] "
                    f"Stage {metrics['stage']}: {metrics['stage_name']:12s} | "
                    f"IoU: {metrics['iou']:.3f} | "
                    f"Loss: {metrics['loss']['total']:.4f} | "
                    f"Grid: {metrics['grid_size']}x{metrics['grid_size']}"
                )
            
            # Log images
            if self.logger.tb_writer and (i + 1) % image_interval == 0:
                output = metrics["output"][:1]  # First batch item
                target = metrics["target"][:1]
                
                # Resize target if needed
                if output.shape[1:3] != target.shape[1:3]:
                    target = F.interpolate(
                        target.permute(0, 3, 1, 2),
                        size=output.shape[1:3],
                        mode='bilinear',
                        align_corners=False
                    ).permute(0, 2, 3, 1)
                
                self.logger.log_image("Output", output, self.step)
                self.logger.log_image("Target", target, self.step)
            
            # Stage promotion checkpoint
            if metrics.get("promoted", False):
                print(f"\n🎉 Promoted to stage {metrics['stage']}: {metrics['stage_name']}")
                self.checkpoint_manager.save_stage(
                    self.model,
                    self.optimizer,
                    self.curriculum,
                    self.step,
                    metrics["stage"] - 1,  # Save completed stage
                    metrics,
                )
                print()
            
            # Periodic checkpoint
            if self.step % self.checkpoint_interval == 0:
                self.checkpoint_manager.save(
                    self.model,
                    self.optimizer,
                    self.curriculum,
                    self.step,
                    metrics,
                    tag="periodic",
                )
            
            # Check if curriculum completed
            if self.curriculum.is_final_stage and metrics.get("promoted", False):
                print(f"\n✨ Curriculum completed at step {self.step}!")
                break
        
        # Final checkpoint
        self.checkpoint_manager.save(
            self.model,
            self.optimizer,
            self.curriculum,
            self.step,
            history[-1] if history else {},
            tag="final",
        )
        
        return history


# =============================================================================
# Main
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train BioNCA v2 with curriculum learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Training
    parser.add_argument(
        "--steps", type=int, default=1000,
        help="Number of training steps"
    )
    parser.add_argument(
        "--batch-size", type=int, default=4,
        help="Batch size (4 for CPU, 8-16 for GPU)"
    )
    parser.add_argument(
        "--lr", type=float, default=2e-3,
        help="Learning rate"
    )
    
    # Model
    parser.add_argument(
        "--hidden-size", type=int, default=128,
        help="Hidden layer size in update network"
    )
    parser.add_argument(
        "--fire-rate", type=float, default=0.5,
        help="Stochastic update rate (0-1)"
    )
    parser.add_argument(
        "--no-bam", action="store_true",
        help="Disable Bioelectric Attention Module"
    )
    parser.add_argument(
        "--no-dpm", action="store_true",
        help="Disable Dynamic Precision Modulation"
    )
    parser.add_argument(
        "--bam-range", type=int, default=8,
        help="BAM attention field range"
    )
    parser.add_argument(
        "--bam-heads", type=int, default=4,
        help="BAM attention heads"
    )
    
    # Device
    parser.add_argument(
        "--device", type=str, default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Device (cpu, cuda for NVIDIA GPU, mps for Apple Silicon)"
    )
    
    # Logging
    parser.add_argument(
        "--log-dir", type=str, default="runs",
        help="Directory for logs and checkpoints"
    )
    parser.add_argument(
        "--run-name", type=str, default=None,
        help="Run name (default: timestamp)"
    )
    parser.add_argument(
        "--tensorboard", action="store_true",
        help="Enable TensorBoard logging"
    )
    parser.add_argument(
        "--log-interval", type=int, default=10,
        help="Steps between log prints"
    )
    parser.add_argument(
        "--checkpoint-interval", type=int, default=500,
        help="Steps between periodic checkpoints"
    )
    
    # Resume
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from"
    )
    
    # Curriculum
    parser.add_argument(
        "--start-stage", type=int, default=0,
        help="Starting curriculum stage (0-4)"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Run name
    if args.run_name is None:
        args.run_name = datetime.now().strftime("bionca_v2_%Y%m%d_%H%M%S")
    
    # Paths
    log_dir = project_root / args.log_dir / args.run_name
    checkpoint_dir = log_dir / "checkpoints"
    
    print("\n" + "=" * 60)
    print("BioNCA v2 Training Script")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Run name: {args.run_name}")
    print(f"  Device: {args.device}")
    print(f"  Steps: {args.steps}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Hidden size: {args.hidden_size}")
    print(f"  Fire rate: {args.fire_rate}")
    print(f"  BAM: {'Disabled' if args.no_bam else f'Enabled (range={args.bam_range}, heads={args.bam_heads})'}")
    print(f"  DPM: {'Disabled' if args.no_dpm else 'Enabled'}")
    print(f"  Log directory: {log_dir}")
    print(f"  TensorBoard: {'Enabled' if args.tensorboard else 'Disabled'}")
    
    # Check device availability
    if args.device == "cuda" and not torch.cuda.is_available():
        print("\n⚠️  CUDA not available, falling back to CPU")
        args.device = "cpu"
    elif args.device == "mps" and not torch.backends.mps.is_available():
        print("\n⚠️  MPS not available, falling back to CPU")
        args.device = "cpu"
    
    # Create model
    print("\n📦 Creating BioNCA v2 model...")
    model = create_bionca_v2(
        device=args.device,
        hidden_size=args.hidden_size,
        fire_rate=args.fire_rate,
        use_bam=not args.no_bam,
        use_dpm=not args.no_dpm,
        bam_field_range=args.bam_range,
        bam_num_heads=args.bam_heads,
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {n_params:,}")
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    # Curriculum
    curriculum = CurriculumTrainer(
        model=model,
        curriculum=DEFAULT_CURRICULUM,
        n_channels=model.n_channels,
        device=args.device,
    )
    
    if args.start_stage > 0:
        curriculum.set_stage(args.start_stage)
    
    # Logger and checkpoint manager
    logger = MetricLogger(
        log_dir=log_dir,
        run_name=args.run_name,
        use_tensorboard=args.tensorboard,
    )
    
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=checkpoint_dir,
        run_name=args.run_name,
    )
    
    # Resume from checkpoint
    start_step = 0
    if args.resume:
        start_step, _ = checkpoint_manager.load(
            Path(args.resume),
            model,
            optimizer,
            curriculum,
        )
    
    # Create trainer
    trainer = BioNCAv2TrainerFull(
        model=model,
        curriculum=curriculum,
        optimizer=optimizer,
        logger=logger,
        checkpoint_manager=checkpoint_manager,
        device=args.device,
        checkpoint_interval=args.checkpoint_interval,
    )
    trainer.step = start_step
    
    # Train
    try:
        history = trainer.train(
            n_steps=args.steps,
            batch_size=args.batch_size,
            log_interval=args.log_interval,
        )
        
        # Summary
        print("\n" + "=" * 60)
        print("Training Complete! 🪶")
        print("=" * 60)
        print(f"\nFinal metrics:")
        if history:
            final = history[-1]
            print(f"  Steps: {trainer.step}")
            print(f"  Stage: {final['stage']} ({final['stage_name']})")
            print(f"  IoU: {final['iou']:.3f}")
            print(f"  Loss: {final['loss']['total']:.4f}")
        
        print(f"\nOutputs saved to: {log_dir}")
        print(f"  Metrics CSV: {logger.csv_path}")
        if args.tensorboard:
            print(f"  TensorBoard: tensorboard --logdir {log_dir / 'tensorboard'}")
        print(f"  Checkpoints: {checkpoint_dir}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted!")
        # Save checkpoint on interrupt
        checkpoint_manager.save(
            model,
            optimizer,
            curriculum,
            trainer.step,
            {},
            tag="interrupted",
        )
    
    finally:
        logger.close()


if __name__ == "__main__":
    main()
