#!/usr/bin/env python3
"""500-step training with inline checkpointing."""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.cell import BioNCACell, BioNCAState
from src.planarian import PlanarianShape, PlanarianConfig
from src.training import BioNCATrainer, TrainingConfig

def main():
    device = "cpu"
    height, width = 48, 48
    
    print("=" * 60)
    print("BioNCA: 500-Step Training")
    print("=" * 60)
    sys.stdout.flush()
    
    # Create target
    print("\n1. Creating planarian target...")
    sys.stdout.flush()
    planarian = PlanarianShape(PlanarianConfig(height=height, width=width), device=device)
    target = planarian.generate_target()
    
    # Create model
    print("\n2. Creating BioNCA model...")
    sys.stdout.flush()
    model = BioNCACell(n_channels=24, hidden_size=96, fire_rate=0.5, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {n_params:,}")
    sys.stdout.flush()
    
    # Training
    config = TrainingConfig(
        batch_size=4,
        pool_size=64,
        n_steps_range=(32, 48),
        learning_rate=2e-3,
        lambda_pattern=1.5,
        device=device
    )
    
    trainer = BioNCATrainer(model, target, config)
    
    print("\n3. Training (500 steps)...")
    sys.stdout.flush()
    
    losses = []
    for step in range(500):
        loss = trainer.train_step()
        losses.append(loss['total'])
        
        if step % 50 == 0:
            print(f"   Step {step}: loss={loss['total']:.4f}")
            sys.stdout.flush()
    
    print(f"   Final: loss={losses[-1]:.4f}")
    sys.stdout.flush()
    
    # Test regeneration
    print("\n4. Testing regeneration...")
    sys.stdout.flush()
    
    model.eval()
    with torch.no_grad():
        # Grow
        state = BioNCAState(height, width, 1, device).seed()
        for _ in range(80):
            state = model(state)
        grown = state.grid.clone()
        
        # Cut and regenerate
        cut_pos = height // 2
        
        head = BioNCAState(height, width, 1, device)
        head.grid = grown.clone()
        head.grid[:, cut_pos:, :, :] = 0
        
        tail = BioNCAState(height, width, 1, device)
        tail.grid = grown.clone()
        tail.grid[:, :cut_pos, :, :] = 0
        
        for _ in range(100):
            head = model(head)
            tail = model(tail)
    
    # Calculate IoU
    target_alpha = (target[0, ..., 3] > 0.1).float().cpu().numpy()
    
    def calc_iou(grid):
        pred = (grid[0, ..., 3] > 0.1).float().cpu().numpy()
        inter = np.sum(pred * target_alpha)
        union = np.sum(np.maximum(pred, target_alpha))
        return inter / (union + 1e-6)
    
    grown_iou = calc_iou(grown)
    head_iou = calc_iou(head.grid)
    tail_iou = calc_iou(tail.grid)
    
    print(f"   Growth IoU: {grown_iou:.3f}")
    print(f"   Head Regen IoU: {head_iou:.3f}")
    print(f"   Tail Regen IoU: {tail_iou:.3f}")
    sys.stdout.flush()
    
    # Visualize
    print("\n5. Saving visualization...")
    sys.stdout.flush()
    
    def to_rgb(g):
        if g.dim() == 4:
            g = g[0]
        rgb = g[..., :3].detach().cpu().numpy()
        alpha = g[..., 3:4].detach().cpu().numpy()
        return np.clip(rgb * alpha + (1 - alpha), 0, 1)
    
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    
    axes[0, 0].imshow(to_rgb(target))
    axes[0, 0].set_title("Target")
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(to_rgb(grown))
    axes[0, 1].set_title(f"Grown (IoU={grown_iou:.2f})")
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(to_rgb(head.grid))
    axes[0, 2].set_title(f"Head Regen (IoU={head_iou:.2f})")
    axes[0, 2].axis('off')
    
    axes[0, 3].imshow(to_rgb(tail.grid))
    axes[0, 3].set_title(f"Tail Regen (IoU={tail_iou:.2f})")
    axes[0, 3].axis('off')
    
    # Bioelectric channels
    final = grown[0].detach().cpu()
    alpha = final[..., 3].numpy()
    
    vm = final[..., 4].numpy()
    vm_masked = np.ma.masked_where(alpha < 0.1, vm)
    im = axes[1, 0].imshow(vm_masked, cmap='RdBu_r', vmin=-1, vmax=0)
    axes[1, 0].set_title("Vm (Membrane Potential)")
    axes[1, 0].axis('off')
    plt.colorbar(im, ax=axes[1, 0], fraction=0.046)
    
    gap = final[..., 6].numpy()
    gap_masked = np.ma.masked_where(alpha < 0.1, gap)
    im = axes[1, 1].imshow(gap_masked, cmap='Greens', vmin=0, vmax=1)
    axes[1, 1].set_title("Gap Junction")
    axes[1, 1].axis('off')
    plt.colorbar(im, ax=axes[1, 1], fraction=0.046)
    
    # Loss curve
    axes[1, 2].plot(losses)
    axes[1, 2].set_title("Loss History")
    axes[1, 2].set_xlabel("Step")
    axes[1, 2].set_ylabel("Loss")
    
    # Polarity
    pol_x = final[..., 7].numpy()
    pol_masked = np.ma.masked_where(alpha < 0.1, pol_x)
    im = axes[1, 3].imshow(pol_masked, cmap='coolwarm', vmin=-1, vmax=1)
    axes[1, 3].set_title("Polarity X")
    axes[1, 3].axis('off')
    plt.colorbar(im, ax=axes[1, 3], fraction=0.046)
    
    plt.suptitle("BioNCA: 500-Step Training Results", fontsize=14)
    plt.tight_layout()
    
    output_path = os.path.join(os.path.dirname(__file__), "train_500_results.png")
    plt.savefig(output_path, dpi=150)
    print(f"   Saved: {output_path}")
    sys.stdout.flush()
    
    # Save model
    model_path = os.path.join(os.path.dirname(__file__), "model_500.pt")
    torch.save(model.state_dict(), model_path)
    print(f"   Model saved: {model_path}")
    sys.stdout.flush()
    
    print("\n" + "=" * 60)
    print("Training complete! 🪶")
    print("=" * 60)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
