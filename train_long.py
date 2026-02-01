#!/usr/bin/env python3
"""
Long Training Run for BioNCA

Runs 1000 training steps with checkpointing.
Use: python train_long.py 2>&1 | tee train_long.log
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

from src.cell import BioNCACell, BioNCAState
from src.planarian import PlanarianShape, PlanarianConfig
from src.training import BioNCATrainer, TrainingConfig


def main():
    device = "cpu"
    height, width = 48, 48
    n_steps = 1000
    checkpoint_interval = 200
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results/long_run_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60, flush=True)
    print(f"BioNCA Long Training Run", flush=True)
    print(f"Output: {output_dir}", flush=True)
    print(f"Steps: {n_steps}", flush=True)
    print("=" * 60, flush=True)
    
    # Create target
    print("\n1. Creating planarian target...", flush=True)
    planarian = PlanarianShape(PlanarianConfig(height=height, width=width), device=device)
    target = planarian.generate_target()
    
    # Create model
    print("\n2. Creating BioNCA model...", flush=True)
    model = BioNCACell(
        n_channels=24,
        hidden_size=96,
        fire_rate=0.5,
        device=device
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {n_params:,}", flush=True)
    
    # Training config with higher pattern weight
    config = TrainingConfig(
        batch_size=8,
        pool_size=128,
        n_steps_range=(48, 72),
        learning_rate=2e-3,
        lambda_pattern=2.0,  # Emphasize shape matching
        lambda_bioelectric=0.1,
        device=device
    )
    
    trainer = BioNCATrainer(model, target, config)
    
    # Training loop
    print(f"\n3. Training ({n_steps} steps)...", flush=True)
    loss_history = []
    
    for step in range(n_steps):
        losses = trainer.train_step()
        loss_history.append(losses['total'])
        
        if step % 50 == 0:
            print(f"   Step {step}: loss={losses['total']:.4f}", flush=True)
        
        # Checkpoint
        if (step + 1) % checkpoint_interval == 0:
            checkpoint_path = os.path.join(output_dir, f"checkpoint_{step+1}.pt")
            torch.save({
                'step': step + 1,
                'model_state': model.state_dict(),
                'losses': loss_history
            }, checkpoint_path)
            print(f"   Checkpoint saved: {checkpoint_path}", flush=True)
            
            # Generate visualization
            visualize(model, target, output_dir, step + 1, loss_history, height, width, device)
    
    print(f"\n   Final loss: {losses['total']:.4f}", flush=True)
    
    # Final visualization
    visualize(model, target, output_dir, n_steps, loss_history, height, width, device)
    
    # Test regeneration
    print("\n4. Testing regeneration...", flush=True)
    test_regeneration(model, target, output_dir, height, width, device)
    
    print("\n" + "=" * 60, flush=True)
    print("Training complete! 🪶", flush=True)
    print(f"Results in: {output_dir}", flush=True)
    print("=" * 60, flush=True)


def visualize(model, target, output_dir, step, loss_history, height, width, device):
    """Generate visualization at checkpoint."""
    model.eval()
    
    with torch.no_grad():
        state = BioNCAState(height, width, 1, device).seed()
        states = [state.grid.clone()]
        
        for _ in range(80):
            state = model(state)
            states.append(state.grid.clone())
    
    def to_rgb(g):
        if g.dim() == 4:
            g = g[0]
        rgb = g[..., :3].detach().cpu().numpy()
        alpha = g[..., 3:4].detach().cpu().numpy()
        return np.clip(rgb * alpha + (1 - alpha), 0, 1)
    
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    
    # Growth sequence
    for i, idx in enumerate([0, 20, 40, 80]):
        axes[0, i].imshow(to_rgb(states[min(idx, len(states)-1)]))
        axes[0, i].set_title(f"Step {idx}")
        axes[0, i].axis('off')
    
    # Final, target, loss curve, Vm
    axes[1, 0].imshow(to_rgb(states[-1]))
    axes[1, 0].set_title("Final")
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(to_rgb(target))
    axes[1, 1].set_title("Target")
    axes[1, 1].axis('off')
    
    axes[1, 2].plot(loss_history)
    axes[1, 2].set_title("Loss History")
    axes[1, 2].set_xlabel("Step")
    axes[1, 2].set_ylabel("Loss")
    
    final = states[-1][0].detach().cpu()
    alpha = final[..., 3].numpy()
    vm = final[..., 4].numpy()
    vm_masked = np.ma.masked_where(alpha < 0.1, vm)
    im = axes[1, 3].imshow(vm_masked, cmap='RdBu_r', vmin=-1, vmax=0)
    axes[1, 3].set_title("Membrane Potential")
    axes[1, 3].axis('off')
    plt.colorbar(im, ax=axes[1, 3], fraction=0.046)
    
    plt.suptitle(f"BioNCA Training: Step {step}", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"viz_step_{step}.png"), dpi=150)
    plt.close()
    
    model.train()


def test_regeneration(model, target, output_dir, height, width, device):
    """Test regeneration on trained model."""
    model.eval()
    
    # Grow organism
    with torch.no_grad():
        state = BioNCAState(height, width, 1, device).seed()
        for _ in range(80):
            state = model(state)
        grown = state.grid.clone()
    
    # Cut in half
    cut_pos = height // 2
    
    head_frag = BioNCAState(height, width, 1, device)
    head_frag.grid = grown.clone()
    head_frag.grid[:, cut_pos:, :, :] = 0
    
    tail_frag = BioNCAState(height, width, 1, device)
    tail_frag.grid = grown.clone()
    tail_frag.grid[:, :cut_pos, :, :] = 0
    
    # Regenerate
    with torch.no_grad():
        for _ in range(120):
            head_frag = model(head_frag)
            tail_frag = model(tail_frag)
    
    # Calculate IoU
    def calc_iou(pred, target):
        pred_alpha = (pred[0, ..., 3] > 0.1).float().cpu().numpy()
        target_alpha = (target[0, ..., 3] > 0.1).float().cpu().numpy()
        intersection = np.sum(pred_alpha * target_alpha)
        union = np.sum(np.maximum(pred_alpha, target_alpha))
        return intersection / (union + 1e-6)
    
    head_iou = calc_iou(head_frag.grid, target)
    tail_iou = calc_iou(tail_frag.grid, target)
    
    print(f"   Head regeneration IoU: {head_iou:.3f}", flush=True)
    print(f"   Tail regeneration IoU: {tail_iou:.3f}", flush=True)
    
    # Visualize
    def to_rgb(g):
        if g.dim() == 4:
            g = g[0]
        rgb = g[..., :3].detach().cpu().numpy()
        alpha = g[..., 3:4].detach().cpu().numpy()
        return np.clip(rgb * alpha + (1 - alpha), 0, 1)
    
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    
    axes[0].imshow(to_rgb(target))
    axes[0].set_title("Target")
    axes[0].axis('off')
    
    axes[1].imshow(to_rgb(grown))
    axes[1].set_title("Grown Organism")
    axes[1].axis('off')
    
    axes[2].imshow(to_rgb(head_frag.grid))
    axes[2].set_title(f"Head Regen (IoU={head_iou:.2f})")
    axes[2].axis('off')
    
    axes[3].imshow(to_rgb(tail_frag.grid))
    axes[3].set_title(f"Tail Regen (IoU={tail_iou:.2f})")
    axes[3].axis('off')
    
    plt.suptitle("Regeneration Test", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "regeneration_test.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
