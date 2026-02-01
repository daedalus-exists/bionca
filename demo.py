#!/usr/bin/env python3
"""
BioNCA Quick Demo

A minimal demonstration of the BioNCA framework.
Creates a planarian target, trains a model briefly, and shows results.
"""

import torch
import matplotlib.pyplot as plt
import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.cell import BioNCACell, BioNCAState
from src.planarian import PlanarianShape, PlanarianConfig, RegenerationExperiment
from src.training import BioNCATrainer, TrainingConfig
from src.visualization import Visualizer


def main():
    print("="*60)
    print("BioNCA: Quick Demo")
    print("="*60)
    
    device = "cpu"
    
    # 1. Create planarian target
    print("\n1. Creating planarian target...")
    planarian = PlanarianShape(PlanarianConfig(height=64, width=64), device=device)
    target = planarian.generate_target()
    
    print(f"   Target shape: {target.shape}")
    
    # 2. Create BioNCA model
    print("\n2. Creating BioNCA model...")
    model = BioNCACell(
        n_channels=24,
        hidden_size=128,
        fire_rate=0.5,
        device=device
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Model parameters: {n_params:,}")
    
    # 3. Quick training (just 500 steps for demo)
    print("\n3. Training (500 steps)...")
    config = TrainingConfig(
        batch_size=4,
        pool_size=64,
        n_steps_range=(32, 64),
        learning_rate=2e-3,
        device=device
    )
    
    trainer = BioNCATrainer(model, target, config)
    
    for step in range(500):
        losses = trainer.train_step()
        if step % 100 == 0:
            print(f"   Step {step}: loss={losses['total']:.4f}")
    
    # 4. Test growth from seed
    print("\n4. Testing growth from seed...")
    model.eval()
    
    with torch.no_grad():
        state = BioNCAState(64, 64, 1, device).seed()
        states = [state.grid.clone()]
        
        for _ in range(80):
            state = model(state)
            states.append(state.grid.clone())
    
    # 5. Visualize
    print("\n5. Generating visualization...")
    vis = Visualizer()
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    # Top row: growth sequence
    for i, step_idx in enumerate([0, 20, 40, 80]):
        rgb = vis.to_rgb(states[step_idx])
        axes[0, i].imshow(rgb)
        axes[0, i].set_title(f"Step {step_idx}")
        axes[0, i].axis('off')
    
    # Bottom row: bioelectric channels at final state
    final = states[-1][0].detach()
    
    # RGB
    axes[1, 0].imshow(vis.to_rgb(states[-1]))
    axes[1, 0].set_title("Final Pattern")
    axes[1, 0].axis('off')
    
    # Target
    axes[1, 1].imshow(vis.to_rgb(target))
    axes[1, 1].set_title("Target")
    axes[1, 1].axis('off')
    
    # Vm
    vm = final[..., 4].numpy()
    alpha = final[..., 3].numpy()
    import numpy as np
    vm_masked = np.ma.masked_where(alpha < 0.1, vm)
    im = axes[1, 2].imshow(vm_masked, cmap='RdBu_r', vmin=-1, vmax=0)
    axes[1, 2].set_title("Membrane Potential")
    axes[1, 2].axis('off')
    plt.colorbar(im, ax=axes[1, 2], fraction=0.046)
    
    # Gap junction
    gap = final[..., 6].numpy()
    gap_masked = np.ma.masked_where(alpha < 0.1, gap)
    im = axes[1, 3].imshow(gap_masked, cmap='Greens', vmin=0, vmax=1)
    axes[1, 3].set_title("Gap Junction")
    axes[1, 3].axis('off')
    plt.colorbar(im, ax=axes[1, 3], fraction=0.046)
    
    plt.suptitle("BioNCA Demo: Growth from Seed", fontsize=14)
    plt.tight_layout()
    
    output_path = os.path.join(os.path.dirname(__file__), "demo_output.png")
    plt.savefig(output_path, dpi=150)
    print(f"\n   Saved to: {output_path}")
    
    # 6. Quick regeneration test
    print("\n6. Testing regeneration...")
    experiment = RegenerationExperiment(planarian, model, device)
    head_hist, tail_hist = experiment.transverse_cut(n_steps_grow=80, n_steps_regen=100)
    
    # Compute IoU
    target_mask = target[..., 3] > 0.5
    head_mask = head_hist[-1][..., 3] > 0.5
    tail_mask = tail_hist[-1][..., 3] > 0.5
    
    head_iou = (head_mask & target_mask).sum().float() / (head_mask | target_mask).sum().float()
    tail_iou = (tail_mask & target_mask).sum().float() / (tail_mask | target_mask).sum().float()
    
    print(f"   Head fragment IoU: {head_iou:.3f}")
    print(f"   Tail fragment IoU: {tail_iou:.3f}")
    
    print("\n" + "="*60)
    print("Demo complete!")
    print("="*60)
    print("\nFor full experiments, run:")
    print("  python experiments/run_experiment.py --train-steps 2000")


if __name__ == "__main__":
    main()
