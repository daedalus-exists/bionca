#!/usr/bin/env python3
"""Quick BioNCA Demo - minimal version for testing."""

import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.cell import BioNCACell, BioNCAState
from src.planarian import PlanarianShape, PlanarianConfig
from src.training import BioNCATrainer, TrainingConfig

def main():
    print("="*60)
    print("BioNCA: Quick Demo")
    print("="*60)
    
    device = "cpu"
    
    # 1. Create planarian target
    print("\n1. Creating planarian target...")
    planarian = PlanarianShape(PlanarianConfig(height=48, width=48), device=device)
    target = planarian.generate_target()
    print(f"   Target shape: {target.shape}")
    
    # 2. Create BioNCA model
    print("\n2. Creating BioNCA model...")
    model = BioNCACell(
        n_channels=24,
        hidden_size=96,
        fire_rate=0.5,
        device=device
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"   Model parameters: {n_params:,}")
    
    # 3. Quick training (200 steps)
    print("\n3. Training (200 steps)...")
    config = TrainingConfig(
        batch_size=4,
        pool_size=64,
        n_steps_range=(32, 48),
        learning_rate=2e-3,
        device=device
    )
    
    trainer = BioNCATrainer(model, target, config)
    
    for step in range(200):
        losses = trainer.train_step()
        if step % 50 == 0:
            print(f"   Step {step}: loss={losses['total']:.4f}")
    
    print(f"   Final: loss={losses['total']:.4f}")
    
    # 4. Test growth from seed
    print("\n4. Testing growth from seed...")
    model.eval()
    
    with torch.no_grad():
        state = BioNCAState(48, 48, 1, device).seed()
        states = [state.grid.clone()]
        
        for _ in range(60):
            state = model(state)
            states.append(state.grid.clone())
    
    # 5. Visualize
    print("\n5. Generating visualization...")
    
    def to_rgb(s):
        if s.dim() == 4:
            s = s[0]
        rgb = s[..., :3].detach().cpu().numpy()
        alpha = s[..., 3:4].detach().cpu().numpy()
        return np.clip(rgb * alpha + (1 - alpha), 0, 1)
    
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    
    # Top row: growth sequence
    for i, step_idx in enumerate([0, 20, 40, 60]):
        axes[0, i].imshow(to_rgb(states[step_idx]))
        axes[0, i].set_title(f"Step {step_idx}")
        axes[0, i].axis('off')
    
    # Bottom row: bioelectric channels at final state
    final = states[-1][0].detach().cpu()
    alpha = final[..., 3].numpy()
    
    # RGB
    axes[1, 0].imshow(to_rgb(states[-1]))
    axes[1, 0].set_title("Final Pattern")
    axes[1, 0].axis('off')
    
    # Target
    axes[1, 1].imshow(to_rgb(target))
    axes[1, 1].set_title("Target")
    axes[1, 1].axis('off')
    
    # Vm
    vm = final[..., 4].numpy()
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
    
    plt.suptitle("BioNCA: Growth from Seed", fontsize=14)
    plt.tight_layout()
    
    output_path = os.path.join(os.path.dirname(__file__), "demo_output.png")
    plt.savefig(output_path, dpi=150)
    print(f"\n   Saved to: {output_path}")
    
    print("\n" + "="*60)
    print("Demo complete! 🪶")
    print("="*60)


if __name__ == "__main__":
    main()
