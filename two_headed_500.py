#!/usr/bin/env python3
"""Two-Headed Induction using the 500-step trained model."""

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


def main():
    device = "cpu"
    height, width = 48, 48
    
    print("=" * 60)
    print("Two-Headed Induction (500-step model)")
    print("=" * 60)
    sys.stdout.flush()
    
    # Load trained model
    print("\n1. Loading trained model...")
    sys.stdout.flush()
    
    model = BioNCACell(n_channels=24, hidden_size=96, fire_rate=0.5, device=device)
    model_path = os.path.join(os.path.dirname(__file__), "model_500.pt")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"   Loaded: {model_path}")
    sys.stdout.flush()
    
    # Create target
    planarian = PlanarianShape(PlanarianConfig(height=height, width=width), device=device)
    target = planarian.generate_target()
    
    # Grow organism
    print("\n2. Growing organism...")
    sys.stdout.flush()
    
    with torch.no_grad():
        state = BioNCAState(height, width, 1, device).seed()
        for _ in range(100):
            state = model(state)
        grown = state.grid.clone()
    
    # Cut in half
    print("\n3. Cutting and setting up conditions...")
    sys.stdout.flush()
    
    cut_pos = height // 2
    
    # Create fragments
    tail_frag = BioNCAState(height, width, 1, device)
    tail_frag.grid = grown.clone()
    tail_frag.grid[:, :cut_pos, :, :] = 0  # Keep tail only
    
    results = []
    
    # Condition 1: Control (normal regeneration)
    print("\n4. Control regeneration...")
    sys.stdout.flush()
    
    control = BioNCAState(height, width, 1, device)
    control.grid = tail_frag.grid.clone()
    
    with torch.no_grad():
        for _ in range(150):
            control = model(control)
    
    results.append(('Control', control.grid.clone()))
    
    # Condition 2: Strong "tail" signal at wound (should get two tails)
    print("\n5. Tail signal at wound (two-tailed)...")
    sys.stdout.flush()
    
    two_tail = BioNCAState(height, width, 1, device)
    two_tail.grid = tail_frag.grid.clone()
    # Set "tail" Vm (more depolarized = tail in our model)
    two_tail.grid[:, cut_pos:cut_pos+8, :, 4] = 0.0  # Depolarized
    two_tail.grid[:, cut_pos:cut_pos+8, :, 5] = 0.0  # Vm target
    
    with torch.no_grad():
        for step in range(150):
            if step < 50:
                two_tail.grid[:, cut_pos:cut_pos+8, :, 4] = 0.0
            two_tail = model(two_tail)
    
    results.append(('Two-Tailed (Vm=0)', two_tail.grid.clone()))
    
    # Condition 3: Strong "head" signal at wound (should get normal/enhanced head)
    print("\n6. Head signal at wound (two-headed)...")
    sys.stdout.flush()
    
    two_head = BioNCAState(height, width, 1, device)
    two_head.grid = tail_frag.grid.clone()
    # Set "head" Vm (more hyperpolarized = head in biology)
    two_head.grid[:, cut_pos:cut_pos+8, :, 4] = -1.0  # Hyperpolarized
    two_head.grid[:, cut_pos:cut_pos+8, :, 5] = -1.0  # Vm target
    
    with torch.no_grad():
        for step in range(150):
            if step < 50:
                two_head.grid[:, cut_pos:cut_pos+8, :, 4] = -1.0
            two_head = model(two_head)
    
    results.append(('Two-Headed (Vm=-1)', two_head.grid.clone()))
    
    # Condition 4: Gap junction block
    print("\n7. Gap junction block...")
    sys.stdout.flush()
    
    gap_block = BioNCAState(height, width, 1, device)
    gap_block.grid = tail_frag.grid.clone()
    gap_block.grid[:, :, :, 6] = 0.0  # Block gap junctions
    
    with torch.no_grad():
        for _ in range(150):
            gap_block.grid[:, :, :, 6] = 0.0  # Keep blocked
            gap_block = model(gap_block)
    
    results.append(('Gap Blocked', gap_block.grid.clone()))
    
    # Visualize
    print("\n8. Creating visualization...")
    sys.stdout.flush()
    
    def to_rgb(g):
        if g.dim() == 4:
            g = g[0]
        rgb = g[..., :3].detach().cpu().numpy()
        alpha = g[..., 3:4].detach().cpu().numpy()
        return np.clip(rgb * alpha + (1 - alpha), 0, 1)
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    
    # Top row: RGB results
    axes[0, 0].imshow(to_rgb(tail_frag.grid))
    axes[0, 0].set_title("Initial\n(Tail Fragment)")
    axes[0, 0].axis('off')
    
    for i, (label, grid) in enumerate(results):
        axes[0, i+1].imshow(to_rgb(grid))
        axes[0, i+1].set_title(f"{label}")
        axes[0, i+1].axis('off')
    
    # Bottom row: Vm patterns
    # Initial Vm
    frag_final = tail_frag.grid[0].detach().cpu()
    frag_alpha = frag_final[..., 3].numpy()
    frag_vm = frag_final[..., 4].numpy()
    frag_vm_masked = np.ma.masked_where(frag_alpha < 0.1, frag_vm)
    im = axes[1, 0].imshow(frag_vm_masked, cmap='RdBu_r', vmin=-1, vmax=0)
    axes[1, 0].set_title("Initial Vm")
    axes[1, 0].axis('off')
    
    for i, (label, grid) in enumerate(results):
        final = grid[0].detach().cpu()
        alpha = final[..., 3].numpy()
        vm = final[..., 4].numpy()
        vm_masked = np.ma.masked_where(alpha < 0.1, vm)
        im = axes[1, i+1].imshow(vm_masked, cmap='RdBu_r', vmin=-1, vmax=0)
        axes[1, i+1].set_title(f"{label}\nVm")
        axes[1, i+1].axis('off')
    
    # Calculate IoU for each
    target_alpha = (target[0, ..., 3] > 0.1).float().cpu().numpy()
    
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    for label, grid in results:
        pred = (grid[0, ..., 3] > 0.1).float().cpu().numpy()
        inter = np.sum(pred * target_alpha)
        union = np.sum(np.maximum(pred, target_alpha))
        iou = inter / (union + 1e-6)
        print(f"{label}: IoU = {iou:.3f}")
    
    plt.suptitle("Two-Headed Induction: Vm Manipulation Effects", fontsize=14)
    plt.tight_layout()
    
    output_path = os.path.join(os.path.dirname(__file__), "two_headed_500.png")
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved: {output_path}")
    sys.stdout.flush()
    
    print("\n" + "=" * 60)
    print("Complete! 🪶")
    print("=" * 60)


if __name__ == "__main__":
    main()
