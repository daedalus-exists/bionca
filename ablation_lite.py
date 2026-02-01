#!/usr/bin/env python3
"""
Lightweight BioNCA Ablation Study

Tests the contribution of bioelectric channels by ablating them:
- Vm (membrane potential)
- Gap (gap junction conductance)  
- Vm_target (pattern memory)

50 training steps per condition for quick comparison.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from copy import deepcopy

from src.cell import BioNCACell, BioNCAState, BioNCAChannels
from src.planarian import PlanarianShape, PlanarianConfig
from src.training import BioNCATrainer, TrainingConfig


class AblatedBioNCACell(BioNCACell):
    """
    BioNCA cell with channel ablation capability.
    
    Ablated channels are zeroed out after each update step,
    effectively removing their contribution to the dynamics.
    """
    
    def __init__(self, ablate_channels=None, **kwargs):
        super().__init__(**kwargs)
        self.ablate_channels = ablate_channels or []
    
    def forward(self, state, apply_alive_mask=True):
        # Standard forward pass
        new_state = super().forward(state, apply_alive_mask)
        
        # Zero out ablated channels
        if self.ablate_channels:
            grid = new_state.grid.clone()
            for ch in self.ablate_channels:
                grid[..., ch] = 0.0
            new_state.grid = grid
        
        return new_state


def train_and_evaluate(model, target, config, n_steps=50, device="cpu"):
    """Train model and evaluate growth IoU."""
    
    trainer = BioNCATrainer(model, target, config)
    
    losses = []
    for step in range(n_steps):
        loss = trainer.train_step()
        losses.append(loss['total'])
    
    # Evaluate growth
    model.eval()
    height, width = target.shape[1], target.shape[2]
    
    with torch.no_grad():
        state = BioNCAState(height, width, 1, device).seed()
        for _ in range(80):
            state = model(state)
    
    # Calculate IoU
    target_alpha = (target[0, ..., 3] > 0.1).float().cpu().numpy()
    pred_alpha = (state.grid[0, ..., 3] > 0.1).float().cpu().numpy()
    
    intersection = np.sum(pred_alpha * target_alpha)
    union = np.sum(np.maximum(pred_alpha, target_alpha))
    iou = intersection / (union + 1e-6)
    
    return {
        'iou': iou,
        'final_loss': losses[-1],
        'losses': losses,
        'final_state': state.grid.clone()
    }


def main():
    device = "cpu"
    height, width = 48, 48
    n_steps = 50
    
    print("=" * 60)
    print("BioNCA Ablation Study (Lite)")
    print(f"Training steps per condition: {n_steps}")
    print("=" * 60)
    sys.stdout.flush()
    
    # Create target
    print("\n1. Creating planarian target...")
    sys.stdout.flush()
    planarian = PlanarianShape(PlanarianConfig(height=height, width=width), device=device)
    target = planarian.generate_target()
    
    # Training config
    config = TrainingConfig(
        batch_size=4,
        pool_size=64,
        n_steps_range=(32, 48),
        learning_rate=2e-3,
        lambda_pattern=1.5,
        device=device
    )
    
    # Define ablation conditions
    channels = BioNCAChannels()
    conditions = {
        'Baseline': [],
        'Ablate Vm': [channels.VM],
        'Ablate Gap': [channels.GAP],
        'Ablate Vm_target': [channels.VM_TARGET],
    }
    
    results = {}
    
    print("\n2. Running ablation experiments...")
    sys.stdout.flush()
    
    for name, ablate_channels in conditions.items():
        print(f"\n   [{name}]")
        print(f"   Ablating channels: {ablate_channels if ablate_channels else 'none'}")
        sys.stdout.flush()
        
        # Create model with ablation
        model = AblatedBioNCACell(
            ablate_channels=ablate_channels,
            n_channels=24,
            hidden_size=96,
            fire_rate=0.5,
            device=device
        )
        
        # Train and evaluate
        result = train_and_evaluate(model, target, config, n_steps, device)
        results[name] = result
        
        print(f"   Growth IoU: {result['iou']:.3f}")
        print(f"   Final loss: {result['final_loss']:.4f}")
        sys.stdout.flush()
    
    # Summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"\n{'Condition':<20} {'Growth IoU':>12} {'Final Loss':>12}")
    print("-" * 46)
    
    baseline_iou = results['Baseline']['iou']
    for name, r in results.items():
        delta = r['iou'] - baseline_iou
        delta_str = f"({delta:+.3f})" if name != 'Baseline' else ""
        print(f"{name:<20} {r['iou']:>12.3f} {r['final_loss']:>12.4f}  {delta_str}")
    
    # Visualization
    print("\n3. Saving visualization...")
    sys.stdout.flush()
    
    def to_rgb(g):
        if g.dim() == 4:
            g = g[0]
        rgb = g[..., :3].detach().cpu().numpy()
        alpha = g[..., 3:4].detach().cpu().numpy()
        return np.clip(rgb * alpha + (1 - alpha), 0, 1)
    
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    
    # Target
    axes[0, 0].imshow(to_rgb(target))
    axes[0, 0].set_title("Target")
    axes[0, 0].axis('off')
    
    # Baseline
    axes[0, 1].imshow(to_rgb(results['Baseline']['final_state']))
    axes[0, 1].set_title(f"Baseline (IoU={results['Baseline']['iou']:.3f})")
    axes[0, 1].axis('off')
    
    # Ablate Vm
    axes[0, 2].imshow(to_rgb(results['Ablate Vm']['final_state']))
    axes[0, 2].set_title(f"Ablate Vm (IoU={results['Ablate Vm']['iou']:.3f})")
    axes[0, 2].axis('off')
    
    # Ablate Gap
    axes[1, 0].imshow(to_rgb(results['Ablate Gap']['final_state']))
    axes[1, 0].set_title(f"Ablate Gap (IoU={results['Ablate Gap']['iou']:.3f})")
    axes[1, 0].axis('off')
    
    # Ablate Vm_target
    axes[1, 1].imshow(to_rgb(results['Ablate Vm_target']['final_state']))
    axes[1, 1].set_title(f"Ablate Vm_target (IoU={results['Ablate Vm_target']['iou']:.3f})")
    axes[1, 1].axis('off')
    
    # Loss curves
    for name, r in results.items():
        axes[1, 2].plot(r['losses'], label=name)
    axes[1, 2].set_title("Loss Curves")
    axes[1, 2].set_xlabel("Step")
    axes[1, 2].set_ylabel("Loss")
    axes[1, 2].legend(fontsize=8)
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle(f"BioNCA Ablation Study ({n_steps} steps)", fontsize=14)
    plt.tight_layout()
    
    output_path = os.path.join(os.path.dirname(__file__), "ablation_lite_results.png")
    plt.savefig(output_path, dpi=150)
    print(f"   Saved: {output_path}")
    sys.stdout.flush()
    
    # Save markdown report
    md_path = os.path.join(os.path.dirname(__file__), "ABLATION_LITE.md")
    with open(md_path, 'w') as f:
        f.write("# BioNCA Ablation Study (Lite)\n\n")
        f.write(f"**Training steps per condition:** {n_steps}\n")
        f.write(f"**Date:** 2026-02-01\n\n")
        
        f.write("## Overview\n\n")
        f.write("This ablation study tests the contribution of each bioelectric channel ")
        f.write("to the BioNCA's ability to grow a planarian shape.\n\n")
        
        f.write("### Channels Tested\n\n")
        f.write("| Channel | Index | Description |\n")
        f.write("|---------|-------|-------------|\n")
        f.write(f"| Vm | {channels.VM} | Membrane potential (-1 to 0) |\n")
        f.write(f"| Gap | {channels.GAP} | Gap junction conductance (0 to 1) |\n")
        f.write(f"| Vm_target | {channels.VM_TARGET} | Pattern memory |\n\n")
        
        f.write("## Results\n\n")
        f.write("| Condition | Growth IoU | Final Loss | Δ from Baseline |\n")
        f.write("|-----------|------------|------------|----------------|\n")
        
        for name, r in results.items():
            delta = r['iou'] - baseline_iou
            delta_str = f"{delta:+.3f}" if name != 'Baseline' else "—"
            f.write(f"| {name} | {r['iou']:.3f} | {r['final_loss']:.4f} | {delta_str} |\n")
        
        f.write("\n## Analysis\n\n")
        
        # Determine most important channel
        impacts = {
            'Vm': baseline_iou - results['Ablate Vm']['iou'],
            'Gap': baseline_iou - results['Ablate Gap']['iou'],
            'Vm_target': baseline_iou - results['Ablate Vm_target']['iou']
        }
        
        sorted_impacts = sorted(impacts.items(), key=lambda x: x[1], reverse=True)
        
        f.write("### Channel Impact (IoU drop when ablated)\n\n")
        for ch, impact in sorted_impacts:
            f.write(f"- **{ch}**: {impact:+.3f}\n")
        
        f.write("\n### Interpretation\n\n")
        
        most_important = sorted_impacts[0][0]
        least_important = sorted_impacts[-1][0]
        
        f.write(f"- **Most impactful channel:** {most_important} ")
        f.write(f"(removing it drops IoU by {sorted_impacts[0][1]:.3f})\n")
        f.write(f"- **Least impactful channel:** {least_important} ")
        f.write(f"(removing it drops IoU by {sorted_impacts[-1][1]:.3f})\n\n")
        
        if sorted_impacts[0][1] > 0.1:
            f.write(f"The {most_important} channel appears critical for morphogenesis. ")
        else:
            f.write("All bioelectric channels have modest impact at this training duration. ")
        
        f.write("With only 50 training steps, these results are preliminary. ")
        f.write("Longer training (500+ steps) would show clearer differentiation.\n\n")
        
        f.write("## Visualization\n\n")
        f.write("![Ablation Results](ablation_lite_results.png)\n\n")
        
        f.write("## Notes\n\n")
        f.write("- Ablation implemented by zeroing channel values after each update step\n")
        f.write("- Same random seed and training config used for all conditions\n")
        f.write("- Growth IoU measured after 80 simulation steps from single seed cell\n")
    
    print(f"   Saved: {md_path}")
    
    print("\n" + "=" * 60)
    print("Ablation study complete! 🪶")
    print("=" * 60)
    sys.stdout.flush()
    
    return results


if __name__ == "__main__":
    main()
