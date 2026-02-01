#!/usr/bin/env python3
"""
Ablation Study: Which bioelectric channels matter for regeneration?

Tests:
1. Full BioNCA (all channels)
2. No Vm (membrane potential zeroed)
3. No gap junctions (conductance fixed)
4. No Vm_target (target potential zeroed)
5. No polarity (gradient zeroed)
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import matplotlib.pyplot as plt
from src.cell import BioNCACell, BioNCAState, BioNCAChannels
from src.training import BioNCATrainer, TrainingConfig
from src.planarian import PlanarianShape, PlanarianConfig

CHANNELS = BioNCAChannels()


def ablate_channels(grid: torch.Tensor, condition: str) -> torch.Tensor:
    """Apply ablation to the grid based on condition."""
    if condition == 'no_vm':
        grid[:, CHANNELS.VM, :, :] = 0  # Zero membrane potential
    elif condition == 'no_gap':
        grid[:, CHANNELS.GAP, :, :] = 1.0  # Fix gap conductance to max
    elif condition == 'no_vm_target':
        grid[:, CHANNELS.VM_TARGET, :, :] = 0  # Zero target Vm
    elif condition == 'no_polarity':
        grid[:, CHANNELS.POLARITY_X, :, :] = 0  # Zero polarity X
        grid[:, CHANNELS.POLARITY_Y, :, :] = 0  # Zero polarity Y
    return grid


def train_with_ablation(
    condition: str,
    target: torch.Tensor,
    device: str,
    n_steps: int = 200
) -> tuple:
    """Train a model with specific channel ablation during inference."""
    model = BioNCACell(
        n_channels=24,
        hidden_size=64,
        fire_rate=0.5,
        device=device
    )
    
    config = TrainingConfig(
        batch_size=2,
        pool_size=32,
        n_steps_range=(32, 48),
        learning_rate=2e-3,
        lambda_pattern=1.0,
        lambda_bioelectric=0.1,
        lambda_gap=0.05,
        lambda_polarity=0.05,
        damage_prob=0.2,
        device=device
    )
    
    trainer = BioNCATrainer(model, target, config)
    trainer.train(n_steps, log_interval=100)
    
    return model, trainer.history


def test_growth(
    model: BioNCACell,
    target: torch.Tensor,
    condition: str,
    device: str,
    n_steps: int = 64
) -> tuple:
    """Test growth from seed with ablation applied."""
    batch, channels, height, width = target.shape
    
    # Create seed state
    seed = torch.zeros(1, 24, height, width, device=device)
    seed[:, CHANNELS.ALPHA, height//2, width//2] = 1.0  # Alpha seed at center
    
    grid = seed.clone()
    
    model.eval()
    with torch.no_grad():
        for _ in range(n_steps):
            grid = ablate_channels(grid, condition)
            grid = model(grid)
    
    # Calculate IoU
    pred_alpha = (grid[0, CHANNELS.ALPHA] > 0.1).float().cpu().numpy()
    target_alpha = (target[0, CHANNELS.ALPHA] > 0.1).float().cpu().numpy()
    
    intersection = np.sum(pred_alpha * target_alpha)
    union = np.sum(np.maximum(pred_alpha, target_alpha))
    iou = intersection / (union + 1e-6)
    
    return grid, iou


def test_regeneration(
    model: BioNCACell,
    grown_grid: torch.Tensor,
    target: torch.Tensor,
    condition: str,
    device: str,
    n_steps: int = 80
) -> float:
    """Test regeneration after head removal."""
    batch, channels, height, width = grown_grid.shape
    
    # Cut off top half (head)
    grid = grown_grid.clone()
    grid[:, CHANNELS.ALPHA, :height//2, :] = 0
    grid[:, :3, :height//2, :] = 0  # Also clear RGB
    
    model.eval()
    with torch.no_grad():
        for _ in range(n_steps):
            grid = ablate_channels(grid, condition)
            grid = model(grid)
    
    # Calculate regeneration IoU
    pred_alpha = (grid[0, CHANNELS.ALPHA] > 0.1).float().cpu().numpy()
    target_alpha = (target[0, CHANNELS.ALPHA] > 0.1).float().cpu().numpy()
    
    intersection = np.sum(pred_alpha * target_alpha)
    union = np.sum(np.maximum(pred_alpha, target_alpha))
    regen_iou = intersection / (union + 1e-6)
    
    return regen_iou


def run_ablation():
    device = 'cpu'
    grid_size = 48
    
    print("=" * 60)
    print("ABLATION STUDY: Bioelectric Channel Contributions")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Grid size: {grid_size}x{grid_size}")
    print()
    
    # Create planarian target
    print("Creating planarian target...")
    config = PlanarianConfig(height=grid_size, width=grid_size)
    planarian = PlanarianShape(config, device=device)
    target = planarian.generate_target()
    
    conditions = [
        ('full', 'Full BioNCA'),
        ('no_vm', 'No Vm (membrane potential)'),
        ('no_gap', 'No Gap Junctions'),
        ('no_vm_target', 'No Vm_target'),
        ('no_polarity', 'No Polarity'),
    ]
    
    results = {}
    
    for condition, label in conditions:
        print(f"\n{'='*50}")
        print(f"Testing: {label}")
        print("="*50)
        
        # Train model
        print("Training...")
        model, history = train_with_ablation(
            condition, target, device, n_steps=500
        )
        final_loss = history['total'][-1] if history['total'] else 0.0
        print(f"  Final training loss: {final_loss:.4f}")
        
        # Test growth
        print("Testing growth...")
        grown_grid, growth_iou = test_growth(model, target, condition, device)
        print(f"  Growth IoU: {growth_iou:.3f}")
        
        # Test regeneration
        print("Testing regeneration...")
        regen_iou = test_regeneration(model, grown_grid, target, condition, device)
        print(f"  Regen IoU: {regen_iou:.3f}")
        
        results[condition] = {
            'label': label,
            'final_loss': final_loss,
            'growth_iou': growth_iou,
            'regen_iou': regen_iou,
            'grid': grown_grid[0, :4].detach().cpu().numpy()
        }
    
    # Generate visualization
    print("\n" + "="*60)
    print("Generating visualizations...")
    print("="*60)
    
    fig, axes = plt.subplots(2, len(conditions), figsize=(4*len(conditions), 8))
    
    for i, (condition, data) in enumerate(results.items()):
        # Growth result visualization
        rgb = np.transpose(data['grid'][:3], (1, 2, 0))
        rgb = np.clip(rgb, 0, 1)
        axes[0, i].imshow(rgb)
        axes[0, i].set_title(f"{data['label']}\nGrowth IoU={data['growth_iou']:.2f}")
        axes[0, i].axis('off')
        
        # Bar chart of metrics
        axes[1, i].bar(['Growth', 'Regen'], 
                       [data['growth_iou'], data['regen_iou']],
                       color=['steelblue', 'coral'])
        axes[1, i].set_ylim(0, 1)
        axes[1, i].set_ylabel('IoU')
    
    plt.suptitle('Ablation Study: Bioelectric Channel Contributions', fontsize=14, y=1.02)
    plt.tight_layout()
    
    output_path = os.path.join(os.path.dirname(__file__), '..', 'ablation_results.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    
    # Print summary table
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Condition':<30} {'Growth IoU':>12} {'Regen IoU':>12} {'Loss':>10}")
    print("-" * 65)
    
    baseline_growth = results['full']['growth_iou']
    baseline_regen = results['full']['regen_iou']
    
    for condition, data in results.items():
        growth_delta = data['growth_iou'] - baseline_growth
        regen_delta = data['regen_iou'] - baseline_regen
        
        growth_str = f"{data['growth_iou']:.3f}"
        regen_str = f"{data['regen_iou']:.3f}"
        
        if condition != 'full':
            growth_str += f" ({growth_delta:+.3f})"
            regen_str += f" ({regen_delta:+.3f})"
        
        print(f"{data['label']:<30} {growth_str:>12} {regen_str:>12} {data['final_loss']:>10.4f}")
    
    # Determine critical vs optional channels
    print("\n" + "=" * 60)
    print("CHANNEL CRITICALITY ANALYSIS")
    print("=" * 60)
    
    critical_threshold = 0.15  # More than 15% drop = critical
    
    critical_channels = []
    optional_channels = []
    
    for condition, data in results.items():
        if condition == 'full':
            continue
        
        growth_drop = baseline_growth - data['growth_iou']
        regen_drop = baseline_regen - data['regen_iou']
        max_drop = max(growth_drop, regen_drop)
        
        channel_name = data['label'].replace('No ', '')
        
        if max_drop > critical_threshold:
            critical_channels.append((channel_name, max_drop))
        else:
            optional_channels.append((channel_name, max_drop))
    
    print("\nCRITICAL CHANNELS (>15% performance drop):")
    for channel, drop in sorted(critical_channels, key=lambda x: -x[1]):
        print(f"  - {channel}: {drop:.1%} drop")
    
    print("\nOPTIONAL CHANNELS (<15% performance drop):")
    for channel, drop in sorted(optional_channels, key=lambda x: -x[1]):
        print(f"  - {channel}: {drop:.1%} drop")
    
    return results


if __name__ == '__main__':
    results = run_ablation()
