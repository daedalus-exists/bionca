#!/usr/bin/env python3
"""
Two-Headed Planarian Induction Study

Replicates Levin's famous experiment:
- Normal planarians: cut in half → each fragment regenerates missing parts
- Vm manipulation: changing membrane potential can cause altered regeneration outcomes

Key insight: The bioelectric pattern encodes anatomical target state.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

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
    print("TWO-HEADED PLANARIAN INDUCTION STUDY")
    print("=" * 60)
    
    # 1. Create target
    print("\n1. Creating planarian target...")
    planarian = PlanarianShape(PlanarianConfig(height=height, width=width), device=device)
    target = planarian.generate_target()
    
    # 2. Train model
    print("\n2. Training BioNCA model (150 steps)...")
    model = BioNCACell(
        n_channels=24,
        hidden_size=96,
        fire_rate=0.5,
        device=device
    )
    
    config = TrainingConfig(
        batch_size=4,
        pool_size=64,
        n_steps_range=(32, 48),
        learning_rate=2e-3,
        device=device
    )
    
    trainer = BioNCATrainer(model, target, config)
    
    for step in range(150):
        losses = trainer.train_step()
        if step % 50 == 0:
            print(f"   Step {step}: loss={losses['total']:.4f}")
    
    print(f"   Final: loss={losses['total']:.4f}")
    
    # 3. Grow complete organism
    print("\n3. Growing complete organism...")
    model.eval()
    
    with torch.no_grad():
        state = BioNCAState(height, width, 1, device).seed()
        for _ in range(80):
            state = model(state)
    
    grown = state.grid.clone()
    
    # 4. Cut in half
    print("\n4. Cutting organism in half...")
    cut_pos = height // 2
    
    # Head fragment (keep top half)
    head_frag = BioNCAState(height, width, 1, device)
    head_frag.grid = grown.clone()
    head_frag.grid[:, cut_pos:, :, :] = 0  # Clear bottom
    
    # Tail fragment (keep bottom half)
    tail_frag = BioNCAState(height, width, 1, device)
    tail_frag.grid = grown.clone()
    tail_frag.grid[:, :cut_pos, :, :] = 0  # Clear top
    
    results = []
    
    # 5. Condition 1: Control regeneration
    print("\n5. Control regeneration...")
    with torch.no_grad():
        ctrl_head = BioNCAState(height, width, 1, device)
        ctrl_head.grid = head_frag.grid.clone()
        ctrl_tail = BioNCAState(height, width, 1, device)
        ctrl_tail.grid = tail_frag.grid.clone()
        
        for _ in range(100):
            ctrl_head = model(ctrl_head)
            ctrl_tail = model(ctrl_tail)
    
    results.append(('Control', ctrl_head.grid.clone(), ctrl_tail.grid.clone()))
    
    # 6. Condition 2: Vm manipulation
    print("\n6. Vm manipulation (induce head signal at both wounds)...")
    with torch.no_grad():
        manip_head = BioNCAState(height, width, 1, device)
        manip_head.grid = head_frag.grid.clone()
        # Set "head" Vm at wound site (more hyperpolarized = head identity)
        manip_head.grid[:, cut_pos-5:cut_pos, :, 4] = -0.9  # Vm
        manip_head.grid[:, cut_pos-5:cut_pos, :, 5] = -0.9  # Vm_target
        
        manip_tail = BioNCAState(height, width, 1, device)
        manip_tail.grid = tail_frag.grid.clone()
        # Set "head" Vm at wound site
        manip_tail.grid[:, cut_pos:cut_pos+5, :, 4] = -0.9
        manip_tail.grid[:, cut_pos:cut_pos+5, :, 5] = -0.9
        
        for step in range(100):
            # Maintain Vm manipulation during first 30 steps
            if step < 30:
                manip_head.grid[:, cut_pos-5:cut_pos, :, 4] = -0.9
                manip_tail.grid[:, cut_pos:cut_pos+5, :, 4] = -0.9
            
            manip_head = model(manip_head)
            manip_tail = model(manip_tail)
    
    results.append(('Vm Manipulated', manip_head.grid.clone(), manip_tail.grid.clone()))
    
    # 7. Condition 3: Gap junction block
    print("\n7. Gap junction block...")
    with torch.no_grad():
        gap_head = BioNCAState(height, width, 1, device)
        gap_head.grid = head_frag.grid.clone()
        gap_head.grid[:, :, :, 6] = 0.0  # Block gap junctions
        
        gap_tail = BioNCAState(height, width, 1, device)
        gap_tail.grid = tail_frag.grid.clone()
        gap_tail.grid[:, :, :, 6] = 0.0
        
        for step in range(100):
            # Maintain gap block
            gap_head.grid[:, :, :, 6] = 0.0
            gap_tail.grid[:, :, :, 6] = 0.0
            
            gap_head = model(gap_head)
            gap_tail = model(gap_tail)
    
    results.append(('Gap Blocked', gap_head.grid.clone(), gap_tail.grid.clone()))
    
    # 8. Visualize
    print("\n8. Generating visualization...")
    
    def to_rgb(g):
        if g.dim() == 4:
            g = g[0]
        rgb = g[..., :3].detach().cpu().numpy()
        alpha = g[..., 3:4].detach().cpu().numpy()
        return np.clip(rgb * alpha + (1 - alpha), 0, 1)
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    for row, (label, head_result, tail_result) in enumerate(results):
        # Head fragment initial
        axes[row, 0].imshow(to_rgb(head_frag.grid))
        axes[row, 0].set_title(f'{label}\nHead Fragment')
        axes[row, 0].axis('off')
        
        # Head result
        axes[row, 1].imshow(to_rgb(head_result))
        axes[row, 1].set_title('After 100 Steps')
        axes[row, 1].axis('off')
        
        # Tail fragment initial
        axes[row, 2].imshow(to_rgb(tail_frag.grid))
        axes[row, 2].set_title(f'{label}\nTail Fragment')
        axes[row, 2].axis('off')
        
        # Tail result
        axes[row, 3].imshow(to_rgb(tail_result))
        axes[row, 3].set_title('After 100 Steps')
        axes[row, 3].axis('off')
    
    plt.suptitle('Two-Headed Planarian Induction: Control vs Vm Manipulation vs Gap Block', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'two_headed_detailed.png')
    plt.savefig(output_path, dpi=150)
    print(f"\nSaved: {output_path}")
    
    # 9. Calculate IoU metrics
    print("\n" + "=" * 60)
    print("REGENERATION IoU METRICS")
    print("=" * 60)
    
    target_alpha = (target[0, ..., 3] > 0.1).float().cpu().numpy()
    
    for label, head_result, tail_result in results:
        # Combined regeneration IoU
        head_alpha = (head_result[0, ..., 3] > 0.1).float().cpu().numpy()
        tail_alpha = (tail_result[0, ..., 3] > 0.1).float().cpu().numpy()
        
        # IoU for each fragment
        head_inter = np.sum(head_alpha * target_alpha)
        head_union = np.sum(np.maximum(head_alpha, target_alpha))
        head_iou = head_inter / (head_union + 1e-6)
        
        tail_inter = np.sum(tail_alpha * target_alpha)
        tail_union = np.sum(np.maximum(tail_alpha, target_alpha))
        tail_iou = tail_inter / (tail_union + 1e-6)
        
        print(f"\n{label}:")
        print(f"  Head fragment IoU: {head_iou:.3f}")
        print(f"  Tail fragment IoU: {tail_iou:.3f}")
    
    print("\n" + "=" * 60)
    print("Study complete! 🪶")
    print("=" * 60)


if __name__ == "__main__":
    main()
