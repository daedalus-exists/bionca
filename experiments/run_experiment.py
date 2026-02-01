#!/usr/bin/env python3
"""
BioNCA Main Experiment Runner

This script:
1. Trains a BioNCA model on the planarian target
2. Runs regeneration experiments
3. Compares against standard NCA baseline
4. Generates visualizations and metrics
"""

import os
import sys
import argparse
import json
from datetime import datetime

import torch
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.cell import BioNCACell, BioNCAState, BioNCAChannels
from src.training import BioNCATrainer, TrainingConfig
from src.planarian import (
    PlanarianShape, PlanarianConfig,
    RegenerationExperiment, BioelectricManipulation,
    BenchmarkSuite
)
from src.visualization import Visualizer, plot_planarian_comparison


def create_standard_nca(device: str = "cpu"):
    """Create a standard NCA (without bioelectric constraints) for comparison."""
    # Use the same architecture but without bioelectric constraints
    model = BioNCACell(
        n_channels=24,
        hidden_size=128,
        fire_rate=0.5,
        device=device
    )
    # Disable bioelectric constraints by zeroing relevant parameters
    model.tau_vm.data.zero_()
    return model


def train_model(
    model: BioNCACell,
    target: torch.Tensor,
    n_steps: int = 2000,
    device: str = "cpu",
    name: str = "BioNCA"
) -> dict:
    """Train a model and return training history."""
    print(f"\n{'='*50}")
    print(f"Training {name}")
    print(f"{'='*50}\n")
    
    config = TrainingConfig(
        batch_size=8,
        pool_size=256,
        n_steps_range=(64, 96),
        learning_rate=2e-3,
        lambda_pattern=1.0,
        lambda_bioelectric=0.1,
        lambda_gap=0.05,
        lambda_polarity=0.05,
        damage_prob=0.3,
        device=device
    )
    
    trainer = BioNCATrainer(model, target, config)
    
    def callback(step, losses):
        if step % 500 == 0:
            print(f"  Step {step}: total={losses['total']:.4f}")
    
    trainer.train(n_steps, log_interval=200, callback=callback)
    
    return trainer.history


def run_benchmarks(
    model: BioNCACell,
    planarian: PlanarianShape,
    device: str = "cpu"
) -> dict:
    """Run benchmark suite on a trained model."""
    benchmark = BenchmarkSuite(model, planarian, device)
    return benchmark.run_all()


def visualize_results(
    model: BioNCACell,
    planarian: PlanarianShape,
    output_dir: str,
    device: str = "cpu"
):
    """Generate visualizations."""
    os.makedirs(output_dir, exist_ok=True)
    
    vis = Visualizer()
    experiment = RegenerationExperiment(planarian, model, device)
    
    # 1. Growth from seed
    print("Generating growth visualization...")
    states = experiment.grow_from_seed(n_steps=100)
    
    fig = vis.plot_state(states[-1], title="Grown Planarian")
    fig.savefig(os.path.join(output_dir, "growth_final.png"), dpi=150)
    plt.close(fig)
    
    fig = vis.plot_regeneration(states, title="Growth from Seed")
    fig.savefig(os.path.join(output_dir, "growth_sequence.png"), dpi=150)
    plt.close(fig)
    
    # 2. Transverse cut regeneration
    print("Generating regeneration visualization...")
    head_hist, tail_hist = experiment.transverse_cut()
    
    fig = plot_planarian_comparison(
        states[-1],
        head_hist[-1],
        tail_hist[-1]
    )
    fig.savefig(os.path.join(output_dir, "regeneration_transverse.png"), dpi=150)
    plt.close(fig)
    
    # 3. Fragment regeneration
    print("Generating fragment visualization...")
    frag_hist = experiment.fragment_experiment()
    
    fig = vis.plot_regeneration(frag_hist, title="Fragment Regeneration", n_frames=8)
    fig.savefig(os.path.join(output_dir, "fragment_regeneration.png"), dpi=150)
    plt.close(fig)
    
    # 4. Two-headed induction attempt
    print("Generating two-headed manipulation visualization...")
    manipulation = BioelectricManipulation(model, device)
    two_head_hist = manipulation.two_headed_induction(planarian)
    
    fig = vis.plot_regeneration(two_head_hist, title="Two-Headed Induction Attempt", n_frames=6)
    fig.savefig(os.path.join(output_dir, "two_headed_attempt.png"), dpi=150)
    plt.close(fig)
    
    print(f"Visualizations saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="BioNCA Experiment Runner")
    parser.add_argument("--device", type=str, default="cpu",
                       help="Device to use (cpu or cuda)")
    parser.add_argument("--train-steps", type=int, default=2000,
                       help="Number of training steps")
    parser.add_argument("--output-dir", type=str, default="results",
                       help="Output directory for results")
    parser.add_argument("--compare-baseline", action="store_true",
                       help="Compare against standard NCA baseline")
    parser.add_argument("--skip-training", action="store_true",
                       help="Skip training (load existing model)")
    
    args = parser.parse_args()
    
    # Setup
    device = args.device
    output_dir = os.path.join(os.path.dirname(__file__), '..', args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("BioNCA: Bioelectric Neural Cellular Automata")
    print("="*60)
    print(f"Device: {device}")
    print(f"Training steps: {args.train_steps}")
    print(f"Output directory: {output_dir}")
    print()
    
    # Create planarian target
    print("Creating planarian target...")
    planarian_config = PlanarianConfig(height=64, width=64)
    planarian = PlanarianShape(planarian_config, device=device)
    target = planarian.generate_target()
    
    # Visualize target
    vis = Visualizer()
    fig = vis.plot_state(target, title="Target Planarian")
    fig.savefig(os.path.join(output_dir, "target.png"), dpi=150)
    plt.close(fig)
    
    # Create and train BioNCA model
    print("\nInitializing BioNCA model...")
    bionca_model = BioNCACell(
        n_channels=24,
        hidden_size=128,
        fire_rate=0.5,
        device=device
    )
    
    if not args.skip_training:
        bionca_history = train_model(
            bionca_model, target,
            n_steps=args.train_steps,
            device=device,
            name="BioNCA"
        )
        
        # Save training history
        with open(os.path.join(output_dir, "bionca_history.json"), 'w') as f:
            json.dump(bionca_history, f)
        
        # Plot training history
        fig = vis.plot_training_history(bionca_history)
        fig.savefig(os.path.join(output_dir, "bionca_training.png"), dpi=150)
        plt.close(fig)
        
        # Save model
        torch.save(bionca_model.state_dict(), 
                   os.path.join(output_dir, "bionca_model.pt"))
    
    # Run benchmarks
    print("\n" + "="*50)
    print("Running Benchmarks")
    print("="*50)
    
    bionca_results = run_benchmarks(bionca_model, planarian, device)
    
    print("\nBioNCA Results:")
    for task, metrics in bionca_results.items():
        print(f"  {task}: {metrics}")
    
    # Optional: Compare with baseline
    if args.compare_baseline:
        print("\nTraining baseline (standard NCA)...")
        baseline_model = create_standard_nca(device)
        
        baseline_history = train_model(
            baseline_model, target,
            n_steps=args.train_steps,
            device=device,
            name="Standard NCA (baseline)"
        )
        
        baseline_results = run_benchmarks(baseline_model, planarian, device)
        
        print("\nBaseline Results:")
        for task, metrics in baseline_results.items():
            print(f"  {task}: {metrics}")
        
        # Save comparison
        comparison = {
            "bionca": bionca_results,
            "baseline": baseline_results
        }
        with open(os.path.join(output_dir, "comparison.json"), 'w') as f:
            json.dump(comparison, f, indent=2)
    
    # Generate visualizations
    print("\n" + "="*50)
    print("Generating Visualizations")
    print("="*50)
    
    visualize_results(bionca_model, planarian, output_dir, device)
    
    # Save final results
    results = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "device": device,
            "train_steps": args.train_steps,
        },
        "benchmarks": bionca_results
    }
    
    with open(os.path.join(output_dir, "results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*60)
    print("Experiment Complete!")
    print("="*60)
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
