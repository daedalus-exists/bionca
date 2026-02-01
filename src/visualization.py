"""
Visualization Module for BioNCA

Provides:
- State grid visualization (RGBA, Vm, Gap, Polarity)
- Training progress plots
- Regeneration animations
- Bioelectric pattern analysis
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyArrowPatch
from typing import Optional, List, Tuple
import io

from .cell import BioNCAChannels


class Visualizer:
    """
    Visualization utilities for BioNCA.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        self.channels = BioNCAChannels()
        
        # Colormap for membrane potential
        # Blue (polarized, -1) to Red (depolarized, 0)
        self.vm_cmap = plt.cm.RdBu_r
        
        # Colormap for gap junctions
        self.gap_cmap = plt.cm.Greens
    
    def to_rgb(self, state: torch.Tensor) -> np.ndarray:
        """Convert state to RGB image for display."""
        if state.dim() == 4:
            state = state[0]  # Take first batch element
        
        rgb = state[..., :3].detach().cpu().numpy()
        alpha = state[..., 3:4].detach().cpu().numpy()
        
        # Composite over white background
        rgb = rgb * alpha + (1 - alpha)
        return np.clip(rgb, 0, 1)
    
    def plot_state(
        self,
        state: torch.Tensor,
        title: str = "BioNCA State",
        show_bioelectric: bool = True,
        show_polarity: bool = True,
        ax: Optional[plt.Axes] = None
    ) -> plt.Figure:
        """
        Plot the current state with optional bioelectric overlays.
        """
        if ax is None:
            if show_bioelectric and show_polarity:
                fig, axes = plt.subplots(2, 2, figsize=self.figsize)
                axes = axes.flatten()
            elif show_bioelectric or show_polarity:
                fig, axes = plt.subplots(1, 3, figsize=self.figsize)
            else:
                fig, ax = plt.subplots(1, 1, figsize=(6, 6))
                axes = [ax]
        else:
            fig = ax.figure
            axes = [ax]
        
        if state.dim() == 4:
            state = state[0]
        state = state.detach().cpu()
        
        # 1. RGB image
        rgb = self.to_rgb(state.unsqueeze(0))
        axes[0].imshow(rgb)
        axes[0].set_title("Pattern")
        axes[0].axis('off')
        
        if show_bioelectric and len(axes) > 1:
            # 2. Membrane potential
            vm = state[..., self.channels.VM].numpy()
            alpha = state[..., self.channels.ALPHA].numpy()
            
            # Mask by alpha
            vm_masked = np.ma.masked_where(alpha < 0.1, vm)
            
            im = axes[1].imshow(vm_masked, cmap=self.vm_cmap, vmin=-1, vmax=0)
            axes[1].set_title("Membrane Potential (Vm)")
            axes[1].axis('off')
            plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
            
            # 3. Gap junction
            gap = state[..., self.channels.GAP].numpy()
            gap_masked = np.ma.masked_where(alpha < 0.1, gap)
            
            im = axes[2].imshow(gap_masked, cmap=self.gap_cmap, vmin=0, vmax=1)
            axes[2].set_title("Gap Junction Conductance")
            axes[2].axis('off')
            plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
        
        if show_polarity and len(axes) > 3:
            # 4. Polarity field
            polarity_x = state[..., self.channels.POLARITY_X].numpy()
            polarity_y = state[..., self.channels.POLARITY_Y].numpy()
            alpha = state[..., self.channels.ALPHA].numpy()
            
            # Downsample for quiver plot
            step = max(1, state.shape[0] // 20)
            y, x = np.mgrid[0:state.shape[0]:step, 0:state.shape[1]:step]
            
            px = polarity_x[::step, ::step]
            py = polarity_y[::step, ::step]
            a = alpha[::step, ::step]
            
            # Mask by alpha
            px = np.where(a > 0.1, px, 0)
            py = np.where(a > 0.1, py, 0)
            
            # Background
            axes[3].imshow(rgb, alpha=0.3)
            
            # Quiver
            axes[3].quiver(x, y, px, py, 
                          color='black', alpha=0.7, scale=20)
            axes[3].set_title("Polarity Field")
            axes[3].axis('off')
        
        fig.suptitle(title)
        plt.tight_layout()
        return fig
    
    def plot_training_history(
        self,
        history: List[dict],
        ax: Optional[plt.Axes] = None
    ) -> plt.Figure:
        """Plot training loss history."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        else:
            fig = ax.figure
        
        # Extract loss components
        steps = range(len(history))
        
        for key in history[0].keys():
            values = [h[key] for h in history]
            ax.plot(steps, values, label=key, alpha=0.7)
        
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Loss")
        ax.set_yscale("log")
        ax.legend()
        ax.set_title("Training History")
        ax.grid(True, alpha=0.3)
        
        return fig
    
    def plot_regeneration(
        self,
        states: List[torch.Tensor],
        title: str = "Regeneration",
        n_frames: int = 6
    ) -> plt.Figure:
        """
        Plot regeneration sequence.
        
        Args:
            states: List of state tensors over time
            title: Plot title
            n_frames: Number of frames to show
        """
        # Sample frames evenly
        indices = np.linspace(0, len(states) - 1, n_frames, dtype=int)
        
        fig, axes = plt.subplots(1, n_frames, figsize=(3 * n_frames, 3))
        
        for i, idx in enumerate(indices):
            state = states[idx]
            rgb = self.to_rgb(state)
            axes[i].imshow(rgb)
            axes[i].set_title(f"t={idx}")
            axes[i].axis('off')
        
        fig.suptitle(title)
        plt.tight_layout()
        return fig
    
    def plot_comparison(
        self,
        state1: torch.Tensor,
        state2: torch.Tensor,
        target: torch.Tensor,
        labels: Tuple[str, str] = ("BioNCA", "Standard NCA")
    ) -> plt.Figure:
        """
        Compare two models' outputs against target.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        
        axes[0].imshow(self.to_rgb(target))
        axes[0].set_title("Target")
        axes[0].axis('off')
        
        axes[1].imshow(self.to_rgb(state1))
        axes[1].set_title(labels[0])
        axes[1].axis('off')
        
        axes[2].imshow(self.to_rgb(state2))
        axes[2].set_title(labels[1])
        axes[2].axis('off')
        
        plt.tight_layout()
        return fig
    
    def create_animation_frames(
        self,
        states: List[torch.Tensor],
        include_vm: bool = True
    ) -> List[np.ndarray]:
        """
        Create frames for animation.
        
        Returns list of numpy arrays suitable for imageio.
        """
        frames = []
        
        for state in states:
            if include_vm:
                fig = self.plot_state(state, show_bioelectric=True, show_polarity=False)
            else:
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.imshow(self.to_rgb(state))
                ax.axis('off')
            
            # Convert figure to numpy array
            fig.canvas.draw()
            
            # Get the buffer
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)
            
            # Read as numpy
            import PIL.Image
            img = PIL.Image.open(buf)
            frame = np.array(img)
            frames.append(frame)
            
            plt.close(fig)
        
        return frames
    
    def save_animation(
        self,
        states: List[torch.Tensor],
        filename: str,
        fps: int = 10,
        include_vm: bool = False
    ):
        """
        Save animation to file.
        
        Requires imageio.
        """
        try:
            import imageio
        except ImportError:
            print("imageio required for animation. Install with: pip install imageio")
            return
        
        frames = self.create_animation_frames(states, include_vm=include_vm)
        imageio.mimsave(filename, frames, fps=fps)
        print(f"Saved animation to {filename}")


def plot_planarian_comparison(
    original: torch.Tensor,
    regenerated_head: torch.Tensor,
    regenerated_tail: torch.Tensor,
    figsize: Tuple[int, int] = (12, 4)
) -> plt.Figure:
    """
    Specialized plot for planarian regeneration experiments.
    
    Shows original, and both regenerated fragments.
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    vis = Visualizer()
    
    axes[0].imshow(vis.to_rgb(original))
    axes[0].set_title("Original Planarian")
    axes[0].axis('off')
    
    axes[1].imshow(vis.to_rgb(regenerated_head))
    axes[1].set_title("Head Fragment → Regenerated")
    axes[1].axis('off')
    
    axes[2].imshow(vis.to_rgb(regenerated_tail))
    axes[2].set_title("Tail Fragment → Regenerated")
    axes[2].axis('off')
    
    plt.suptitle("Planarian Regeneration Experiment")
    plt.tight_layout()
    return fig


def plot_bioelectric_manipulation(
    control: torch.Tensor,
    manipulated: torch.Tensor,
    manipulation: str = "Vm depolarization",
    figsize: Tuple[int, int] = (10, 4)
) -> plt.Figure:
    """
    Plot control vs bioelectrically manipulated outcomes.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    vis = Visualizer()
    
    axes[0].imshow(vis.to_rgb(control))
    axes[0].set_title("Control")
    axes[0].axis('off')
    
    axes[1].imshow(vis.to_rgb(manipulated))
    axes[1].set_title(f"After {manipulation}")
    axes[1].axis('off')
    
    plt.tight_layout()
    return fig
