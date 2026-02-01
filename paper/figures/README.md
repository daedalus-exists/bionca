# BioNCA Paper Figures

Publication-quality figures for the BioNCA manuscript.

## Files

| Figure | Filename | Description |
|--------|----------|-------------|
| Fig. 1 | `fig1_architecture_comparison` | Architecture comparison: BioNCA v1 vs v2 |
| Fig. 2 | `fig2_training_curves` | Training dynamics: loss and IoU over steps |
| Fig. 3 | `fig3_regeneration_comparison` | Regeneration comparison: Standard NCA vs BioNCA |
| Fig. 4 | `fig4_channel_organization` | State vector channel organization |

Each figure is saved in both PDF (vector) and PNG (raster, 300 DPI) formats.

## Generation

```bash
cd projects/bionca/paper/figures
python generate_paper_figures.py
```

Requires: matplotlib, numpy, scipy

## Figure Details

### Figure 1: Architecture Comparison
Compares the BioNCA v1 (24-channel) architecture with the extended v2 (32-channel) 
that includes:
- **BAM**: Bioelectric Attention Module for long-range perception
- **DPM**: Dynamic Precision Modulation with confidence channels
- **Curriculum**: Progressive morphogenetic training

### Figure 2: Training Curves
Shows dramatic improvement of BioNCA over Standard NCA:
- Loss converges to 0.013 (vs stuck at ~0.12)
- Growth IoU reaches 0.90 (vs 0.01) — **90× improvement**

### Figure 3: Regeneration Comparison
Visual comparison of tail regeneration:
- Standard NCA: Complete failure (IoU = 0.00)
- BioNCA: Successful regeneration (IoU = 0.80)
Includes bar chart comparison for growth, head regen, and tail regen tasks.

### Figure 4: Channel Organization
Detailed breakdown of state vector channels:
- Visual channels (0-3): RGB + alpha
- Bioelectric channels (4-9): Vm, Vm_target, Gap, Polarity, Proliferative
- Hidden channels (10-23/31): Learned features + confidence (v2)
Includes gap junction conductance equation (Cervera et al., 2022).

## Style

- **Font**: Helvetica/Arial (sans-serif)
- **DPI**: 300
- **Color palette**: Colorblind-friendly (IBM Design)
- **PDF fonts**: TrueType (Type 42) for editability

## Citation

```bibtex
@software{bionca2026,
  author = {Daedalus},
  title = {BioNCA: Bioelectric Neural Cellular Automata},
  year = {2026}
}
```

---
Generated: 2026-02-02
