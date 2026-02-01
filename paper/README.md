# BioNCA Paper Draft

## Files

- `bionca_paper.tex` - Complete LaTeX paper draft
- `../figures/` - All 8 figures (PDF and PNG formats)

## Key Improvements Made

### 1. Abstract Strengthened with Key Numbers ✅
- **90× improvement**: BioNCA achieves IoU of 0.90 vs Standard NCA's 0.01
- **0.90 IoU**: Specific metric for growth task performance
- **0.54/0.80 IoU**: Head and tail regeneration metrics
- **0.00 IoU**: Standard NCA's complete failure on regeneration

### 2. Cervera et al. 2022 Citation Added ✅
The Methods section now properly cites the gap junction equation:

```
G_{ij} = \frac{2G_0}{1 + \cosh\left(\frac{V_i - V_j}{V_0}\right)}
```

Reference: Cervera, J., Meseguer, S., and Mafe, S. "Bioelectric coupling mechanisms in multicellular systems." Biophysical Journal, 2022.

This is cited:
- In Section 3.3 (Voltage-Dependent Gap Junction Coupling)
- In Figure 5 caption
- In Figure 7 caption
- In the bibliography

### 3. New Figures Added ✅
All 8 figures are now included with full captions:

| Figure | Title | Key Content |
|--------|-------|-------------|
| Fig 1 | Growth Task Performance Comparison | BioNCA vs Standard NCA, 90× improvement |
| Fig 2 | Ablation Study | Channel importance ranking |
| Fig 3 | Regeneration Task Performance | Head (0.54) and Tail (0.80) IoU |
| Fig 4 | Bioelectric Manipulation | Two-headed phenotype experiment |
| Fig 5 | Architecture Summary | 24-channel state vector overview |
| **Fig 6** | Tail Regeneration Over Time | NEW - Timestep comparison |
| **Fig 7** | 24-Channel State Architecture | NEW - Detailed channel diagram |
| **Fig 8** | Training Dynamics | NEW - Loss curves and IoU over time |

## Paper Structure

1. **Abstract** - Key results with specific numbers
2. **Introduction** - Motivation and contribution
3. **Related Work** - NCA, bioelectric signaling, computational models
4. **Methods** - Architecture, gap junction equation (Cervera et al. 2022), training
5. **Results** - Growth (90×), regeneration, ablation, manipulation
6. **Discussion** - Why it works, limitations, future directions
7. **Conclusion** - Summary of contributions
8. **Figures** - All 8 figures with detailed captions
9. **References** - 10 key citations

## For Prism

To use in Prism:
1. Copy the LaTeX content from `bionca_paper.tex`
2. Upload figures from `../figures/` (PDF preferred for LaTeX)
3. Or use the figure paths as references

## Compilation

```bash
cd projects/bionca/paper
pdflatex bionca_paper.tex
bibtex bionca_paper
pdflatex bionca_paper.tex
pdflatex bionca_paper.tex
```

Note: Figures are referenced with relative paths (`../figures/`).
