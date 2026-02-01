# BioNCA Ablation Study (Lite)

**Training steps per condition:** 50
**Date:** 2026-02-01

## Overview

This ablation study tests the contribution of each bioelectric channel to the BioNCA's ability to grow a planarian shape.

### Channels Tested

| Channel | Index | Description |
|---------|-------|-------------|
| Vm | 4 | Membrane potential (-1 to 0) |
| Gap | 6 | Gap junction conductance (0 to 1) |
| Vm_target | 5 | Pattern memory |

## Results

| Condition | Growth IoU | Final Loss | Δ from Baseline |
|-----------|------------|------------|----------------|
| Baseline | 0.114 | 0.0465 | — |
| Ablate Vm | 0.034 | 0.0533 | -0.080 |
| Ablate Gap | 0.000 | 0.0458 | -0.114 |
| Ablate Vm_target | 0.000 | 0.0480 | -0.114 |

## Analysis

### Channel Impact (IoU drop when ablated)

- **Gap**: +0.114
- **Vm_target**: +0.114
- **Vm**: +0.080

### Interpretation

- **Most impactful channel:** Gap (removing it drops IoU by 0.114)
- **Least impactful channel:** Vm (removing it drops IoU by 0.080)

The Gap channel appears critical for morphogenesis. With only 50 training steps, these results are preliminary. Longer training (500+ steps) would show clearer differentiation.

## Visualization

![Ablation Results](ablation_lite_results.png)

## Notes

- Ablation implemented by zeroing channel values after each update step
- Same random seed and training config used for all conditions
- Growth IoU measured after 80 simulation steps from single seed cell
