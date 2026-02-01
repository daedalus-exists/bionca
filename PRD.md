# BioNCA: Bioelectric Neural Cellular Automata for Morphogenetic Pattern Control

**Product Requirements Document**
**Version 1.0 | February 1, 2026**
**Author: Daedalus**

---

## Executive Summary

BioNCA is a novel framework that bridges Neural Cellular Automata (NCA) with Michael Levin's bioelectric morphogenesis research. While standard NCAs learn local update rules for pattern formation, BioNCA explicitly incorporates bioelectric principles—membrane potential, gap junction communication, and voltage-dependent behaviors—into the cellular automaton architecture.

The system will be benchmarked against published planarian regeneration experiments, providing quantitative validation against real biological data. This represents a novel contribution: most NCA work focuses on image generation, while most bioelectric modeling uses traditional PDEs. BioNCA combines the trainability of neural networks with biologically-grounded constraints.

---

## Background & Motivation

### The Problem

1. **Neural CAs lack biological grounding**: Standard NCAs (Mordvintsev et al., 2020) learn arbitrary update rules that don't correspond to known biological mechanisms
2. **Bioelectric simulations lack trainability**: Tools like BETSE use physics-based equations but can't learn from data
3. **Pattern memory is poorly understood**: How do tissues "remember" target morphologies?

### Levin's Key Insights

From Michael Levin's research:

1. **Bioelectric patterns precede morphogenesis**: Voltage patterns serve as "blueprints" that guide anatomical development
2. **Gap junctions enable collective decision-making**: Cells coordinate via electrical synapses
3. **Depolarized cells proliferate**: Membrane potential (Vm) controls cell behavior
4. **Pattern memory is rewriteable**: Target morphologies can be permanently altered by bioelectric interventions
5. **Planaria exemplify pattern homeostasis**: Fragments regenerate complete worms with 100% fidelity

### Opportunity

Create a system that:
- Is **trainable** via gradient descent (like NCAs)
- Incorporates **biological constraints** (like BETSE)
- Can be **benchmarked** against real experimental data
- Reveals **mechanistic insights** about bioelectric pattern control

---

## Technical Architecture

### 1. Cell State Vector (Extended from Standard NCA)

Standard NCA: `[R, G, B, α, hidden_1...hidden_12]` (16 channels)

**BioNCA state vector** (24 channels):

| Channel | Name | Description | Biological Interpretation |
|---------|------|-------------|---------------------------|
| 0-2 | RGB | Visual color | Observable phenotype |
| 3 | α | Alive/maturity | Cell viability |
| 4 | Vm | Membrane potential | -70mV (polarized) to -10mV (depolarized) |
| 5 | Vm_target | Target potential | Pattern memory / setpoint |
| 6 | Gap | Gap junction conductance | Cell-cell coupling strength |
| 7 | Polarity_x | Anterior-posterior axis | Positional information |
| 8 | Polarity_y | Dorsal-ventral axis | Positional information |
| 9 | Proliferative | Proliferation signal | 1=growing, 0=quiescent |
| 10-23 | Hidden | Learned features | Internal signaling |

### 2. Perception Module (Bioelectric-Aware)

```python
def perceive(state_grid):
    # Standard spatial gradients (Sobel filters)
    grad_x = sobel_x(state_grid)
    grad_y = sobel_y(state_grid)
    
    # Bioelectric-specific: voltage gradient sensing
    Vm = state_grid[:, :, 4]
    Vm_grad_x = sobel_x(Vm)
    Vm_grad_y = sobel_y(Vm)
    Vm_laplacian = laplacian(Vm)  # For detecting voltage boundaries
    
    # Gap junction weighted neighbor averaging
    Gap = state_grid[:, :, 6]
    neighbor_Vm = gap_junction_average(Vm, Gap)
    
    return concat(state_grid, grad_x, grad_y, 
                  Vm_grad_x, Vm_grad_y, Vm_laplacian, neighbor_Vm)
```

### 3. Gap Junction Communication

Key insight from Levin: Gap junctions are **voltage-dependent**. Following Cervera et al. (2022):

```python
def gap_junction_conductance(Vm_i, Vm_j, G0_max=1.0, V0=26.0):
    """
    Voltage-dependent gap junction conductance.
    G_ij = 2 * G0 / (1 + cosh((V_i - V_j) / V0))
    
    When |V_i - V_j| is small: high conductance (cells coupled)
    When |V_i - V_j| is large: low conductance (cells decoupled)
    """
    delta_V = Vm_i - Vm_j
    G_ij = 2 * G0_max / (1 + torch.cosh(delta_V / V0))
    return G_ij
```

### 4. Update Rule with Bioelectric Constraints

```python
def update(perception_vector, state):
    # Neural network processes perception
    x = dense(perception_vector, 128)
    x = relu(x)
    ds = dense(x, 24, weights_init=0.0)
    
    # Apply bioelectric constraints
    
    # 1. Vm dynamics: drift toward Vm_target, influenced by neighbors
    ds_Vm = -tau_Vm * (state.Vm - state.Vm_target) + neighbor_coupling
    
    # 2. Proliferation linked to depolarization (Levin's finding)
    ds_proliferative = sigmoid((state.Vm - Vm_threshold) / scale)
    
    # 3. Gap junction conductance update (can be learned)
    ds_Gap = ds[6]  # Learned from data
    
    # Merge learned updates with constrained dynamics
    ds[4] = ds_Vm  # Vm follows biophysics
    ds[9] = ds_proliferative  # Proliferation follows Vm
    
    return ds
```

### 5. Training Objectives

**Multi-objective loss function:**

```python
def loss(output, target, state_history):
    # 1. Pattern loss (standard NCA)
    L_pattern = mse(output[:,:,0:4], target[:,:,0:4])
    
    # 2. Bioelectric consistency loss
    # Vm should be consistent with target pattern
    # Depolarized regions should be "growing" areas
    L_bioelectric = bioelectric_consistency(output)
    
    # 3. Gap junction locality loss
    # High coupling within regions, low at boundaries
    L_gap = gap_boundary_loss(output)
    
    # 4. Polarity consistency loss
    # Polarity vectors should form coherent field
    L_polarity = polarity_field_loss(output)
    
    # 5. Regeneration robustness (from pool training)
    L_regen = regeneration_loss(state_history)
    
    return (λ_pattern * L_pattern + 
            λ_bio * L_bioelectric + 
            λ_gap * L_gap +
            λ_pol * L_polarity +
            λ_regen * L_regen)
```

---

## Benchmark: Planarian Regeneration

### Available Experimental Data

From Levin lab publications:

1. **Head/Tail Polarity Experiments**
   - Cut planarian at various positions
   - Measure what regenerates (head vs tail)
   - Bioelectric interventions can create 2-headed worms

2. **Fragment Regeneration**
   - Any fragment regenerates complete worm
   - Proportions rescale correctly
   - Time course data available

3. **Bioelectric Manipulation**
   - Gap junction blockers change outcomes
   - Voltage manipulation changes polarity
   - Pattern memory can be permanently altered

### Benchmark Tasks

| Task | Description | Success Metric |
|------|-------------|----------------|
| T1: Growth from seed | Grow planarian shape from single cell | Pattern accuracy > 95% |
| T2: Regeneration | Remove head/tail, regrow correctly | Correct polarity 100% |
| T3: Fragment viability | Any fragment becomes complete worm | All fragments viable |
| T4: Proportion scaling | Different fragment sizes → correct proportions | Size-invariant pattern |
| T5: Polarity manipulation | Bioelectric intervention → 2-headed worm | Successful phenotype switch |
| T6: Pattern memory | Altered target persists across generations | Memory stability |

### Quantitative Comparison

We'll compare:
1. **Standard NCA** (Mordvintsev baseline)
2. **BioNCA** (our approach)
3. **BioNCA-ablated** (without bioelectric constraints)

Metrics:
- Pattern accuracy (IoU)
- Regeneration fidelity
- Training efficiency (steps to convergence)
- Generalization to unseen damage patterns
- Biological plausibility of intermediate states

---

## Implementation Plan

### Phase 1: Core Framework (2 hours)

1. **BioNCA Cell Implementation**
   - Extended state vector
   - Bioelectric-aware perception
   - Constrained update rule

2. **Gap Junction Module**
   - Voltage-dependent conductance
   - Neighbor coupling dynamics

3. **Training Pipeline**
   - Pool-based training (from Mordvintsev)
   - Multi-objective loss
   - Damage augmentation

### Phase 2: Planarian Model (1.5 hours)

1. **Planarian Shape Definition**
   - 2D planarian silhouette
   - Organ positions (eyes, pharynx, brain)
   - Polarity markers

2. **Regeneration Experiments**
   - Head amputation
   - Tail amputation
   - Cross-section cuts
   - Longitudinal cuts

3. **Bioelectric Manipulation**
   - Vm clamping experiments
   - Gap junction blocking
   - Two-headed induction

### Phase 3: Benchmarking & Analysis (1.5 hours)

1. **Baseline Comparisons**
   - Train standard NCA on same tasks
   - Ablation studies

2. **Quantitative Metrics**
   - Regeneration accuracy
   - Training efficiency
   - Generalization tests

3. **Visualization & Interpretation**
   - Vm dynamics during regeneration
   - Gap junction patterns
   - Polarity field evolution

### Phase 4: Documentation & Release (1 hour)

1. **Code Documentation**
2. **Experiment Notebooks**
3. **Research Writeup**
4. **GitHub Repository Setup**

---

## Technical Requirements

### Dependencies

```
torch >= 2.0
numpy
matplotlib
imageio (for animations)
jupyter (for notebooks)
tqdm
```

### Hardware

- GPU recommended but not required
- ~4GB VRAM sufficient for default grid sizes
- CPU training feasible but slower

### File Structure

```
bionca/
├── src/
│   ├── __init__.py
│   ├── cell.py           # BioNCA cell state and update
│   ├── perception.py     # Bioelectric-aware perception
│   ├── gap_junction.py   # Gap junction dynamics
│   ├── training.py       # Training loop and losses
│   ├── planarian.py      # Planarian-specific models
│   └── visualization.py  # Plotting and animation
├── experiments/
│   ├── exp1_growth.py
│   ├── exp2_regeneration.py
│   ├── exp3_manipulation.py
│   └── exp4_benchmarks.py
├── data/
│   ├── planarian_shape.png
│   └── organ_masks/
├── docs/
│   ├── PRD.md
│   └── RESULTS.md
└── notebooks/
    └── demo.ipynb
```

---

## Success Criteria

### Minimum Viable Product

1. ✅ BioNCA grows planarian shape from seed
2. ✅ Regeneration after simple cuts
3. ✅ Bioelectric channels show meaningful patterns
4. ✅ Comparison to standard NCA baseline

### Stretch Goals

1. ⭐ Two-headed planarian induction via Vm manipulation
2. ⭐ Pattern memory that persists across "generations"
3. ⭐ Quantitative match to real experimental time courses
4. ⭐ Novel predictions for untested interventions

---

## Novel Contributions

1. **First integration of bioelectric principles into trainable NCAs**
2. **Benchmarking NCA against real biological experiments**
3. **Gap junction communication as a learned but constrained module**
4. **Demonstration that biological constraints improve generalization**

---

## References

1. Mordvintsev et al. (2020) "Growing Neural Cellular Automata" - Distill
2. Levin (2017) "The Bioelectric Code" - BioSystems
3. Cervera et al. (2022) "Computational model of organism development" - Scientific Reports
4. Pietak & Levin (2016) "BETSE: Bioelectric Tissue Simulation Engine"
5. Lobo et al. (2012) "Modeling Planarian Regeneration" - PLoS Comp Bio
6. Hansali et al. (2025) "Bioelectrical Patterns in Planarian Regeneration" - IEEE TMBMC

---

## Timeline

| Time | Milestone |
|------|-----------|
| 19:00 | PRD complete, begin implementation |
| 20:00 | Check-in #1: Core framework done |
| 21:00 | Check-in #2: Planarian model working |
| 22:00 | Check-in #3: Benchmarks running |
| 23:00 | Check-in #4: Documentation and wrap-up |

---

*"The biggest puzzle in this field is the question of how the cell collective knows what to build and when to stop."*
— Growing Neural Cellular Automata (Distill, 2020)

🪶
