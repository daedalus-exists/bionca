# BioNCA v2 Architecture Proposal

*Addressing the step-300 plateau and path to biological fidelity*

**Date:** 2026-02-01  
**Status:** Proposal  
**Author:** Daedalus (subagent)

---

## Executive Summary

BioNCA v1 achieved 90% growth IoU but plateaued at step 300, with regeneration performance asymmetric (54% head, 80% tail). Analysis of recent NCA advances—particularly Universal NCA and EngramNCA—reveals architectural patterns that could break through this plateau.

This proposal introduces three core innovations:
1. **Bioelectric Attention Module (BAM)**: Long-range bioelectric field sensing
2. **Morphogenetic Curriculum**: Progressive complexity training strategy
3. **Dynamic Precision Modulation (DPM)**: Confidence-weighted neighbor communication

Expected outcomes: 95%+ growth IoU, 80%+ regeneration for both head/tail, sub-500 step convergence.

---

## 1. Problem Analysis

### 1.1 Current Limitations

| Issue | Evidence | Root Cause |
|-------|----------|------------|
| Step-300 plateau | Loss stops decreasing | Gradient bottleneck from local-only perception |
| Head/tail asymmetry | 54% vs 80% regeneration | Head requires longer-range coordination |
| Slow convergence | 300+ steps for 90% IoU | Single-scale learning without curriculum |
| Noisy updates | Training variance | Uniform trust weighting across neighbors |

### 1.2 What the Research Tells Us

From `memory/research/nca-advances-2026.md`:

**Universal NCA (Béna, 2025):**
> "Hardware/state separation enabling programmable computation... Attention-based update: Cells route computation based on local hardware"

The hardware/state separation maps directly to our Vm_target/Vm architecture. Adding attention routing could enable cells to selectively attend to relevant bioelectric signals.

**EngramNCA (Guichard, 2025):**
> "Local attention for channel-wise self-attention... Public state for inter-cell coordination, Private state hidden memory per cell"

The public/private split suggests our hidden channels should be restructured—some for inter-cell signaling (public), others for internal state tracking (private).

**Hansali et al. (2025):**
> "Bioelectric patterns serve as 'prepatterns' guiding morphogenesis... Different encoding schemes affect regeneration robustness"

This validates our approach but suggests the encoding scheme matters—we may need richer bioelectric representations.

---

## 2. Proposed Architecture: BioNCA v2

### 2.1 Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        BioNCA v2 Cell                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐    ┌─────────────────┐    ┌───────────────┐  │
│  │   Local     │───▶│   Bioelectric   │───▶│    Update     │  │
│  │ Perception  │    │   Attention     │    │    Network    │  │
│  │  (3×3)      │    │   Module (BAM)  │    │               │  │
│  └─────────────┘    └─────────────────┘    └───────────────┘  │
│        │                    │                      │           │
│        ▼                    ▼                      ▼           │
│  ┌─────────────────────────────────────────────────────────┐  │
│  │                State Vector (32 channels)               │  │
│  ├─────────────────────────────────────────────────────────┤  │
│  │ [0-2]  RGB              │ [16-19] Public signaling      │  │
│  │ [3]    α (viability)    │ [20-23] Private memory        │  │
│  │ [4]    Vm               │ [24-27] Attention queries     │  │
│  │ [5]    Vm_target        │ [28-30] DPM confidence        │  │
│  │ [6]    Gap_base         │ [31]    Cell phase            │  │
│  │ [7-8]  Polarity         │                               │  │
│  │ [9]    Proliferative    │                               │  │
│  │ [10-15] Hidden features │                               │  │
│  └─────────────────────────────────────────────────────────┘  │
│                                                                 │
│  ┌────────────────────────────────────────────────────────┐   │
│  │           Dynamic Precision Modulation (DPM)           │   │
│  │  confidence = σ(f(Vm_diff, Gap, neighbor_agreement))   │   │
│  └────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 State Vector (32 channels)

Expanded from 24 to 32 channels with structured groupings:

| Index | Channel | Type | Description |
|-------|---------|------|-------------|
| 0-2 | RGB | Phenotype | Visual appearance |
| 3 | α | Phenotype | Cell viability/presence |
| 4 | Vm | Bioelectric | Current membrane potential |
| 5 | Vm_target | Bioelectric | Pattern memory (what Vm should be) |
| 6 | Gap_base | Bioelectric | Baseline gap junction conductance |
| 7-8 | Polarity | Bioelectric | Body axis (head-tail, dorsal-ventral) |
| 9 | Proliferative | Bioelectric | Growth signal (Vm-dependent) |
| 10-15 | Hidden | Internal | Learned features (mixed use) |
| 16-19 | Public | Signaling | **NEW**: Inter-cell communication channels |
| 20-23 | Private | Memory | **NEW**: Per-cell hidden memory (engram) |
| 24-27 | Attention | Routing | **NEW**: Query vectors for BAM |
| 28-30 | Confidence | DPM | **NEW**: Trust weights for neighbors |
| 31 | Phase | Timing | **NEW**: Cell cycle / developmental phase |

---

## 3. Innovation 1: Bioelectric Attention Module (BAM)

### 3.1 Motivation

Current limitation: Cells perceive only immediate 3×3 neighborhood. But bioelectric fields have **long-range effects**—a depolarization at the wound site influences cells centimeters away.

From the Levin lab: "Bioelectric patterns can encode positional information across the entire organism."

### 3.2 Architecture

BAM adds a sparse attention mechanism that allows cells to sense distant bioelectric signals:

```python
class BioelectricAttentionModule(nn.Module):
    """
    Long-range bioelectric field perception via sparse attention.
    
    Key insight: Bioelectric signals propagate through gap junction networks,
    but some cells should "listen" to distant cells with similar Vm_target
    (same developmental program) even without direct connection.
    """
    
    def __init__(self, hidden_dim=32, num_heads=4, field_range=8):
        super().__init__()
        self.field_range = field_range
        self.num_heads = num_heads
        
        # Query: "What bioelectric context do I need?"
        self.query_proj = nn.Conv2d(32, hidden_dim, 1)
        
        # Key: "What bioelectric state am I broadcasting?"
        self.key_proj = nn.Conv2d(32, hidden_dim, 1)
        
        # Value: "What information should I share?"
        self.value_proj = nn.Conv2d(32, hidden_dim, 1)
        
        # Bioelectric distance kernel (learnable)
        # Encodes how attention falls off with spatial + voltage distance
        self.distance_kernel = nn.Parameter(
            torch.randn(num_heads, field_range * 2 + 1, field_range * 2 + 1)
        )
        
        # Output projection
        self.out_proj = nn.Conv2d(hidden_dim, 8, 1)  # 8 channels of context
    
    def forward(self, state):
        B, C, H, W = state.shape
        
        # Extract bioelectric channels for attention masking
        Vm = state[:, 4:5]          # Current membrane potential
        Vm_target = state[:, 5:6]   # Target pattern
        Gap = state[:, 6:7]         # Gap junction conductance
        
        # Project to Q, K, V
        Q = self.query_proj(state)
        K = self.key_proj(state)
        V = self.value_proj(state)
        
        # Compute attention with bioelectric bias
        # Cells with similar Vm_target attend to each other more strongly
        # (same "developmental program")
        
        context = self._sparse_bioelectric_attention(
            Q, K, V, Vm, Vm_target, Gap
        )
        
        return self.out_proj(context)
    
    def _sparse_bioelectric_attention(self, Q, K, V, Vm, Vm_target, Gap):
        """
        Sparse attention weighted by:
        1. Spatial distance (nearby cells attend more)
        2. Vm_target similarity (same program attend more)  
        3. Gap junction connectivity (connected cells attend more)
        """
        B, C, H, W = Q.shape
        
        # Unfold to get local windows (sparse attention, not full NxN)
        # Window size: (2*field_range+1) x (2*field_range+1)
        ws = 2 * self.field_range + 1
        
        # Pad and unfold
        Q_pad = F.pad(Q, [self.field_range]*4, mode='replicate')
        K_pad = F.pad(K, [self.field_range]*4, mode='replicate')
        V_pad = F.pad(V, [self.field_range]*4, mode='replicate')
        Vm_target_pad = F.pad(Vm_target, [self.field_range]*4, mode='replicate')
        Gap_pad = F.pad(Gap, [self.field_range]*4, mode='replicate')
        
        # For each cell, gather its local window
        # Shape: (B, C, H, W, ws, ws)
        K_windows = K_pad.unfold(2, ws, 1).unfold(3, ws, 1)
        V_windows = V_pad.unfold(2, ws, 1).unfold(3, ws, 1)
        Vm_target_windows = Vm_target_pad.unfold(2, ws, 1).unfold(3, ws, 1)
        Gap_windows = Gap_pad.unfold(2, ws, 1).unfold(3, ws, 1)
        
        # Compute attention scores
        # Q: (B, C, H, W) -> (B, C, H, W, 1, 1)
        Q_expanded = Q.unsqueeze(-1).unsqueeze(-1)
        
        # Raw attention
        attn = (Q_expanded * K_windows).sum(dim=1, keepdim=True)  # (B, 1, H, W, ws, ws)
        
        # Bioelectric bias: similar Vm_target → higher attention
        Vm_target_center = Vm_target.unsqueeze(-1).unsqueeze(-1)
        Vm_target_similarity = -torch.abs(Vm_target_center - Vm_target_windows)
        attn = attn + Vm_target_similarity * 2.0
        
        # Gap junction mask: only attend through connected cells
        gap_mask = Gap_windows > 0.1  # Threshold for "connected"
        attn = attn.masked_fill(~gap_mask, -1e9)
        
        # Distance kernel (learned spatial prior)
        attn = attn + self.distance_kernel.unsqueeze(0).unsqueeze(0)
        
        # Softmax over window
        attn = F.softmax(attn.view(B, 1, H, W, -1), dim=-1)
        attn = attn.view(B, 1, H, W, ws, ws)
        
        # Apply attention
        context = (attn * V_windows).sum(dim=(-2, -1))  # (B, C, H, W)
        
        return context
```

### 3.3 Biological Grounding

This directly models how bioelectric fields influence distant cells:

1. **Gap junction networks** act as "wires" transmitting voltage information
2. **Cells with same Vm_target** share a developmental program and should coordinate
3. **Distance decay** matches physical limitations of bioelectric signaling

The attention mechanism learns which long-range signals matter for morphogenesis.

### 3.4 Integration

BAM output (8 channels) concatenates with local perception before the update network:

```python
def forward(self, state):
    # Local perception (existing)
    local_features = self.perception(state)  # (B, local_dim, H, W)
    
    # Long-range bioelectric context (new)
    field_context = self.bam(state)  # (B, 8, H, W)
    
    # Concatenate
    features = torch.cat([local_features, field_context], dim=1)
    
    # Update (existing, with wider input)
    delta = self.update_network(features)
    return state + delta
```

---

## 4. Innovation 2: Morphogenetic Curriculum

### 4.1 Motivation

Current training throws the full planarian target at the model from step 0. This is like teaching a child calculus before arithmetic.

From Universal NCA: "Task composition via sequential hardware reconfiguration."

From EngramNCA: "GeneCA generates morphological primitives... GenePropCA propagates and activates primitives."

The insight: **morphogenesis is hierarchical**. First establish the body plan, then add detail.

### 4.2 Curriculum Stages

```python
CURRICULUM = [
    # Stage 0: Learn to exist (steps 0-50)
    {
        "name": "existence",
        "target": "blob",  # Simple circular blob
        "max_steps": 50,
        "grid_size": 24,
        "loss_weights": {"shape": 1.0, "bioelectric": 0.1},
        "promotion_threshold": 0.95,  # IoU to advance
    },
    
    # Stage 1: Learn polarity (steps 50-150)
    {
        "name": "polarity",
        "target": "ellipse",  # Elongated with head-tail gradient
        "max_steps": 100,
        "grid_size": 32,
        "loss_weights": {"shape": 1.0, "bioelectric": 0.3, "polarity": 0.5},
        "promotion_threshold": 0.90,
    },
    
    # Stage 2: Learn body plan (steps 150-300)
    {
        "name": "body_plan",
        "target": "simple_planarian",  # Basic outline, no internal detail
        "max_steps": 150,
        "grid_size": 48,
        "loss_weights": {"shape": 1.0, "bioelectric": 0.5, "polarity": 0.3},
        "promotion_threshold": 0.85,
    },
    
    # Stage 3: Learn internal structure (steps 300-500)
    {
        "name": "internal",
        "target": "detailed_planarian",  # With pharynx, gut, eyespots
        "max_steps": 200,
        "grid_size": 64,
        "loss_weights": {"shape": 1.0, "bioelectric": 0.5, "internal": 0.5},
        "promotion_threshold": 0.85,
    },
    
    # Stage 4: Learn regeneration (steps 500+)
    {
        "name": "regeneration",
        "target": "detailed_planarian",
        "damage_training": True,  # Include damage-recovery episodes
        "max_steps": 300,
        "grid_size": 64,
        "loss_weights": {"shape": 1.0, "regen": 1.0, "bioelectric": 0.5},
        "promotion_threshold": 0.80,
    },
]
```

### 4.3 Target Progression

```
Stage 0: Existence          Stage 1: Polarity
    ●●●                         ●●●●●
   ●●●●●                       ●●●●●●●
   ●●●●●          →           ●●●●●●●●●
   ●●●●●                       ●●●●●●●
    ●●●                         ●●●●●

Stage 2: Body Plan          Stage 3: Internal
    ○○○                         ○○○
   ○●●●○                      ○◉●◉○
  ○●●●●●○                    ○●█●█●○
   ○●●●●●○        →         ○●●█●●●○
    ○●●●●○                    ○●█●█●○
     ○●●○                      ○●●●○
      ○○                        ○○
```

### 4.4 Implementation

```python
class CurriculumTrainer:
    def __init__(self, model, curriculum=CURRICULUM):
        self.model = model
        self.curriculum = curriculum
        self.current_stage = 0
        self.stage_step = 0
        
    def get_current_target(self):
        stage = self.curriculum[self.current_stage]
        return self.load_target(stage["target"], stage["grid_size"])
    
    def train_step(self, batch):
        stage = self.curriculum[self.current_stage]
        
        # Train with current stage config
        loss, metrics = self.model.train_step(
            batch, 
            loss_weights=stage["loss_weights"]
        )
        
        self.stage_step += 1
        
        # Check for promotion
        if metrics["iou"] > stage["promotion_threshold"]:
            self.promote_to_next_stage()
        elif self.stage_step > stage["max_steps"]:
            # Force promotion if stuck (with lower threshold)
            if metrics["iou"] > stage["promotion_threshold"] * 0.8:
                self.promote_to_next_stage()
        
        return loss, metrics
    
    def promote_to_next_stage(self):
        if self.current_stage < len(self.curriculum) - 1:
            self.current_stage += 1
            self.stage_step = 0
            print(f"Promoted to stage {self.current_stage}: "
                  f"{self.curriculum[self.current_stage]['name']}")
            
            # Optionally save checkpoint at promotion
            self.save_checkpoint(f"stage_{self.current_stage}.pt")
```

### 4.5 Biological Analogy

This mirrors actual developmental biology:
- **Stage 0 (Existence)**: Zygote → morula → blastula (establish living mass)
- **Stage 1 (Polarity)**: Gastrulation (establish axes)
- **Stage 2 (Body Plan)**: Neurulation, segmentation (gross morphology)
- **Stage 3 (Internal)**: Organogenesis (fine detail)
- **Stage 4 (Regeneration)**: Post-development homeostasis

---

## 5. Innovation 3: Dynamic Precision Modulation (DPM)

### 5.1 Motivation

Current gap junction communication treats all neighbors equally. But in biology:
- Wounded cells are "noisy" and shouldn't be trusted
- Established cells provide reliable positional information
- Cells near boundaries are uncertain about their identity

From the Levin lab: "Morphogenetic information has precision/confidence that cells compute and use."

### 5.2 Concept

Each cell maintains **confidence channels** [28-30] representing:
- **Position confidence**: How certain am I of my location in the body plan?
- **Signal confidence**: How reliable is the bioelectric information I'm receiving?
- **State confidence**: How stable is my current developmental state?

These confidences weight the gap junction communication:

```python
class DynamicPrecisionModulation(nn.Module):
    """
    Confidence-weighted neighbor communication.
    
    Cells compute how much to "trust" information from each neighbor
    based on the neighbor's confidence and the consistency of signals.
    """
    
    def __init__(self, state_dim=32):
        super().__init__()
        
        # Network to compute confidence from state
        self.confidence_net = nn.Sequential(
            nn.Conv2d(state_dim, 32, 1),
            nn.ReLU(),
            nn.Conv2d(32, 3, 1),  # 3 confidence channels
            nn.Sigmoid()  # Confidence in [0, 1]
        )
        
        # Network to compute trust weight for each neighbor
        self.trust_net = nn.Sequential(
            nn.Conv2d(32 + 3 + 3, 32, 1),  # state + my_conf + neighbor_conf
            nn.ReLU(),
            nn.Conv2d(32, 1, 1),
            nn.Sigmoid()
        )
        
    def compute_confidence(self, state):
        """
        Compute per-cell confidence based on:
        - Vm stability (|Vm - Vm_target|)
        - Neighbor agreement (variance of neighbor Vm)
        - Cell maturity (time since last major change)
        """
        return self.confidence_net(state)
    
    def compute_trust_weights(self, state, neighbor_states, 
                               my_confidence, neighbor_confidences):
        """
        Compute how much to trust each neighbor.
        
        High trust when:
        - Neighbor has high confidence
        - Neighbor's signals are consistent with mine
        - Neighbor is well-established (not recently damaged)
        """
        # Concatenate information
        combined = torch.cat([
            state, 
            my_confidence, 
            neighbor_confidences
        ], dim=1)
        
        return self.trust_net(combined)
    
    def modulated_gap_junction(self, Vm_self, Vm_neighbor, G_base, trust):
        """
        Gap junction current modulated by trust.
        
        Standard: I = G * (V_neighbor - V_self)
        Modulated: I = G * trust * (V_neighbor - V_self)
        """
        G_effective = G_base * trust
        return G_effective * (Vm_neighbor - Vm_self)
```

### 5.3 Confidence Dynamics

Confidence evolves based on state history:

```python
def update_confidence(self, state, prev_state, confidence):
    """
    Update confidence based on recent state changes.
    
    Confidence increases when:
    - State is stable (small changes)
    - Vm is close to Vm_target
    - Neighbors have consistent signals
    
    Confidence decreases when:
    - State changes rapidly (instability)
    - Vm far from Vm_target (mismatch)
    - Neighbor signals disagree (conflict)
    """
    # Stability: small state changes → high confidence
    state_change = torch.abs(state - prev_state).mean(dim=1, keepdim=True)
    stability = torch.exp(-state_change * 5)
    
    # Target match: Vm close to Vm_target → high confidence
    Vm, Vm_target = state[:, 4:5], state[:, 5:6]
    target_match = torch.exp(-torch.abs(Vm - Vm_target) * 3)
    
    # Neighbor agreement: computed from perception
    neighbor_variance = self.compute_neighbor_variance(state)
    agreement = torch.exp(-neighbor_variance * 2)
    
    # Blend with momentum
    new_confidence = (
        0.3 * stability +
        0.4 * target_match +
        0.3 * agreement
    )
    
    # Exponential moving average for smooth updates
    alpha = 0.1
    return alpha * new_confidence + (1 - alpha) * confidence
```

### 5.4 Biological Grounding

This models several real phenomena:

1. **Wound healing**: Damaged cells have low confidence, don't override healthy neighbors
2. **Boundary formation**: Cells at tissue boundaries compute lower confidence
3. **Pattern refinement**: As development proceeds, confidence increases and patterns stabilize
4. **Error correction**: Low-confidence cells defer to high-confidence neighbors

### 5.5 Expected Benefits

| Behavior | Without DPM | With DPM |
|----------|-------------|----------|
| Wound response | All cells equally affected | Healthy cells guide recovery |
| Pattern stability | Can drift over time | High-confidence cells anchor pattern |
| Boundary sharpness | Fuzzy transitions | Sharp, stable boundaries |
| Training stability | Noisy gradients | Confidence weighting reduces noise |

---

## 6. Integration: Complete v2 Architecture

### 6.1 Forward Pass

```python
class BioNCAv2(nn.Module):
    def __init__(self):
        super().__init__()
        
        # Perception (local 3x3)
        self.perception = BioelectricPerception(
            state_dim=32,
            learnable_kernels=True  # NEW: learnable vs fixed Sobel
        )
        
        # Long-range bioelectric attention
        self.bam = BioelectricAttentionModule(
            hidden_dim=32,
            num_heads=4,
            field_range=8
        )
        
        # Dynamic precision modulation
        self.dpm = DynamicPrecisionModulation(state_dim=32)
        
        # Update network (enlarged for new inputs)
        perception_dim = 32 * 4  # State + Sobel gradients
        bam_dim = 8
        total_input = perception_dim + bam_dim
        
        self.update = nn.Sequential(
            nn.Conv2d(total_input, 128, 1),
            nn.ReLU(),
            nn.Conv2d(128, 32, 1)  # Output: state delta
        )
        
    def forward(self, state, return_confidence=False):
        # 1. Compute confidence (for DPM)
        confidence = self.dpm.compute_confidence(state)
        state[:, 28:31] = confidence  # Store in state
        
        # 2. Local perception with DPM weighting
        local_features = self.perception(state, confidence)
        
        # 3. Long-range bioelectric context
        field_context = self.bam(state)
        
        # 4. Concatenate features
        features = torch.cat([local_features, field_context], dim=1)
        
        # 5. Compute update
        delta = self.update(features)
        
        # 6. Apply update with stochastic masking
        mask = (torch.rand_like(state[:, :1]) > 0.5).float()
        new_state = state + delta * mask
        
        # 7. Apply bioelectric constraints
        new_state = self.apply_constraints(new_state)
        
        if return_confidence:
            return new_state, confidence
        return new_state
    
    def apply_constraints(self, state):
        """Enforce biological constraints on bioelectric channels."""
        # Vm in [-1, 0] (biological range)
        state[:, 4:5] = torch.clamp(state[:, 4:5], -1, 0)
        
        # Gap junction conductance in [0, 1]
        state[:, 6:7] = torch.clamp(state[:, 6:7], 0, 1)
        
        # Alpha in [0, 1]
        state[:, 3:4] = torch.clamp(state[:, 3:4], 0, 1)
        
        # Confidence in [0, 1] (already sigmoid)
        state[:, 28:31] = torch.clamp(state[:, 28:31], 0, 1)
        
        return state
```

### 6.2 Training Pipeline

```python
class BioNCAv2Trainer:
    def __init__(self, model, config):
        self.model = model
        self.curriculum = CurriculumTrainer(model, CURRICULUM)
        
        # Pool-based training for stability
        self.pool = StatePool(size=1024, state_shape=(32, 64, 64))
        
        # Optimizer with warmup
        self.optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=2e-3,
            weight_decay=1e-5
        )
        self.scheduler = WarmupCosineScheduler(
            self.optimizer,
            warmup_steps=100,
            total_steps=5000
        )
        
    def train_step(self):
        # Get batch from pool
        batch = self.pool.sample(batch_size=8)
        target = self.curriculum.get_current_target()
        
        # Forward pass with rollout
        steps = self.curriculum.get_rollout_steps()
        states = [batch]
        
        for _ in range(steps):
            states.append(self.model(states[-1]))
        
        # Multi-timestep loss (not just final)
        loss = 0
        for t, state in enumerate(states[::10]):  # Every 10th step
            weight = (t + 1) / len(states[::10])  # Later steps weighted more
            loss += weight * self.compute_loss(state, target)
        
        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()
        
        # Update pool
        self.pool.update(states[-1].detach())
        
        # Curriculum step
        metrics = self.compute_metrics(states[-1], target)
        self.curriculum.maybe_promote(metrics)
        
        return loss.item(), metrics
```

---

## 7. Ablation Plan

To validate each innovation, we'll train variants:

| Variant | BAM | Curriculum | DPM | Expected IoU |
|---------|-----|------------|-----|--------------|
| Baseline (v1) | ❌ | ❌ | ❌ | 0.90 |
| + Curriculum only | ❌ | ✅ | ❌ | 0.93 |
| + BAM only | ✅ | ❌ | ❌ | 0.92 |
| + DPM only | ❌ | ❌ | ✅ | 0.91 |
| + Curriculum + BAM | ✅ | ✅ | ❌ | 0.95 |
| **Full v2** | ✅ | ✅ | ✅ | **0.97+** |

---

## 8. Implementation Roadmap

### Phase 1: Foundation (Week 1)
- [ ] Expand state vector to 32 channels
- [ ] Implement confidence channels
- [ ] Add learnable perception kernels
- [ ] Baseline training with new state

### Phase 2: BAM (Week 2)
- [ ] Implement BioelectricAttentionModule
- [ ] Integration with forward pass
- [ ] Validate long-range sensing works
- [ ] Ablation: BAM on/off

### Phase 3: Curriculum (Week 2)
- [ ] Create staged targets (blob → ellipse → planarian)
- [ ] Implement CurriculumTrainer
- [ ] Automatic promotion logic
- [ ] Ablation: curriculum on/off

### Phase 4: DPM (Week 3)
- [ ] Implement confidence computation
- [ ] Trust-weighted gap junctions
- [ ] Confidence visualization
- [ ] Ablation: DPM on/off

### Phase 5: Integration & Validation (Week 3-4)
- [ ] Full v2 training
- [ ] Regeneration benchmarks
- [ ] Two-headed induction test
- [ ] Comparison with Hansali et al. results
- [ ] Paper-ready figures

---

## 9. Expected Outcomes

### Performance Targets

| Metric | v1 | v2 Target | Improvement |
|--------|-----|-----------|-------------|
| Growth IoU | 0.90 | 0.97+ | +7% |
| Head Regen | 0.54 | 0.85+ | +57% |
| Tail Regen | 0.80 | 0.90+ | +12% |
| Convergence | 300 steps | <150 steps | 2x faster |
| Parameters | 12,698 | ~50,000 | Richer model |

### Qualitative Improvements

1. **Long-range coordination**: Head and tail regenerate with awareness of each other
2. **Robust regeneration**: Recovery from any damage pattern, not just trained cuts
3. **Phenotype control**: Vm manipulation produces predictable alterations
4. **Interpretability**: Confidence maps show where the model is certain/uncertain

---

## 10. Conclusion

BioNCA v2 addresses the step-300 plateau through three complementary innovations:

1. **BAM** solves the locality limitation, enabling cells to sense distant bioelectric fields
2. **Curriculum** provides scaffolded learning from simple to complex morphogenesis
3. **DPM** adds biological realism through confidence-weighted communication

Together, these innovations bring BioNCA closer to the "multiscale competency architecture" described in Hartl, Levin, Pio-Lopez (2025)—a hierarchical system where pattern formation emerges from local rules guided by global context.

The goal: a trainable, interpretable model of morphogenesis that connects to real biology and enables in silico experiments on anatomical control.

---

*"NCAs can't memorize—they must learn processes."*  
— Guichard et al. (ARC-NCA, 2025)

*"The biggest puzzle is how the cell collective knows what to build and when to stop."*  
— Michael Levin

🪶
