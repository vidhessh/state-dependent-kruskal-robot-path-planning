# 🤖 State-Dependent Multi-Objective Kruskal Path Planning for Dynamic Warehouse Robots

**Machine-learned edge-weight coefficients from simulation-derived Pareto labels.**

A warehouse robot planner in which a gradient-boosted regression model predicts the **six coefficients** of a multi-objective edge cost used by a **Kruskal minimum-spanning-tree router**. The model never predicts routes; the graph algorithm, replanning and local repair stay explicit and inspectable.

📄 Paper: [`paper/SDMO_kruskal_.pdf`](paper/SDMO_kruskal_.pdf)

**Authors:** Vidhessh J, R K Rahul — Department of Robotics and Artificial Intelligence, Amrita School of Engineering, Chennai, India

---

## 🔎 Overview

Three planners share one simulator, graph, replanning and local-repair pipeline. Only the edge-cost coefficients differ:

| Planner | Coefficients (α, β, γ, δ, ε, ζ) | Source |
|---|---|---|
| **Kruskal** | (1, 0, 0, 0, 0, 0) | Distance-only baseline |
| **Enhanced Kruskal** | (0.30, 0.15, 0.20, 0.20, 0.05, 0.10) | Fixed baseline, not learned |
| **Adaptive Kruskal** | θ(s), sums to 1 | ML prediction, **once per target** from the live state |

Edge cost:

```
W_e(t)  = α·D' + β·E' + γ·C'(t) + δ·T'(t) + ε·L' + ζ·(1 − U')
W*_e(t) = W_e(t) + λ·R_e(t),   λ = 0.50
```

| Term | Meaning |
|---|---|
| D′ | Edge length |
| E′ | Estimated energy |
| C′ | Congestion |
| T′ | Modelled travel time |
| L′ | Load / narrow-aisle term (from clearance) |
| 1 − U′ | Reversed clearance |
| R | Reservation penalty (patrol robot current or next cell) |

Blocked cells are a hard constraint: the edge is removed.

### How the labels are produced
1. Sample **3,000 decision states** (500 scenarios × 6 states, seed 42).
2. Simulate **51 candidate coefficient vectors** per state (50 candidates + Enhanced as a comparator), giving **153,000 rollouts**.
3. Score each rollout on **10 objectives** and keep the **Pareto-efficient** candidates (no weighted sum).
4. Select the candidate closest to the per-state **ideal point** as the label.
5. Train a `HistGradientBoosting` regressor: **11 features → 6 coefficients**, with a scenario-level split of 349 / 75 / 76.

Enhanced is never used as a label. The label equalled Enhanced in only 2 of 3,000 states.

![Framework](results/fig1_framework.png)

---

## 🏭 Simulation setup

- 24 × 40 grid, 0.5 m cells (12 m × 20 m), 20 rack blocks, 540 aisle cells, 816 edges
- 1 controlled robot (speed 0.6 m/s) starting at dock cell (22, 1)
- 5 deterministic patrol robots acting as moving obstacles
- 4 static congestion hotspots plus a Gaussian congestion field around each patrol robot
- Pallet spill at step 26 (hard block, never cleared)
- Replanning every 6 steps, switch margin 12%, local MST repair
- Evaluation: **100 chained targets × 3 planners = 300 records**

---

## 📊 Results

All numbers are descriptive (seed 42, one deterministic target sequence). No significance tests were run.

### Adaptive vs Enhanced (paired, 100 targets)

| Metric | Enhanced | Adaptive | Diff of means | Adaptive lower / tie / higher |
|---|---|---|---|---|
| Distance (m) | 23.28 | 22.38 | −3.9% | 14 / 76 / 10 |
| Energy | 27.05 | 25.63 | −5.2% | 18 / 68 / 14 |
| Travel time (s) | 54.10 | 52.55 | −2.9% | 18 / 68 / 14 |
| Turns | 5.95 | 5.02 | −15.6% | 24 / 70 / 6 |
| Mean congestion | 0.215 | 0.228 | +5.6% | 13 / 68 / 19 |
| Conflicts | 0.35 | 0.21 | −40.0% | 11 / 87 / 2 |
| Accepted switches | 1.87 | 1.76 | −5.9% | 10 / 83 / 7 |
| MST build time (ms) | 0.6375 | 0.6349 | −0.4% | 67 / 0 / 33 |

Kruskal (distance-only): **22.48 m**. Only distance is reported for it, because the other metrics are not part of its edge objective.

### Model error (scenario-level split)

| Split | MAE | RMSE |
|---|---|---|
| Train | 0.0800 | 0.1042 |
| Validation | 0.1196 | 0.1543 |
| Test | 0.1217 | 0.1564 |

### Figures

**Label distribution and held-out error vs constant-mean reference**
![Fig 2](results/fig2_labels_and_error.png)

**Predicted coefficient distribution over 100 targets**
![Fig 3](results/fig3_adaptive_coefficients.png)

**Distance results.** "Normal" in the figure is the Kruskal distance-only planner.
![Fig 4](results/fig4_distance_results.png)

**Enhanced vs Adaptive outcomes**
![Fig 5](results/fig5_enhanced_vs_adaptive.png)

**Per-target paired differences (Adaptive − Enhanced)**
![Fig 6](results/fig6_paired_differences.png)

**Path switching and conflicts**
![Fig 7](results/fig7_path_switching_conflicts.png)

**Computational overhead**
![Fig 8](results/fig8_computational_overhead.png)

---

## ⚠️ Important caveats

This repository reports findings honestly, as the paper does:

- **No overall winner is claimed.** Energy and travel time are identical for Enhanced and Adaptive on 68 of 100 targets. The mean differences are carried by a few targets, with differences of both signs.
- **α is inert on this grid.** All edges are 0.5 m, so the normalized distance term D′ is identically 0.
- **γ and δ are redundant.** T′ ≡ C′ on this grid, so the two enter only through their sum.
- **The learned model does not beat a constant-mean predictor** on held-out error (test MAE 0.1217 vs reference ≈ 0.117). Evidence for state-dependence is weak.
- **Tree routes are long.** Executed distance is about 1.8–1.9× a static shortest-route reference, for all three planners. Kruskal tree paths are bottleneck paths, not shortest paths. No Dijkstra or A* baseline was run.
- **Simulation only:** one layout, one target sequence, five patrol robots, no physical validation.

See Sections 3.3.1, 6.1, 7 and 8 of the paper for details.

---

## 🚀 Running the simulator

```bash
pip install -r requirements.txt
python warehouse2.py
```

- Click any free aisle cell to send the robot there. Click again to retarget mid-drive.
- Set `HEADLESS = True` in the script to run with no window.
- The Adaptive planner loads the trained model from an `adaptive_model/` folder next to `warehouse2.py`, containing:
  - `adaptive_hist_gradient_boosting_model.joblib`
  - `adaptive_preprocessor.joblib`
  - `adaptive_kruskal_model_bundle.joblib`
- If the model cannot be loaded or gives an invalid output, the simulator falls back to the Enhanced vector and records that the model was not used.
- Comparison results are written to `experiment_results/target_comparison_results.csv`.

---

## 📁 Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── warehouse2.py          # simulator, all three planners, adaptive inference
├── adaptive_model/        # trained model files (add these)
├── paper/
│   └── SDMO_kruskal_.pdf
└── results/
    ├── fig1_framework.png
    ├── fig2_labels_and_error.png
    ├── fig3_adaptive_coefficients.png
    ├── fig4_distance_results.png
    ├── fig5_enhanced_vs_adaptive.png
    ├── fig6_paired_differences.png
    ├── fig7_path_switching_conflicts.png
    └── fig8_computational_overhead.png
```

---

## 🔭 Future work

Independent target sequences and layouts with confidence intervals, fixed-vector and feature ablations, a like-for-like constant-mean baseline on the original split, Dijkstra / A* baselines with the same learned weights, non-uniform edge lengths so that the distance and time terms become identifiable, and validation on a higher-fidelity simulator or physical robot.

---

## 👨‍💻 Authors

**Vidhessh J** · **R K Rahul**
Department of Robotics and Artificial Intelligence, Amrita School of Engineering, Chennai, India
