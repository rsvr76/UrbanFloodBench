# UrbanFloodBench — Hybrid LightGBM + ARX Flood Prediction

Hybrid machine learning framework for autoregressive water-level prediction across coupled 1D drainage and 2D surface networks.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-2A75D3?style=for-the-badge&logo=lightgbm&logoColor=white)](https://lightgbm.readthedocs.io/)
[![Kaggle](https://img.shields.io/badge/Kaggle-UrbanFloodBench-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/urban-flood-modelling)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

---

## Competition Result

**Private Leaderboard Rank: 72**

![Private Leaderboard Rank 72](results/leaderboard.png)

---

## Overview

**UrbanFloodBench** is a Kaggle competition that challenges participants to emulate high-fidelity urban hydraulic flood simulations using machine learning. Given dynamic rainfall time-series and static physical topology, the model must predict water levels (in feet) at every network node across consecutive timesteps following a 10-timestep warmup window.

### Prediction Challenge & Complexity
- **Sequential Autoregressive Forecasting:** Predictions are generated recursively across hundreds of timesteps, making models vulnerable to compounding errors.
- **Heterogeneous Physical Networks:** Models must handle two coupled, physically distinct node types simultaneously:
  - **1D Drainage Nodes:** Underground pipes, manholes, and culverts operating under pressure-driven gravity flow. Water levels can legitimately fall below the invert elevation during partial-pipe flow.
  - **2D Surface Mesh Nodes:** Overland surface cells where water pools and flows. Water levels cannot physically fall below terrain surface elevation.
- **Multi-Model Network Generalization:** Predictions span two independent urban hydraulic catchment models (**Model 1** and **Model 2**), each with distinct topological geometries, spatial densities, and node counts.

---

## Approach

The pipeline combines gradient-boosted decision trees (**LightGBM**) with linear autoregressive modeling (**ARX Ridge**) into a stabilized 90/10 hybrid ensemble.

![UrbanFloodBench Pipeline Architecture](docs/pipeline.png)

```
UrbanFloodBench Dataset (Rainfall + Static Topology)
         │
         ▼
    Data Loading & Preprocessing
         │
         ├─── Event-Level Holdout Construction (13 events/model, difficulty-stratified)
         │
         ├─── Feature Engineering
         │         ├── Graph Features (degree, elevation, pipe capacity, 1D↔2D links)
         │         ├── Temporal Features (absolute/delta lags, warmup stats, sin/cos time)
         │         ├── Rainfall Features (cumulative, peak, multi-window accumulation)
         │         └── Physics-Derived Features (fill ratio, neighbor deviation, mass balance hint)
         │
         ├─── Model Training
         │         ├── LightGBM Models (4 sub-models: Model1×1D, Model1×2D, Model2×1D, Model2×2D)
         │         └── ARX Ridge Models (per-node linear models, tiered regularization)
         │
         └─── Autoregressive Rollout (Test Inference)
                   ├── Hybrid Ensemble (90% LightGBM + 10% ARX Ridge)
                   ├── Stability & Physical Safeguards (adaptive σ-clip, warmup anchor, 2D floor, 15ft ceiling)
                   │
                   ▼
            Final Predictions (submission.csv)
```

---

## Feature Engineering

Features are computed per node and per timestep to capture spatial topology, temporal hydrographs, and domain dynamics.

### Graph Features
Derived from static network connectivity (`1d_edge_index.csv`, `2d_edge_index.csv`, and `1d2d_connections.csv`):
- **2D Surface Nodes:** Node degree, mean/min/max neighbor elevation (`ne_mean`, `ne_min`, `ne_max`), neighbor roughness (`nr_mean`), elevation difference (`elev_diff`), 1D coupling indicators (`has_1d`), and connected 1D pipe attributes (`c1d_depth`, `c1d_invert`, `c1d_surface`).
- **1D Drainage Nodes:** Node degree, pipe capacity proxy (`pipe_cap = depth × base_area`), available head range (`elev_range = surface_elevation − invert_elevation`), 2D coupling indicators (`has_2d`), and connected 2D cell attributes (`c2d_elev`, `c2d_area`, `c2d_rough`, `c2d_fa`).

### Temporal Features
Built dynamically during rolling inference:
- **Water-Level History:** 3 absolute water-level lags (`wl_lag_1` to `wl_lag_3`), 5 delta lags (`dwl_lag_1` to `dwl_lag_5`), and delta from warmup end (`delta_wu`).
- **Warmup Window Statistics:** Summary metrics across the initial 10 warmup timesteps (`wu_first`, `wu_last`, `wu_mean`, `wu_max`, `wu_min`, `wu_std`, `wu_d`, `wu_rng`, `wu_if_mean`, `wu_if_max`).
- **Temporal Encodings:** Absolute timestep, normalized event fraction (`ts_frac`), event duration `T`, and cyclical encodings (`sin_t`, `cos_t`).
- **Neighbor State:** Mean (`neigh_mean`) and maximum (`neigh_max`) water level of adjacent topological neighbors.

### Rainfall Features
Computed from spatial-temporal rainfall dynamics:
- Current intensity (`rc`), cumulative rainfall (`rcum`), peak rainfall (`rpeak`), total event rainfall (`rtot`), rainfall rate of change (`rd`), and timesteps since peak intensity (`rtsp`).
- Rolling accumulation sums across multiple temporal windows: 1, 3, 6, 12, 24, and 48 timesteps (`r1` to `r48`).

### Physics-Derived Features
Domain-informed features designed to provide soft physical priors without running a full hydraulic solver:
- **Fill Ratio (`fill_r`):** $(WL - \text{invert\_elevation}) / \text{depth}$ for 1D pipe nodes, representing relative pipe capacity utilization.
- **Near-Surcharge Indicator (`near_surch`):** Binary indicator triggered when fill ratio exceeds 0.85, signaling imminent pressure flow transition.
- **Neighbor WL Deviation (`wl_dev`, `wl_dev_abs`):** Signed and absolute deviation of a node's water level relative to surrounding neighbors.
- **Physics-Expected Delta (`exp_delta`):** Simplified rainfall-drainage volume balance hint ($\text{rainfall}_{\text{ft}} - 0.01 \times \text{depth}$).
- **Initial Depth & Freeboard (`init_d`, `fboard`):** Depth above floor at warmup end and remaining freeboard to terrain surface.

---

## Hybrid Model

The modeling engine predicts **water-level increments** ($\Delta WL[t] = WL[t] - WL[t-1]$) rather than absolute levels to reduce non-stationarity and mitigate cumulative drift.

### 1. LightGBM Models
LightGBM handles non-linear spatial interactions, rainfall responses, and topological feature relationships. Four dedicated LightGBM sub-models are trained:

| Model ID | Node Type | Physical Domain | Node Count | Training Loss |
|:---:|:---:|:---:|:---:|:---:|
| **Model 1** | 1D | Underground Pipes | 17 | Weighted L2 (RMSE) |
| **Model 1** | 2D | Overland Surface Mesh | 3,716 | Weighted L2 (RMSE) |
| **Model 2** | 1D | Underground Pipes | 198 | Weighted L2 (RMSE) |
| **Model 2** | 2D | Overland Surface Mesh | 4,299 | Weighted L2 (RMSE) |

- **Sample Weighting:** Inversely proportional to per-node delta standard deviation (floored at the 5th percentile and normalized to mean=1.0) to prevent static nodes from dominating loss gradients.
- **Noise Injection:** Gaussian noise ($\sigma = 0.05 \times \text{std}(y)$) injected into 50% of training samples (`NOISE_FRAC = 0.50`) to improve autoregressive stability.

### 2. ARX Ridge Models
A classical linear **AutoRegressive with eXogenous inputs (ARX)** model is fit independently for every node:
$$\Delta WL[t, n] = \sum_{k=1}^{P} \alpha_k \Delta WL[t-k, n] + \sum_{m=0}^{Q-1} \beta_m R[t-m, n] + c$$
- **AR Order ($P$):** 5 water-level delta lags.
- **Exogenous Order ($Q$):** 12 rainfall lags.
- **Tiered Regularization:** Ridge penalty ($\alpha$) scales inversely with node sample count ($\alpha = 1.0$ for $N \ge 2000$, $\alpha = 10.0$ for $N \ge 500$, $\alpha = 50.0$ for $N < 500$).

### 3. Hybrid Blending Formulation
At each step of autoregressive inference, predictions are blended using a fixed **90% LightGBM + 10% ARX** ensemble:

$$\Delta WL_{\text{final}} = 0.90 \times \Delta WL_{\text{LightGBM}} + 0.10 \times \Delta WL_{\text{ARX}}$$

The linear ARX component acts as an anchor, preventing non-linear tree predictions from diverging over long temporal horizons.

---

## Validation Strategy

- **Event-Level Out-of-Fold Splits:** Validation is performed strictly by entire storm events (GroupKFold with $K=10$), ensuring zero temporal leakage between training and validation folds.
- **Multi-Axis Difficulty Index:** Events are ranked by a multi-variate score:
  $$\text{Difficulty} = 0.5 \times \text{rank}(R_{\text{peak}}) + 0.3 \times \text{rank}(\text{Duration}) + 0.2 \times \text{rank}(\text{Spatial Var})$$
- **Holdout Pool Stratification:** 13 holdout events per model are sampled via quantile binning across difficulty ranks and allocated into three dedicated pools:
  - **Ensemble Pool (5 events):** Weight blending evaluation.
  - **Promotion Pool (4 events):** Model promotion checks.
  - **Calibration Pool (4 events):** Post-processing validation.
  All 13 holdout events remain strictly excluded from model training.

---

## Autoregressive Forecasting

Inference progresses sequentially through an 8-stage recursive loop:

1. **Warmup Initialization:** Ground-truth water levels are provided for $t \in [0, 9]$.
2. **Feature Construction:** Dynamic lag arrays, rainfall windows, and physics-derived features are assembled at step $t$.
3. **LightGBM Prediction:** Predict $\Delta WL_{\text{LGB}}$ using the corresponding node-type LightGBM model.
4. **ARX Prediction:** Predict $\Delta WL_{\text{ARX}}$ via per-node linear dot product.
5. **Ensemble Blending:** Compute $\Delta WL_{\text{final}} = 0.90 \times \Delta WL_{\text{LGB}} + 0.10 \times \Delta WL_{\text{ARX}}$.
6. **Safeguard Enforcement:** Apply adaptive clipping, drift anchor bounds, physical floors, and ceilings.
7. **History Update:** Advance water-level and delta queues with newly predicted states.
8. **Recursive Iteration:** Repeat steps 2–7 until event completion.

---

## Stability & Physical Guards

To guarantee numeric stability across multi-hundred-step rollouts:

- **Zero-Area / Ghost Node Seeding:** Nodes with missing dynamic observations are initialized with floor elevation or spatial median prior to rollout, preventing NaN propagation.
- **Adaptive $3\sigma$ Soft Clipping:** Applied after step 20 to constrain predicted increments within $\mu \pm 3\sigma$ of recent 20-step delta history.
- **Warmup-Relative Drift Anchor:** Restricts total water-level deviation from the warmup baseline to $3 \times \text{max\_warmup\_range}$.
- **2D Physical Surface Floor:** Softplus constraint applied exclusively to 2D surface nodes:
  $$WL_{\text{2D}} = \text{floor\_elevation} + \ln\left(1 + e^{WL - \text{floor\_elevation}}\right)$$
  *(Note: Softplus is omitted on 1D underground nodes to allow legitimate pressure-free gravity flow below invert levels).*
- **Hard Physical Ceiling:** Clamps water depth to a maximum of 15.0 ft above floor elevation.
- **Sanity Validation:** Vectorized checks ensure zero NaN or Infinity values in generated submission frames.

---

## Evaluation

The competition uses **Standardized Root Mean Squared Error (SRMSE)**, computed in a 5-level hierarchy:

$$\text{SRMSE}_{\text{node}} = \frac{\text{RMSE}_{\text{node}}}{\sigma_{\text{node, train}}}$$

1. **Level 1 (Per-Node):** Node RMSE normalized by training-data water-level standard deviation ($\sigma_{\text{node, train}}$).
2. **Level 2 (Node Type Average):** Unweighted average across 1D nodes ($\text{SRMSE}_{\text{1D}}$) and 2D nodes ($\text{SRMSE}_{\text{2D}}$).
3. **Level 3 (Event Average):** $0.5 \times \text{SRMSE}_{\text{1D}} + 0.5 \times \text{SRMSE}_{\text{2D}}$.
4. **Level 4 (Model Average):** Mean event score within each hydraulic model.
5. **Level 5 (Final Competition Score):** Mean score across both hydraulic models.

*Unit tests verifying all 5 metric levels are embedded and executed directly within the pipeline notebook (`urbanfloodbench_pipeline.ipynb`).*

---

## Results

- **Private Leaderboard Rank: 72**
- **Submission Output:** `submission.csv` containing 50,910,192 predicted rows across all test events.
- **Prediction Bounds:** Water levels strictly bounded within $[0.0000, 361.7103]\text{ ft}$.

---

## Project Structure

```
UrbanFloodBench/
├── README.md
├── urbanfloodbench_pipeline.ipynb
├── requirements.txt
├── .gitignore
├── LICENSE
├── results/
│   └── leaderboard.png
└── docs/
    └── pipeline.png
```

---

## Installation

```bash
# Clone repository
git clone https://github.com/<your-username>/UrbanFloodBench.git
cd UrbanFloodBench

# Install required dependencies
pip install -r requirements.txt
```

---

## Dataset

> **Note:** The competition dataset is **not** included in this repository due to Kaggle competition terms.

To run the pipeline locally or on Kaggle:
1. Register for the [UrbanFloodBench Kaggle Competition](https://www.kaggle.com/competitions/urban-flood-modelling).
2. Download the official dataset files (`Models/Model_1/`, `Models/Model_2/`, `sample_submission.csv`).
3. Update the dataset directory paths (`BASE` and `SUB_PATH`) in Section 3 of `urbanfloodbench_pipeline.ipynb`.

---

## Running the Notebook

1. Open `urbanfloodbench_pipeline.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
2. Confirm environment paths under **Section 3: Environment & Configuration**.
3. Execute all cells from top to bottom.

*Note: Model training across both hydraulic networks requires substantial computational resources (GPU recommended for LightGBM).*

---

## Tech Stack

| Component | Library / Framework | Usage |
|---|---|---|
| **Language** | Python 3.10+ | Primary environment |
| **GBDT Engine** | LightGBM | Multi-model gradient boosting |
| **Linear Models** | Scikit-learn (`Ridge`, `GroupKFold`) | Per-node ARX models & CV splitting |
| **Data Manipulation** | Pandas, NumPy | Vectorized feature construction & array operations |
| **Execution** | Jupyter Notebook | End-to-end pipeline execution |

---

## Competition Reference

- **Kaggle Competition Page:** [UrbanFloodBench: Flood Modelling](https://www.kaggle.com/competitions/urban-flood-modelling)

---

## Citation

If referencing this competition or dataset, please cite the official benchmark paper:

```bibtex
@misc{urbanfloodbench2026,
  author = {Jia Yu Lim and Sanka Rasnayaka and Viraj Vidura Herath Herath Mudiyanselage and Lucy Marshall and Hui Zou and Abhishek Saha},
  title = {UrbanFloodBench: Flood Modelling},
  howpublished = {Kaggle},
  year = {2026},
  url = {https://www.kaggle.com/competitions/urban-flood-modelling}
}
```

---

## License

This repository source code and documentation are released under the [MIT License](LICENSE).  
*The MIT License applies strictly to repository code and does not extend to the Kaggle UrbanFloodBench competition dataset.*
