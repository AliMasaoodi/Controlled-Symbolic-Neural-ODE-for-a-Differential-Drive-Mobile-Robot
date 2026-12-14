# Controlled Symbolic Neural ODE for Differential-Drive Mobile Robot Dynamics

**Differential equation discovery · Equation Learner (EQL) · Neural ODEs · Lipschitz analysis**
<!-- 
![Python](https://img.shields.io/badge/Python-3-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Neural%20ODE-EE4C2C)
![SymPy](https://img.shields.io/badge/SymPy-Symbolic%20Equations-3B5526)
![Jupyter](https://img.shields.io/badge/Jupyter-Research%20Notebook-F37626)
![Results](https://img.shields.io/badge/Results-Preliminary%20smoke%20run-lightgrey)
--!>
$$
\Large\color{#2986CC}{\textbf{Prepared By:}}\quad
\textbf{Ali Abdul-Hussein Mohammed}
$$

$$
\Large\color{#2E8B57}{\textbf{Supervisor:}}\quad
\textbf{Ahmed Abdulhadi Al-Moadhen}
$$

## 1. Overview

This research project investigates **data-driven discovery of explicit continuous-time differential equations** governing the wheel-speed dynamics of a two-wheel differential-drive mobile robot. Given measured motor voltages and angular wheel velocities, the objective is to identify an interpretable, controlled dynamical model that can predict the robot's wheel speeds over time without requiring measured angular accelerations for training.

The proposed approach integrates a sparse **Equation Learner (EQL)** with a **Neural Ordinary Differential Equation (Neural ODE)** trained through differentiable fourth-order Runge–Kutta (RK4) integration. Unlike a conventional black-box neural network, the selected EQL can be exported as explicit mathematical equations in physical units and evaluated independently of PyTorch.

<p align="center">
  <img src="assets/figures/21_robot_system_schematic.png" alt="Differential-drive robot with left and right motor voltage inputs and wheel-speed measurements" width="650">
</p>

*Figure 1. Robot input–state configuration (conceptual schematic; not to scale).*

**Scope:** The model represents effective voltage-to-wheel-speed dynamics, not the full robot pose, electrical motor dynamics, or contact mechanics. The measurements do not establish that two wheel velocities form a complete Markov state or that the identified equations are unique.

[Methodology](#3-proposed-methodology) · [Dataset](#4-dataset) · [Results](#6-preliminary-results) · [Lipschitz analysis](#7-lipschitz-analysis-and-well-posedness) · [Quick start](#9-installation-and-execution) · [References](#13-references)

## 2. Mathematical problem formulation

Let the state vector and control input be

$$
x(t)=\begin{bmatrix}\omega_L(t)\\\omega_R(t)\end{bmatrix},
\qquad
u(t)=\begin{bmatrix}V_L(t)\\V_R(t)\end{bmatrix}.
$$

The controlled differential equation to be discovered is

$$
\dot{x}(t)=f_\theta\big(x(t),u(t-\tau)\big),
$$

where $\theta$ denotes learnable parameters and $\tau$ is an input delay selected using validation data. The two outputs of the vector field are the left and right angular accelerations.

The EQL operates on scale-normalized states $z=D_x^{-1}x$ and inputs $q=D_u^{-1}u$. Its trainable affine units are combined through identity, hyperbolic tangent and pairwise product operations:

$$
v=\begin{bmatrix}z\\q\end{bmatrix},\qquad a=W_hv+b_h,
$$

$$
\phi(v)=\begin{bmatrix}
v\\
\tanh(a_{1:n_t})\\
a_{n_t+1}a_{n_t+2}\\
\vdots\\
a_{n_t+2n_p-1}a_{n_t+2n_p}
\end{bmatrix}.
$$

The normalized vector field is $g_\theta(z,q)=(W_o\odot M)\phi(v)+b_o$, where $M$ is a pruning mask. The physical vector field is recovered as $f_\theta(x,u)=D_xg_\theta(D_x^{-1}x,D_u^{-1}u)$.

This architecture defines a structured hypothesis space while learning the affine transformations, output coefficients and retained terms from measurements. The default EQL uses eight tanh units and four product units, together with direct input/state features.

## 3. Proposed methodology

<p align="center">
  <img src="assets/figures/07_method_eql_neural_ode.png" alt="EQL Neural ODE pipeline from measured windows through symbolic vector field, differentiable RK4, trajectory loss and pruning" width="100%">
</p>

*Figure 2. EQL–Neural ODE training and symbolic equation extraction.*

1. **Exploratory data analysis:** validate timestamps and measurements; inspect input switching, speed quantization, signal distributions and correlations.
2. **Leakage-safe preprocessing:** chronological data partitioning, training-derived normalization, split-local optional filtering and temporal windows contained within each partition.
3. **Baseline identification:** integral least-squares initialization, independent and coupled linear models, integral SINDYc and MLP Neural ODE.
4. **Trajectory-based EQL training:** integrate the learned vector field with differentiable RK4 and zero-order-held voltages; optimize multi-step trajectory error using Adam, curriculum learning and validation-based early stopping.
5. **Symbolic sparsification:** penalize output coefficients, prune small terms, refit and select the model using validation rollout error. The optional Lipschitz-regularized EQL adds a differentiable sensitivity-bound penalty.
6. **Equation extraction:** transform the learned equations back to physical units with SymPy, then verify agreement between PyTorch and the exported symbolic/numerical implementations.
7. **Independent test evaluation:** compare frozen models on common held-out windows, open-loop trajectories, residuals and operating regimes.
8. **Mathematical and numerical analysis:** compute state/input Jacobians, Lipschitz estimates and upper bounds, equilibrium linearizations, solver errors and sensitivity to perturbations.

The trajectory objective includes a multi-step mean-squared error and, for EQL models, sparsity and equilibrium penalties. The Lipschitz-regularized variant adds a bound-based regularization term. No measured acceleration target is required.

## 4. Dataset

The notebook expects `Data.csv` from the differential-drive robot experiment. The upstream project identified in the notebook is [RAI-Techno/ddmr_control](https://github.com/RAI-Techno/ddmr_control). Obtain the corresponding CSV separately; it is not included in this README package.

### Required CSV schema

| Column (exact header) | Description | Unit |
|---|---|---|
| `Time (s)` | Measurement time | s |
| `Left_Volt (V)` | Left motor voltage | V |
| `Right_Volt (V)` | Right motor voltage | V |
| `Left_Speed (rad/s)` | Left wheel angular speed | rad/s |
| `Right_Speed (rad/s)` | Right wheel angular speed | rad/s |

### Recorded dataset characteristics

The saved notebook output reports the following:

| Property | Value |
|---|---:|
| Observations | 338,550 |
| Sampling interval | 0.01 s |
| Sampling frequency | 100 Hz |
| Recording duration | 3,385.49 s |
| Missing observations / duplicates | 0 / 0 |
| Wheel-speed quantization (approx.) | 0.42 rad/s |
| Left/right voltage correlation | 0.759 |
| Left/right speed correlation | 0.881 |

The chronological split is approximately **70% training / 15% validation / 15% test**. The saved run contains 236,984 training, 50,783 validation and 50,783 test observations. Training scales are computed from the training partition; the test partition is reserved for assessment of frozen models.

![Recorded motor voltages and wheel speeds with chronological split boundaries](assets/figures/01_full_recording.png)

*Figure 3. Recorded voltage and wheel-speed signals with train/validation/test boundaries.*

## 5. Compared models

| Model | Description |
|---|---|
| Persistence | Constant initial wheel speed; reference baseline |
| Linear independent | Independent affine wheel dynamics |
| Linear coupled | Affine dynamics allowing cross-wheel coupling |
| Integral SINDYc | Sparse controlled dynamics identified from an integral feature library |
| MLP Neural ODE | Nonlinear neural vector field and differentiable integration |
| **EQL Neural ODE** | Proposed sparse, interpretable vector field with trainable mathematical units |
| Lipschitz EQL | EQL variant trained with an additional state-sensitivity bound penalty |

The notebook evaluates common held-out windows using RMSE, MAE, $R^2$, normalized RMSE, maximum error, divergence fraction and batched rollout time. Symbolic-model complexity is represented by nonzero output coefficients, including biases; it is a proxy rather than a complete measure of expression complexity.

## 6. Preliminary results

> **Experiment status:** The figures and numerical values below are extracted from the saved **CPU smoke-mode run (seed 7)** in the supplied notebook. They are preliminary execution-check results, not full-training or publication-grade evidence. Full and research modes must be run before drawing robust comparative conclusions.

### 6.1. Discovered differential equations

The smoke run selected a delay of one sample ($\tau=0.01$ s) and an EQL pruning threshold of 0.05. Its exported main EQL simplified to an affine system with ten active output coefficients, including biases.

$$
\begin{aligned}
\dot{\omega}_L={}&-2.043248\,\omega_L-0.161133\,\omega_R\\
&+5.439717\,V_L+1.162159\,V_R+3.870678
\end{aligned}
$$

$$
\begin{aligned}
\dot{\omega}_R={}&+0.349917\,\omega_L-2.467629\,\omega_R\\
&+0.433910\,V_L+6.125274\,V_R+2.103756
\end{aligned}
$$

In these equations, $V_L$ and $V_R$ denote the delayed input voltages. Coefficients are rounded for display; the notebook exports full-precision formulas. The EQL architecture permits nonlinear terms, but none survive in this particular preliminary model. These equations are not claimed to be unique physical laws.

### 6.2. Measured versus predicted dynamics

![Measured and predicted wheel-speed trajectories on a held-out segment](assets/figures/11_measured_vs_predicted.png)

*Figure 4. Open-loop trajectories initialized from one measured state and driven by recorded voltages. The plotted segment is selected using input events, not low prediction error.*

### 6.3. Held-out model comparison

Results at the **0.5 s prediction horizon** from the stored run (RMSE in rad/s; lower is better).

| Model | Pooled RMSE | Left RMSE | Right RMSE | Active coefficients |
|---|---:|---:|---:|---:|
| Integral SINDYc | **1.2859** | 1.6781 | 0.7006 | 49 |
| Linear coupled | 1.6156 | 1.8113 | 1.3927 | 10 |
| Linear independent | 1.6180 | 1.8138 | 1.3949 | 6 |
| Lipschitz EQL | 1.6288 | 1.8283 | 1.4012 | 10 |
| **EQL Neural ODE** | 1.6288 | 1.8283 | 1.4012 | 10 |
| Persistence | 2.8469 | 3.4340 | 2.1017 | — |
| MLP Neural ODE | 3.0407 | 3.8195 | 1.9755 | — |

The main EQL produced a compact explicit model and outperformed persistence and the MLP in this short run. Integral SINDYc achieved the lowest error at this horizon, while the linear baselines were marginally better than the EQL. The EQL's advantage here is symbolic compactness relative to SINDYc, not superior predictive accuracy across all models.

![Prediction horizon error across compared models](assets/figures/13_prediction_horizon_error.png)

*Figure 5. Prediction error as a function of rollout duration.*

<details>
<summary><strong>Additional training and validation figures</strong></summary>

### Learning curves

![Training and validation learning curves](assets/figures/09_training_curves.png)

### Accuracy versus symbolic complexity

![Validation accuracy against symbolic coefficient count](assets/figures/23_symbolic_model_complexity.png)

### Residual diagnostics

![Residual distributions and autocorrelation](assets/figures/15_residual_analysis.png)

### Extended open-loop prediction

![Extended open-loop comparison](assets/figures/25_extended_open_loop.png)

</details>

## 7. Lipschitz analysis and well-posedness

The notebook uses analytical Jacobians in physical coordinates,

$$
J_x(x,u)=\frac{\partial f_\theta}{\partial x},
\qquad
J_u(x,u)=\frac{\partial f_\theta}{\partial u},
$$

to study sensitivity to states and inputs. On the recorded rectangular domain, the procedure estimates maximum spectral norms numerically and computes conservative analytical upper bounds using the EQL structure, derivative bounds and the product rule.

For the main EQL, the saved smoke run reports:

| Quantity | Numerical estimate | Analytical upper bound |
|---|---:|---:|
| State sensitivity | 2.502105 | 3.226835 |
| Input sensitivity | 6.662485 | 8.285432 |

The numerical maximum is a lower estimate of the supremum, not a certificate. The analytical upper-bound formula is mathematically conservative, but its implementation uses ordinary floating-point arithmetic rather than interval-certified rounding.

![State and input Lipschitz estimates versus analytical upper bounds](assets/figures/24_lipschitz_comparison.png)

*Figure 6. Comparison of numerical estimates and structural upper bounds.*

Smooth EQL operations support local existence and uniqueness for fixed-input intervals; the solutions can be concatenated across piecewise-constant voltage changes. Local Lipschitz continuity alone is not a proof of global existence, global asymptotic stability, or forward invariance of the recorded domain. The notebook also examines equilibrium points and their local linearizations.

**Implementation caveat:** The saved run's global-state-Lipschitz flag is `False`, despite the displayed main EQL being affine. The symbolic zero test uses `coeff_monomial(...) != 0`, which can misclassify SymPy floating-point zeros (`Float(0) != 0` is true). The displayed affine model is globally Lipschitz in its state for fixed inputs, but the notebook's automated flag should be corrected and revalidated before using it as evidence for arbitrary fitted models. The supplied notebook has not been modified.

## 8. Numerical integration and robustness

The solver study integrates the **same exported equation** using Euler, Heun, RK4 and adaptive RK45. A tight-tolerance DOP853 numerical solution serves as the reference. Integration restarts at voltage switches to respect the zero-order-hold input.

Numerical error relative to the reference is distinguished from model error relative to recorded measurements. Runtime and vector-field evaluation counts are also compared. Additional experiments assess initial-state perturbations, input noise and optional architecture/filtering ablations.

![Numerical error against step size and vector-field evaluations for the solver comparison](assets/figures/18_solver_comparison.png)

*Figure 7. Numerical accuracy and computational cost for the exported preliminary model.*

## 9. Installation and execution

### 9.1. Create an environment

A clean Python 3 environment is recommended. For example, using Anaconda Prompt:

```bash
conda create -n robot-ode python=3.11 -y
conda activate robot-ode
python -m pip install torch numpy pandas scipy sympy scikit-learn matplotlib jupyter ipykernel
python -m ipykernel install --user --name robot-ode --display-name "Python (robot-ode)"
jupyter notebook
```

These commands are a suggested environment setup, not an exact dependency lockfile. For GPU execution, install a compatible PyTorch build using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) before running the notebook.

### 9.2. Prepare the dataset and notebook

1. Place `Data.csv` beside the [experimental notebook](Predicting%20of%20D.Es%20Governing%20Differential-Drive%20Mobile%20Robot%20Dynamics%20Using%20Neural%20ODE%20and%20Lipschitz.ipynb), or upload it to the root of a Colab session.
2. Open the notebook in Jupyter, VS Code or Google Colab using the intended environment.
3. Restart the kernel and execute the first setup cell before importing scientific libraries.
4. Run all cells in order. The preflight checks native libraries in a subprocess to help diagnose kernel crashes before the main experiment.

### 9.3. Select an experiment mode

The current notebook defaults to **`smoke`** mode and **`cpu`**. For the full experiment, change the first setup cell before running it:

```python
MODE = "full"                  # smoke | full | research
REQUESTED_DEVICE = "auto"      # cpu | auto | cuda
CPU_THREADS = 1
SHOW_FIGURES = True
```

| Configuration | Smoke (default) | Full | Research |
|---|---:|---:|---:|
| Seeds | 1 | 1 | 5 |
| Maximum main training epochs | 2 | 60 | 120 |
| Training steps per epoch | 2 | 40 | 80 |
| Curriculum horizons (samples) | 3, 5 | 10, 25, 50 | 10, 25, 50 |
| Refit epochs | 1 | 15 | 30 |
| Sampled test windows | 12 | 320 | 320 |
| Maximum test horizon | 0.5 s | 10 s | 10 s |
| Output directory (default) | `robot_ode_results_smoke/` | `robot_ode_results/` | `robot_ode_results_research/` |

The first cell also accepts `ROBOT_MODE` and `ROBOT_DEVICE` environment variables. `ROBOT_OUT` can override the output path. CUDA is optional; failed CUDA preflight falls back to CPU. Full and research modes can be computationally expensive because training differentiates through repeated integration steps and includes pruning/refitting.

## 10. Repository structure and generated outputs

Suggested repository layout (retain the original notebook filename, or update the link above if renaming):

```text
.
├── README.md
├── Predicting of D.Es Governing Differential-Drive Mobile Robot Dynamics Using Neural ODE and Lipschitz.ipynb
├── Data.csv                              # Obtain separately
├── assets/
│   └── figures/                         # 25 PNGs extracted from the saved notebook
└── robot_ode_results/                    # Created by full mode
    ├── config.json
    ├── checkpoints/                      # PyTorch state dictionaries
    ├── equations/                        # TXT, TEX, JSON and executable Python RHS
    ├── figures/                          # Generated scientific plots
    └── metrics/                          # CSV metrics and run manifest
```

The notebook exports a ZIP archive of the results directory. Important outputs include:

| File (relative to the results directory) | Purpose |
|---|---|
| `equations/eql_neural_ode.txt` | Discovered equations and delay |
| `equations/eql_neural_ode.tex` | LaTeX equations |
| `equations/eql_neural_ode.json` | Machine-readable equations and scaling |
| `equations/eql_neural_ode.py` | Standalone numerical vector field |
| `metrics/test_metrics.csv` | Held-out model comparison across horizons |
| `metrics/repeated_seed_metrics.csv` | Per-seed evaluation |
| `metrics/lipschitz.csv` | State/input Lipschitz diagnostics |
| `metrics/solver_comparison.csv` | Numerical solver comparison |
| `metrics/run_manifest.json` | Execution metadata and reproducibility information |

When using the exported Python RHS, the caller must supply the appropriately delayed voltages; the function itself does not buffer input history.

## 11. Figure gallery

All 25 original PNGs embedded in the supplied notebook are preserved in `assets/figures/`. The following links provide the complete gallery without making the README unnecessarily long.

| Category | Figures |
|---|---|
| Data exploration | [Recording](assets/figures/01_full_recording.png) · [Distributions](assets/figures/02_signal_distributions.png) · [Relationships](assets/figures/03_relationships.png) · [Switching transient](assets/figures/04_transient_quantization.png) |
| Preprocessing | [Delay diagnostic](assets/figures/05_input_delay_diagnostic.png) · [Filtering](assets/figures/06_filter_comparison.png) · [Delay selection](assets/figures/08_delay_selection.png) |
| Architecture and training | [EQL pipeline](assets/figures/07_method_eql_neural_ode.png) · [Training curves](assets/figures/09_training_curves.png) · [Pruning trade-off](assets/figures/10_accuracy_complexity.png) · [Symbolic complexity](assets/figures/23_symbolic_model_complexity.png) |
| Predictive evaluation | [Trajectories](assets/figures/11_measured_vs_predicted.png) · [Parity](assets/figures/12_prediction_parity.png) · [Horizon error](assets/figures/13_prediction_horizon_error.png) · [Model comparison](assets/figures/14_model_comparison.png) · [Residuals](assets/figures/15_residual_analysis.png) · [Operating regimes](assets/figures/16_operating_regime_comparison.png) · [Extended rollout](assets/figures/25_extended_open_loop.png) |
| Mathematical analysis | [Lipschitz heatmap](assets/figures/17_lipschitz_heatmap.png) · [Phase plane](assets/figures/22_learned_vector_field.png) · [Lipschitz comparison](assets/figures/24_lipschitz_comparison.png) |
| Solver and robustness | [Solvers](assets/figures/18_solver_comparison.png) · [Perturbations](assets/figures/19_sensitivity_robustness.png) · [Ablation](assets/figures/20_ablation_comparison.png) |
| System overview | [Robot schematic](assets/figures/21_robot_system_schematic.png) |

## 12. Limitations and reproducibility

- The included run uses one seed and smoke-mode training. Use research mode for repeated-seed analysis before reporting robust performance claims.
- Missing motor current, pose, load and contact information may limit state sufficiency and physical interpretation.
- Correlated voltage inputs can limit identification of cross-coupling effects; independent experiments and persistently exciting inputs would improve identifiability.
- Overlapping test windows are not independent statistical replicates.
- The measured-domain Lipschitz bounds do not establish that the domain is invariant or that all learned dynamics are globally stable.
- Symbolic sparsity and prediction accuracy should be evaluated jointly. A nonlinear architecture does not guarantee discovery of nonlinear equations.
- Dataset redistribution rights and repository licensing are not established by the notebook; review them before publishing or redistributing data.

## 13. References

The custom EQL implementation is inspired by equation-learning methods; it is not a reproduction of their original software.

1. Sahoo, S. S., Lampert, C. H., & Martius, G. (2018). *Learning Equations for Extrapolation and Control*. ICML. [Paper](https://proceedings.mlr.press/v80/sahoo18a.html)
2. Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). *Sparse Identification of Nonlinear Dynamics with Control (SINDYc)*. [Paper](https://arxiv.org/abs/1605.06682)
3. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). *Neural Ordinary Differential Equations*. NeurIPS. [Paper](https://arxiv.org/abs/1806.07366)
4. RAI-Techno. *Differential-drive mobile robot control* (upstream dataset project identified in the notebook). [Repository](https://github.com/RAI-Techno/ddmr_control)

---

**Research areas:** System identification · Scientific machine learning · Symbolic regression · Neural differential equations · Mobile robotics · Nonlinear dynamics · Numerical analysis
