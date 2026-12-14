# Controlled Symbolic Neural ODE for a Differential-Drive Mobile Robot
**Experimental notebook | equation discovery, validation, Lipschitz analysis and numerical integration**

Goal: recover two explicit continuous-time equations for wheel speeds from `Data.csv`:
$$\dot{x}=f_\theta(x,u),\quad x=(\omega_L,\omega_R)^T,\quad u=(V_L,V_R)^T.$$
The main model is a sparse Equation Learner (EQL) with trainable affine mathematical units embedded inside a differentiable RK4 Neural ODE. No measured acceleration is required for its training. The output is a mathematical formula, not just a weight file. The learned model is an *effective* voltage-to-speed model; the data do not establish that wheel velocities alone are a complete Markov state or that the identified equation is unique.

**Run:** put `Data.csv` beside this notebook (or upload it in Colab), install dependencies if needed, and execute cells in order. Default configuration performs the full experiment using sampled training windows from the entire chronological training block. GPU acceleration is recommended; the recurrent RK4 training and repeated pruning/refits can be computationally expensive. The main CSV is not bundled; upload your own copy. Use `MODE="smoke"` for a very short test; `MODE="research"` increases repetitions and optimization. Full-mode results are written to `robot_ode_results/`; other modes use separate directories. No result is assumed in advance.

Methodology: EDA → leakage-safe preprocessing → linear and integral SINDYc baselines → MLP Neural ODE → sparse EQL Neural ODE → pruning/refit → explicit equations → untouched test evaluation → Lipschitz/well-posedness → solver and robustness analysis. Optional Lipschitz-regularized EQL is included. The feature library constrains the hypothesis space, but term selection and coefficients are learned.
