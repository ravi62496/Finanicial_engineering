# Deep Optimal Stopping (DOS) for High-Dimensional Early-Exercise Options

PyTorch implementation of the **Deep Optimal Stopping (DOS)** method based on:
> Sebastian Becker, Patrick Cheridito, Arnulf Jentzen.  
> **"Deep Optimal Stopping"**, *Journal of Machine Learning Research (JMLR)*, 20(2019): 1-25.

---

## Method Overview & Mathematics

The algorithm solves the optimal stopping problem:
$$V_0 = \sup_{\tau \in \mathcal{T}} \mathbb{E}[g(\tau, X_\tau)]$$
for Markovian asset dynamics $X_n \in \mathbb{R}^d$ and discounted payoffs $g(n, X_n)$ on discrete exercise grid $t_n = n T / N$.

1. **State Augmentation**: $Y_n = (X_n, g(n, X_n)) \in \mathbb{R}^{d+1}$ (paper Section 4.1).
2. **Stopping Policy Networks**: At each date $n = N-1, \dots, 1$, a feedforward neural network $F_{\theta_n}: \mathbb{R}^{d+1} \to (0, 1)$ with depth $I=2$, hidden width $q_1 = d+40$, Batch Normalization, ReLU activation, and Sigmoid output approximates the stopping probability.
3. **Fresh-Batch Backward Induction**: Networks are trained backwards from $N-1$ to $1$. At every gradient step, fresh sample paths are drawn. Continuation payoff $V_{n+1}$ is computed by forward-evaluating frozen networks $f_{n+1}, \dots, f_{N-1}$ in `eval()` mode. The network maximizes paper Eq. (15):
   $$\max_{\theta_n} \mathbb{E}\left[ g(n, X_n) F_{\theta_n}(Y_n) + V_{n+1} (1 - F_{\theta_n}(Y_n)) \right]$$
4. **Time 0 Decision**: $f_0 = 1$ if $g(0, x_0) \ge \hat{C}_0 = \mathbb{E}[g(\tau_1, X_{\tau_1})]$ else $0$ (paper Remark 6).
5. **Lower Bound $\hat{L}$**: Fresh trial paths $K_L$ evaluated forward under $f^\Theta$ (paper Section 3.1).
6. **Nested Dual Upper Bound $\hat{U}$**: Outer paths $K_U$, inner continuation paths $J$, Doob-Meyer martingale increments $\Delta M_n$, and Snell envelope dual bound (paper Section 3.2).
7. **Point Estimate and 95% Confidence Interval**:
   $$\text{Point Estimate} = \frac{\hat{L} + \hat{U}}{2}, \quad 95\% \text{ CI} = \left[ \hat{L} - 1.96 \frac{\hat{\sigma}_L}{\sqrt{K_L}}, \; \hat{U} + 1.96 \frac{\hat{\sigma}_U}{\sqrt{K_U}} \right]$$

---

## Methodological Note: Ambiguity in Training Steps

> [!NOTE]
> **Ambiguity in Becker et al. (2019, Section 4.1)**:  
> The paper states:
> *"We conducted 3,000+d training steps, in each of which we generated a batch of 8,192 paths of $(X_n)_{n=0}^N$."*  
> The paper text does not explicitly specify whether **3,000 + d steps** is performed **per neural network** at each time step $n \in \{1, \dots, N-1\}$ (amounting to $(N-1) \times (3,000 + d)$ total gradient updates), or **in total across all networks** (which would be $(3,000 + d) / (N-1)$ updates per network).
> In this implementation, `steps_per_network` is a configurable parameter (set in YAML configs):
> - In `dos/config/paper.yaml`, we execute `3000 + d` steps **per network** to ensure full asymptotic convergence and tightness of the learned exercise boundary.
> - In `dos/config/dev.yaml`, `steps_per_network` is set to `100` for rapid development and testing.

---

## Directory Layout

```
dos/
  config/         dev.yaml, paper.yaml, products/*.yaml
  models/         black_scholes.py (Cholesky, substepping, streaming)
  products/       max_call.py, american_put.py, basket_put.py, callable_mbrc.py
  networks.py     StoppingNetwork (BatchNorm, eval-mode hard decisions)
  train.py        Fresh-batch backward induction training loop
  bounds.py       Streaming lower_bound(), chunked upper_bound(), CI
  benchmarks/     binomial_1d.py, reference_values.py
  experiments/    run_price.py, run_table1.py, run_scaling.py, run_ablation.py
tests/            Rigorous unit and statistical test suite
```

---

## How to Run

```powershell
# Run all unit tests
python -m unittest discover tests -v

# Price an option using dev config
python dos/experiments/run_price.py --config dos/config/dev.yaml --product dos/config/products/max_call.yaml

# Price an option using full paper config
python dos/experiments/run_price.py --config dos/config/paper.yaml --product dos/config/products/max_call.yaml
```
