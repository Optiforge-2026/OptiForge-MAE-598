# Sea-Wave Energy Converter (WEC) Multi-Objective Optimization

**Authors:** Wei Lu, Kouassi Ngoran Abel, YenChun Pan, Romeo Anderson Konadu, Aaldin Kesavan Helen  
**Department of Mechanical Engineering, Arizona State University (ASU)**  
**Course:** MAE 598 | **Instructor:** Dr. Yi Ren  

---

## 1. Overview & Motivation

Wave Energy Converters (WECs) offer a promising pathway for harvesting clean, renewable marine energy. However, designing an effective point-absorber WEC requires balancing three competing engineering goals:
1. **Maximizing electrical power generation** ($\overline{P}$)
2. **Minimizing structural and generator mass** ($M_{\text{total}}$)
3. **Minimizing capital and deployment costs** ($C_{\text{total}}$)

This project formulates the design of a direct-drive, linear permanent-magnet generator (LPMG) point-absorber WEC as a **multi-objective, nonconvex nonlinear program (NLP)**. By evaluating both weighted-sum scalarization and $\varepsilon$-constraint sweeps, we map the Pareto-optimal trade-offs and identify the true physical bottlenecks governing ocean wave energy harvesting.

---

## 2. System Architecture & Physics Model

The converter consists of a cylindrical High-Density Polyethylene (HDPE) floating buoy coupled via a vertical translator to a submerged linear permanent-magnet generator. As ocean waves heave the buoy vertically, the translator—carrying a stack of permanent magnets—reciprocates inside a stationary stator wound with copper coils, inducing an alternating electromotive force (EMF).

![Device Schematic: Heaving buoy, translator, permanent magnets, and stator/coil linear generator](assets/device-schematic.png)
*Figure 1: Device schematic showing the heaving buoy, translator shaft, permanent magnets, and stationary stator coils.*

### Key Modeling Assumptions
* **Single Degree of Freedom (1-DOF):** Motion is restricted to vertical heave $x(t) = A \sin(\omega t)$, evaluated at a representative mid-period swell ($A_{\text{wave}} = 1.0\text{ m}$, $T = 6.5\text{ s}$, $\omega = 0.967\text{ rad/s}$).
* **Incompressible Seawater:** Hydrostatic and dynamic drag pressures act uniformly on the thin-walled cylindrical buoy ($\rho_w = 1025\text{ kg/m}^3$, $C_D = 1.2$).
* **Simplified Linear Generator:** Internal coil resistance is neglected relative to the external resistive load $R_L$, and the magnetic flux gradient $d\Phi/dx$ is modeled as constant across the air gap.

### Governing Equations

* **Average Electrical Power ($\overline{P}_e$):**
  $$\overline{P}_e = \frac{K_e^2 A^2 \omega^2}{2 R_L}, \quad \text{where } K_e = N \frac{d\Phi}{dx} \approx N \frac{B A_c}{g}$$

* **Buoy Structural Sizing & Mass:**
  Using thin-walled hoop stress limits with HDPE ($\sigma_{\text{yield}} = 21.9\text{ MPa}$, safety factor $FS = 5.0$), the minimum wall thickness and total polymer mass are:
  $$t_s \ge \frac{P_w R_b FS}{\sigma_{\text{yield}}}, \quad M_{\text{poly}} = \rho_{\text{poly}} \pi H_b (2 R_b t_s - t_s^2)$$

* **Total System Cost ($C_{\text{total}}$):**
  $$C_{\text{total}} = C_{\text{BOP}} + C_{\text{poly}} M_{\text{hull}} + C_{\text{cu}} M_{\text{cu}} + C_{\text{mag}/m} L_m$$
  where balance-of-plant/mooring costs are fixed at $C_{\text{BOP}} = \$130,000$ to reflect utility-scale marine deployment.

---

## 3. Optimization Formulation

### Decision Variables
The design vector $x = [R_b, t_s, H_b, N, B, g, R_L]^\top$ spans six continuous variables and one integer variable ($N$, handled via continuous relaxation followed by integer rounding and local re-polishing):

| Symbol | Description | Units | Type | Bounds |
| :--- | :--- | :---: | :---: | :---: |
| $R_b$ | Buoy outer radius | $\text{m}$ | Continuous | $[0.40, 1.50]$ |
| $t_s$ | Hull shell wall thickness | $\text{m}$ | Continuous | $[0.004, 0.030]$ |
| $H_b$ | Buoy height | $\text{m}$ | Continuous | $[0.80, 2.50]$ |
| $N$ | Number of coil turns | $\text{turns}$ | Integer | $[50, 800]$ |
| $B$ | Magnetic flux density | $\text{T}$ | Continuous | $[0.20, 1.30]$ |
| $g$ | Magnet-coil air gap | $\text{m}$ | Continuous | $[0.003, 0.015]$ |
| $R_L$ | External load resistance | $\Omega$ | Continuous | $[5.0, 200.0]$ |

### Normalized Multi-Objective Function
To balance conflicting units, each objective is normalized against reference scales ($P_{\text{ref}}$, $M_{\text{ref}} = 100,000\text{ kg}$, $C_{\text{ref}}$):

$$\min_{x} \; J(x) = -w_P \frac{\overline{P}_L(x)}{P_{\text{ref}}} + w_M \frac{M_{\text{total}}(x)}{M_{\text{ref}}} + w_C \frac{C_{\text{total}}(x)}{C_{\text{ref}}}$$

subject to **10 normalized engineering constraints** covering mechanical hoop stress, peak voltage ($V_{\text{peak}} \le V_{\text{rated}}$), peak current, thermal current density ($J_{\text{current}} \le 5 \times 10^6\text{ A/m}^2$), core magnetic saturation ($B \le 1.3\text{ T}$), translator stroke clearance, buoy freeboard, and mass/cost budgets.

---

## 4. Solution Methodology

Because the objective and constraints exhibit strong nonlinear coupling and nonconvexity (e.g., $1/g^2$ and $1/R_L$ dependencies), we implemented a two-stage numerical strategy in Python (`SciPy`):

1. **Variable & Constraint Scaling:** All decision variables were mapped to the unit hypercube $[0, 1]^7$, and every inequality constraint was normalized by its physical limit to prevent ill-conditioned Hessians during Sequential Quadratic Programming (`SLSQP`).
2. **Multi-Start & Fallback Robustness:** Each subproblem was solved with Gaussian-perturbed warm starts ($\sigma = 0.03$) and verified against an interior trust-region solver (`trust-constr`).
3. **Weighted-Sum vs. $\varepsilon$-Constraint Sweeps:** Because weighted-sum scalarization cannot capture nonconvex regions of a Pareto front, we paired a 15-point weighted-sum sweep ($\lambda_P \in [0.02, 0.98]$) with a 14-point $\varepsilon$-constraint sweep maximizing $\ln(\overline{P} + 10^{-3})$ across mass budgets $M_{\text{budget}} \in [20, 900]\text{ kg}$.

---

## 5. Results & Key Findings

![Pareto Front Results: Power vs. Mass and Power vs. Cost](assets/pareto-front.png)
*Figure 2: Power vs. mass (left) and power vs. cost (right). Weighted-sum optimization jumps between two extreme designs, whereas the $\varepsilon$-constraint sweep (red curve) reveals the nonconvex transition ramp up to the $32\text{ kW}$ generator rating ceiling.*

### Weighted-Sum vs. $\varepsilon$-Constraint Behavior
* **Weighted-Sum Collapse:** Across all 15 weight combinations, the weighted-sum solver collapses onto only two extreme designs—a minimal-mass/near-zero-power design for $\lambda_P \le 0.08$, and a maximum-power design ($\overline{P} = 32\text{ kW}$) for $\lambda_P \ge 0.11$.
* **Recovering the Nonconvex Front:** Sweeping the mass budget directly via the $\varepsilon$-constraint method uncovers the intermediate Pareto ramp, where average power scales smoothly from $2.15\text{ kW}$ at $20\text{ kg}$ up to the $32.0\text{ kW}$ ceiling at $48.1\text{ kg}$.

### Pareto-Optimal Design Points ($\varepsilon$-Constraint Sweep)

| Mass Budget ($\text{kg}$) | $R_b$ ($\text{m}$) | $H_b$ ($\text{m}$) | $N$ ($\text{turns}$) | $B$ ($\text{T}$) | $g$ ($\text{mm}$) | $R_L$ ($\Omega$) | Avg. Power $\overline{P}$ ($\text{W}$) | Total Mass ($\text{kg}$) | Total Cost ($\$$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **20.0** | 0.404 | 1.667 | 189 | 1.30 | 3.00 | 5.0 | **2,145** | 20.0 | $131,045 |
| **26.8** | 0.517 | 1.667 | 189 | 1.30 | 3.00 | 5.0 | **5,715** | 26.8 | $131,057 |
| **35.9** | 0.655 | 1.667 | 189 | 1.30 | 3.00 | 5.0 | **14,761** | 35.9 | $131,072 |
| **48.1** | 0.815 | 1.668 | 281 | 1.29 | 3.30 | 10.0 | **32,000** | 48.1 | $131,096 |

### Engineering Takeaways
1. **Electrical Rating, Not Hull Strength, is the Bottleneck:** Across the entire Pareto front, hydrodynamic hoop stress remains well below structural limits. Harvestable power is strictly bounded by magnetic saturation ($B_{\max} = 1.3\text{ T}$) and peak generator voltage ratings ($V_{\text{peak}} = V_{\text{rated}}$). Adding mass beyond $48.1\text{ kg}$ yields zero additional power.
2. **Balance-of-Plant Dominates Deployable Cost:** While utility-scale deployment costs hover around $\approx \$131\text{k}$ due to fixed mooring and grid-interconnection infrastructure, a bench-scale university wave-tank prototype (~$1\text{ m}$ buoy) can be constructed for **$4,000–$7,000 USD**.

---

## 6. Reproducibility & Code Structure

The optimization framework is implemented in Python 3 using `NumPy`, `SciPy`, and `Matplotlib`:
* `wec_model.py`: Encapsulates the hydrodynamic sizing, electromagnetic generator physics, normalized objective function, and 10 inequality constraints.
* `solve_pareto.py`: Executes unit-cube variable rescaling, multi-start `SLSQP` optimization, integer-$N$ polishing, $\varepsilon$-constraint sweeps, and `trust-constr` cross-validation.