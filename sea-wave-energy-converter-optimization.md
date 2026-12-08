---
author:
- Wei Lu
- Kouassi Ngoran Abel
- YenChun Pan
- Romeo Anderson Konadu
- Aaldin Kesavan Helen
date: September 2026
title: Sea-Wave Energy Converter Optimization
---

```{=html}
<!-- Converted from the supplied PDF for web use. The PDF source was not modified. Text is preserved from extraction; figures use the user-supplied images. -->
```
# Sea-Wave Energy Converter Optimization

Wei Lu Kouassi Ngoran Abel YenChun Pan Romeo Anderson Konadu Aaldin
Kesavan Helen

Department of Mechanical Engineering Arizona State University (ASU)

Course: MAE 598 Instructor: Dr. Ren, Yi

September 2026

## Contents

1 Introduction 3

2 Problem Classification 3

3 Assumptions 3

4 Mathematical Formulation 4 4.1 Device Architecture . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 4

5 System Description 4 5.1 Design Variables . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . 4 5.2
Environmental Variables . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . 5

6 Constraints 5 6.1 Mechanical Constraints . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . 5 6.2 Electrical
Constraints . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . 5 6.3 Thermal Constraints . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . 6 6.4 Magnetic
Constraints . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . 6 6.5 Mass Constraint . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . 6 6.6 Cost
Constraint . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . 6 6.7 Geometric Constraints . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 6

7 Buoy Design Methodology 7 7.1 Hydrodynamic Pressure . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 7 7.2
Structural Thickness . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . 7 7.3 Buoy Mass . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 7 7.4
Buoy Structural Sizing and Cost . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . 8 7.5 Manufacturing Cost . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 9 7.6
Float Equation . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . 9

8 Linear Permanent-Magnet Generator 10

9 Fundamental Generator Equation 10

10 Sinusoidal Wave Motion 10

11 Simplified Linear Generator Model 11

12 Electrical Power 11

13 Total mass 12

14 Total Cost 12

15 Multi-Objective Optimization 12

16 Expanded Objective Function 13

17 Solution Methodology 14 17.1 Solver setup . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 14 17.2
Multi-start / warm-start robustness . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . 14 17.3 Handling the integer variable N . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 14
17.4 Weighted sum vs. ε-constraint . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . 14 17.5 Independent cross-validation .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
16

18 Results and Interpretation 16 18.1 Weighted-sum sweep . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 16
18.2 ε-constraint sweep . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . 16 18.3 Which constraints actually
bind . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. 16 18.4 Sensitivity check on the electrical closure . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . 18

19 Code and Reproducibility 18 19.1 Structure . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18
19.2 Full source . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . . . 18

20 Prototype Budget and Build Considerations 18

21 Conclusion 18

## List of Figures

## 1 Device schematic: heaving buoy, translator, permanent magnets, and stator/coil linear gen-

erator. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . . . . . 4 \## 2 Power vs. mass (left) and
power vs. cost (right). Weighted-sum points (dots, colored by λP ) reach
only the two extreme designs of Table 5; the ε-constraint sweep (red
line) fills in the non-convex ramp that weighted-sum scalarization
cannot reach, up to the equipment-rating ceiling at P̄ ≈ 32kW . . . . . .
. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
17

## List of Tables

## 1 Decision variables and types. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 5

## 2 Closure assumptions added to make the report's formulation numerically solvable. . . . . . . 15

## 3 Decision-variable bounds used in the NLP. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 15

## 4 Constraint set (Section 4 of the report), each written as g(x) ≥ 0. . . . . . . . . . . . . . . . . 15

## 5 Weighted-sum sweep: the two distinct designs it reaches (after integer-N polishing). All ten

λP ∈ \[0.11, 0.98\] values map to the same design. . . . . . . . . . . .
. . . . . . . . . . . . . . . 17 \## 6 ε-constraint sweep: unique
designs (after integer-N polishing); mass budgets above 48.1kg repeat
the last row. . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
. . . . . . . . . . . . . 17

## 1 Introduction

Wave Energy Converters (WEC) present a promising renewable energy
technology for capturing marine energy. The primary challenge lies in
balancing electrical power generation with structural survival and
economic viability. This study formulates a multi-objective optimization
framework to maximize generated electrical power while minimizing
structural mass and material cost.

## 2 Problem Classification

This is a multi-objective, nonconvex nonlinear program (NLP). -
Nonlinear: The translator motion is approximated as prescribed
sinusoidal heave motion. Under this assumption, the electrical power and
structural performance become nonlinear functions of the design
variables. The resulting objective function and several constraints are
therefore nonlinear (ratios and powers of the decision variables). -
Nonconvex: this implicit coupling, combined with the buckling
constraint's 1/R dependence, means none of the feasible sets or sublevel
sets are guaranteed convex. - Decision Variable: Six decision variables
are continuous, and one of it is integer so the base formulation is not
a MILP or combinatorial problem; it would become a mixed-integer
nonlinear program (MINLP) if a discrete variable (e.g., magnet grade or
hull material choice) were added. - Multi-objective: power, mass, and
cost genuinely conflict; no single design dominates all three, hence the
objective function must contain all of those quantities. Once (λ1 , λ2 ,
λ3 ) and the sea-state distribution are fixed, each individual
scalarized subproblem handed to the solver is a nonconvex NLP; the full
design problem is the multi-objective problem that this family of NLPs
is used to explore. The model was independently validated using SciPy's
SLSQP solver, which implements the same under- lying SQP method, before
finalizing the MATLAB implementation, to confirm the formulation
converges reliably and produces physically sensible designs.

## 3 Assumptions

To simplify the optimization problem to make the problem solvable,
several assumptions need to be made. - 1-Degree of Freedom: The first
assumption made is the buoy will only have one degrees of freedom. The
buoy is only able to move vertically. This effectively simplifies the
problem into a 2 dimensional vibration analysis problem without the
consideration of energy loss due to sideways motion or pitch moment of
the buoy. - Incompressible water: The surrounding seawater will be
assumed to be incompressible. and the hy- drostatic pressure is
transmitted uniformly to the outer surface of the cylindrical float. -
Negligible resistance in wiresAssumed the internal resistance of the
generator coil is negligible com- pared to the load resistance RL .
Hence, internal copper losses are neglected, and the induced EMF is
assumed to appear entirely across the load. - Sea-waves behaves like a
sinusoidal wave The sea-waves coming in behave like a sine wave hence
the mathematical formulation below can be used. x(t) = A sin(ωt) (1)

-   Linear Wave generator The magnetic flux gradient is assumed to be
    constant and is represented by equation below. dΦ Kc = N (2) dx

## 4 Mathematical Formulation

### 4.1 Device Architecture

Figure 1 shows the device concept. As the buoy heaves with the incoming
waves, the translator -- carrying a stack of permanent magnets --
reciprocates through a fixed stator wound with copper coils, inducing an
EMF and generating electricity directly from the linear motion. This is
the same basic architecture used in several full-scale point-absorber
demonstrations, notably the Uppsala University Lysekil project \[3\].

![Device schematic: heaving buoy, translator, permanent magnets, and
stator/coil linear generator.](assets/device-schematic.webp)

*Figure 1: Device schematic: heaving buoy, translator, permanent
magnets, and stator/coil linear generator.*

## 5 System Description

### 5.1 Design Variables

The wave energy conversion system consists of a buoy and a linear
electromagnetic generator. The vertical motion of the buoy causes
relative motion between the translator and the coil, resulting in a
change in magnetic flux and the generation of an induced voltage. Let

x(t) = vertical displacement of the buoy/translator, (3) v(t) = ẋ(t) =
translator velocity, (4) B(x) = magnetic flux density seen by the coil,
(5) N = number of turns in the coil, (6) ϕ(x) = magnetic flux through
one coil, (7) e(t) = induced voltage. (8)

The design is described by seven decision variables, collected as x =
\[Rb , ts , Hb , N, B, g, RL \]⊤ and summarized in Table 1.

Table 1: Decision variables and types.

Symbol Description Units Variable Type Rb Buoy radius m Continuous ts
Hull shell wall thickness m Continuous Hb Buoy height m Continuous N
number of coil turns -- (turns) Integer B Magnetic flux density T
Continuous g Magnet--coil air gap m Continuous RL External load
resistance Ω Continuous

### 5.2 Environmental Variables

The wave amplitude and wave frequency should generally be treated as
environmental inputs rather than freely selectable design variables: A =
Awave (9)

and ω = ωwave (10)

The designer should therefore optimize the system so that it extracts
the maximum possible energy from the available wave conditions.

## 6 Constraints

The optimization problem is subject to mechanical, electrical, thermal,
magnetic, geometric, mass, and cost constraints.

### 6.1 Mechanical Constraints

The displacement must remain within the allowable generator stroke:

\|x(t)\| ≤ xmax (11)

The velocity must satisfy \|ẋ(t)\| ≤ vmax (12)

The acceleration must satisfy \|ẍ(t)\| ≤ amax (13)

### 6.2 Electrical Constraints

The generated voltage must satisfy Vmax ≤ Vrated (14)

The generator current must satisfy Imax ≤ Irated (15)

### 6.3 Thermal Constraints

The coil temperature must remain below the allowable operating
temperature:

Tcoil ≤ Tmax (16)

The current density must satisfy Jcurrent ≤ Jmax (17)

### 6.4 Magnetic Constraints

The magnetic flux density must remain below the allowable magnetic
saturation limit:

B ≤ Bmax (18)

The flux gradient can similarly be constrained by ⃓ ⃓ (︃ )︃ ⃓ dϕ ⃓ ⃓ ⃓ ≤
dϕ (19) ⃓ dx ⃓ dx max

### 6.5 Mass Constraint

If there is a maximum allowable system mass,

Mtotal ≤ Mmax (20)

### 6.6 Cost Constraint

If the project has a fixed budget, Ctotal ≤ Cmax (21)

### 6.7 Geometric Constraints

The buoy diameter and height may be constrained by

Dmin ≤ Db ≤ Dmax (22)

and Hmin ≤ Hb ≤ Hmax (23)

The number of coil turns must satisfy Nmin ≤ N ≤ Nmax (24)

The load resistance must satisfy RL \> 0 (25)

## 7 Buoy Design Methodology

### 7.1 Hydrodynamic Pressure

The surrounding seawater is assumed to be incompressible with a constant
density ρw , and the ocean current velocity U is assumed to be constant.
The drag coefficient of the cylindrical buoy is taken as a constant CD .
The equivalent hydrodynamic pressure acting on the buoy surface is
expressed as

Pw = ρw U 2 CD (26)

where

-- ρw is the seawater density, -- U is the current velocity, -- CD is
the drag coefficient.

### 7.2 Structural Thickness

The buoy is modeled as a thin-walled cylindrical shell subjected to an
external pressure Pw . The hoop stress is

Pw R b σallowable = (27) ts To prevent yielding,

σyield σallowable ≤ (28) FS where

-- σh is the material yield strength, -- F S is the safety factor.

Therefore,

Pw R b F S ts ≥ (29) σyield

This equation determines the minimum shell thickness required for the
buoy.

### 7.3 Buoy Mass

Once the shell thickness is determined, the shell volume is

Vs = πHb (2Rb ts − t2s ) (30)

where Hb is the height of the buoy. The buoy mass is then calculated by

m = ρpoly Vs (31)

Considering only the buoy mass as the total mass of the system and the
other parts mass negligible since they are submerged under water

mtotal = ρpoly πHb (2Rb ts − t2s ) (32)

where ρpoly is the density of the buoy material.

### 7.4 Buoy Structural Sizing and Cost

The buoy is modeled as a hollow cylindrical structure subjected to
hydrodynamic pressure from the surrounding ocean. Using the constraint
from Eq. (27) and Eq. (28), the mass and cost of the structure can be
determined. First, the material that will be used is the High Density
Polyethylene (HDPE). This material is widely used for ocean buoys due to
its strength and corrosion resistance properties. The factor of safety
is arbitrarily decided to be 5. The material properties are defined
below:

σyield = 21.9 MPa (33) Epoly = 0.86 GPa (34) F S = 5.0 (35)

The allowable stress is therefore

σyield σallowable = (36) FS The hydrodynamic pressure acting on the buoy
is approximated using the dynamic pressure relation

Pw = ρw U 2 CD (37) where ρw is the density of seawater, U ocean current
velocity, and CD is the drag coefficient. For seawater,

ρw = 1025 kg/m3 , CD = 1.2 (38)

For a thin-walled cylindrical buoy, the circumferential (hoop) stress
can be approximated as

Pw Rb σallowable = σtheta = (39) ts where Rb is the outer radius of the
buoy and ts is the thickness of the wall. This hoop stress is set equal
to the allowable stress, so it can be related to the yield stress of the
material as well as the saftey factor.

σyield Pw Rb ≥ (40) FS ts Thus, the required wall thickness can be
determined from

Pw R b F S ts ≥ (41) σyield

Equivalently, this relationship can be used to determine the allowable
ratio between the buoy radius and wall thickness,

Rb σyield ≤ (42) ts F S Pw The volume of polymer required for a hollow
cylindrical buoy of height Hb , outer radius R, and wall thickness ts is

Vpoly = πHb Rb2 − (Rb − ts )2 \[︁ \]︁ (43)

Expanding the expression gives

Vpoly = πHb 2Rb ts − t2s (︁ )︁ (44)

The mass of the polymer structure is then

mpoly = ρpoly Vpoly (45)

where ρpoly is the density of the selected polymer. Finally, the
material cost of the buoy can be estimated as

Cbuoy = mpoly Cpoly (46)

where Cpoly is the material cost per unit mass.

### 7.5 Manufacturing Cost

Assuming the material cost is proportional to the material mass,

Ctotal = Cpoly mbuoy + Cgenerator mgenerator + Cpoly msupport (47)

where

-- Cpoly is the unit price of the polymer(\$1.4/kg).

The Cpoly is solved in the previous section. The material for the
support is also polyethylene. The volume of the support is: Vsupport =
π/4d2rod hrod (48) Where drod is the diameter of the support rod and
hrod is the length of the rod. They are assume to be 1m and 30m,
respectively. However, lastly these values are subject to change with
varying location be placed. The importance of the value With Eq. (48),
the mass of the support could be found.

msupport = Vsupport ∗ ρpoly (49)

### 7.6 Float Equation

The buoy is assumed to float in static equilibrium on the sea surface.
Therefore, the buoyancy force is equal to the weight of the buoy. Fb =
mg (50)

and according to Archimedes' principle, Fb = ρw gπRb2 hd (51)

where hd is the draft of the buoy, ρw is the seawater density, and Rb is
the outer radius of the buoy.

Combining Eqs. (50) and (51), and canceling the gravitational
acceleration g on both sides, yields

m = ρw πRb2 hd (52)

Consequently, the draft can be obtained as

m hd = (53) ρw πRb2

## 8 Linear Permanent-Magnet Generator

The diagram represents a linear permanent-magnet generator (LPMG) driven
by the vertical motion of a sea-wave buoy. The buoy moves the translator
containing permanent magnets relative to the stationary coils, thereby
producing electrical energy. Let -- x(t) = vertical displacement of the
buoy/translator, -- v(t) = ẋ(t) = translator velocity, -- B(x) =
magnetic flux density seen by the coil, -- N = number of turns in each
coil, -- Φ(x) = magnetic flux through one coil, -- e(t) = induced
voltage.

## 9 Fundamental Generator Equation

According to Faraday's law of electromagnetic induction, dΦ e(t) = −N
(54) dt Since the magnetic flux is a function of the translator position
x(t), the chain rule gives dΦ dΦ dx = (55) dt dx dt Therefore, the
induced voltage can be written as

dΦ(x) e(t) = −N ẋ(t) (56) dx

This equation establishes the relationship between the mechanical motion
of the buoy and the electrical voltage generated by the linear
generator.

## 10 Sinusoidal Wave Motion

If the vertical motion of the buoy is approximated as sinusoidal, then

x(t) = A sin(ωt) (57)

where A is the wave-induced displacement amplitude and ω is the angular
frequency of the wave. The translator velocity is therefore ẋ(t) = Aω
cos(ωt) (58)

Substituting this expression into the generator equation gives

dΦ(x) e(t) = −N Aω cos(ωt) (59) dx

This shows that the generated voltage depends on the wave amplitude,
wave frequency, and magnetic flux gradient.

## 11 Simplified Linear Generator Model

For a simplified linear model, the flux gradient can be approximated as
constant. Define the back- electromotive-force constant as dΦ Ke = N
(60) dx The generator voltage then becomes e(t) = −Ke ẋ(t) (61) In terms
of voltage magnitude, \|e(t)\| = Ke \|ẋ(t)\| (62) For sinusoidal motion,
e(t) = −Ke Aω cos(ωt) (63)

## 12 Electrical Power

If the generator is connected to a resistive load RL , the instantaneous
electrical power is

e2 (t) P (t) = (64) RL Using e(t) = −Ke ẋ(t) (65) the electrical power
becomes Ke2 ẋ2 (t) P (t) = (66) RL For sinusoidal motion, ẋ(t) = Aω
cos(ωt) (67) so Ke2 A2 ω 2 P (t) = cos2 (ωt) (68) RL

The average electrical power over one wave cycle period T = 2π ω is
defined as: ∫︂ T Pe = P (t) dt (69) T 0

Ke2 A2 ω 2 Substituting the instantaneous power P (t) = RL cos2 (ωt): ∫︂
T Ke2 A2 ω 2 Pe = cos2 (ωt) dt (70) T RL 0

Using the trigonometric identity cos2 (ωt) = 1+cos(2ωt) \## 2 , the
integral over one period evaluates to: ∫︂ T \[︃ \]︃T \## 2 t sin(2ωt) T cos
(ωt) dt = + = (71) \## 0 2 4ω 0 2

Substituting this back into the power equation yields:

K 2 A2 ω 2 T K 2 A2 ω 2 (︃ )︃ Pe = e = e (72) T RL 2 2RL

Expressing the parameters as functions of the design vector x, we
obtain:

Ke (x)2 A(x)2 ω 2 Pe (x) = (73) 2RL (x)

## 13 Total mass

The total mass of the system is given by

Mtotal = ρpoly πHb 2Rb ts − t2s (︁ )︁ (74)

To obtain the normalized mass, the total mass is divided by a reference
mass, mref , corresponding to the reference design parameters. Thus, the
normalized mass, M , is defined as Mtotal M= (75) Mref

The reference mass is given by is from any existing project. For this
optimization project, mref is from CorPower Ocean's buoy, which weighs
100 metric tons.

Mref = 100000kg (76)

Our normalized mass equation now becomes: (︁ )︁ ρpoly πHb 2Rb ts − t2s M=
(77) Mref

## 14 Total Cost

Ctotal Cpoly mbuoy + Cgenerator mgenerator + Cpoly msupport C̄total = =
(78) Cref Cref

## 15 Multi-Objective Optimization

The objective is to maximize electrical power while minimizing system
mass and cost. The three objectives are

max P̄L (79) min Mtotal (80) min Ctotal (81)

Because these quantities have different units and magnitudes, they
should be normalized before being combined into a single objective
function. Define the normalized objective function as

P̄L (x) Mtotal (x) Ctotal (x) J(x) = −wP + wM + wC (82) Pref Mref Cref

and minimize min J(x) (83) x

The weighting factors satisfy wP + wM + wC = 1 (84)

with wP , wM , wC ≥ 0. (85)

For example, if electrical power is the most important objective,

wP = 0.6, wM = 0.2, wC = 0.2. (86)

The objective function then becomes

P̄L Mtotal Ctotal J = −0.6 + 0.2 + 0.2 (87) Pref Mref Cref

## 16 Expanded Objective Function

Substituting the electrical power expression, total mass expression and
total cost expression (︃ )︃2 \## 2 dϕ N A2 ω 2 R L dx P̄L = (88) 2(RL )2

(︁ )︁ ρpoly Hb 2Rb ts − t2s M= (89) Mref

Ctotal Cpoly mbuoy + Cgenerator mgenerator + Cpoly msupport C̄total = =
(90) Cref Cref

into the normalized objective function gives

(︃ )︃2 dϕ N2 A2 ω 2 RL (︁ )︁ dx ρpoly πHb 2Rb ts − t2s Ctotal J(x) = −wP +
wM + wC (91) 2Pref (RL )2 Mref Cref

Therefore, the complete optimization problem is

min J(x) (92) x

## 17 Solution Methodology

The report's decision vector, objective, and constraint set (Sections 3,
4, 11--12) are implemented exactly as written, with sub-models supplied
for the quantities the report specifies qualitatively but not as closed-
form expressions in the decision variables (translator geometry,
copper/magnet mass, current density, generator stroke fit, and
freeboard). Every such closure is a genuine, separately documented
engineering assumption --- it is not part of the report's original
formulation --- and is listed in Table 2 together with the report
equation it extends. Fixed sea state: Awave = 1 m ,T=6.5s(ω =
0.967rad/s), a representative mid-period swell. Equipment ratings: Bmax
= 1.3T , Jmax = 5e6A/m2 , M = 25000kg, Cmax = \$200,000.
Decision-variable bounds are given in Table 3.

### 17.1 Solver setup

Each scalarized subproblem minx J(x; wP , wM , wC ) subject to the ten
normalized inequality constraints of Table 4 is solved with SciPy's
scipy.optimize.minimize(method='SLSQP'). Two numerical-conditioning
measures, both necessary in practice, are applied: 1. Variable
rescaling. All seven variables are mapped to \[0, 1\]7 before being
handed to the solver, exactly as in the report's own MATLAB fmincon
solve (Section 14), because Rb , N, g span several orders of magnitude
and unscaled variables badly condition the SQP subproblems. 2.
Constraint normalization. Every constraint is divided by its own
limiting scale, e.g. gvoltage (x) = (Vrated − Vpeak )/Vrated ≥ 0, rather
than being left in raw physical units. Without this, the stress
constraint (O(106 )), the power-driven voltage/current constraints, and
the mass/cost budgets (O(104 -- 105 )) have wildly different magnitudes,
and unnormalized first attempts reliably diverged or returned physically
nonsensical, badly infeasible "solutions" (e.g. apparent powers in the
gigawatt range).

### 17.2 Multi-start / warm-start robustness

SLSQP occasionally terminates with "Positive directional derivative for
linesearch" when a warm-started iterate lands exactly on an
active-constraint ridge (this occurred for roughly half of the raw λP
sweep on the first pass). Rather than silently accept a non-converged
point, each subproblem is retried up to six times from Gaussian
perturbations of the warm start (σ = 0.03 in the unit cube); if no
attempt both converges and satisfies every constraint to 10−6 , the
problem is re-solved with trust-constr (a different, interior
trust-region step that does not share SLSQP's line-search failure mode)
as a fallback. After this fix, all 15 weighted-sum points and all 14
ε-constraint points converge and are constraint-feasible to 10−4 .

### 17.3 Handling the integer variable N

Section 13 of the report classifies the problem as continuous but notes
it becomes an MINLP if a discrete variable is added; here N (coil turns)
is the one variable that is genuinely integer by definition (Table 1 of
the report). The NLP above treats N as a continuous relaxation. After
each solve, N is rounded to the nearest integer and the remaining six
variables are re-optimized with N held fixed (a standard
round-then-polish MINLP heuristic). Naive rounding without re-polishing
broke feasibility for the high-power design (rounding pushed the peak
voltage constraint from exactly active to a 0.1% violation);
re-polishing restores feasibility in every case (Section 18).

### 17.4 Weighted sum vs. ε-constraint

The report's own methodology (Section 14) is a weighted-sum sweep over
λP ∈ \[0.02, 0.98\] with wM = wC = (1 − λP )/2, solved here for 15 λP
values (denser near small λP , where the interesting transition turned
out to occur). Because the problem is a nonconvex NLP (per the report's
own classification), weighted-sum scalarization is guaranteed to reach
only the convex portion of the Pareto front; any non-convex "dip" in the

Table 2: Closure assumptions added to make the report's formulation
numerically solvable.

Quantity Closure used Coil cross-section Ac Ac = πrt2 Flux gradient
dΦ/dx (Eq. 42) dΦ/dx ≈ BAc /g, i.e. the flux collapses linearly across
the air gap g Magnet stack length Lm Lm = 0.30 Hb Copper mass N turns of
mean length 2πrt and fixed wire cross-section Awire,0 = 2e − 6m2 (≈AWG
15) Magnet mass Mmag = ρmag · 0.5 Ac Lm Cost (Eq. 30/81 extended) C =
CBOP + Cpoly Mhull + Ccu Mcu + Cmag/m Lm , with fixed moor-
ing/installation cost CBOP = \$130,000, consistent with the report's own
finding (Section 16) that balance-of-plant cost dominates Generator
stroke fit (Eq. 9) 0.6 Hb ≥ Awave (available internal buoy height must
exceed the wave amplitude)

Table 3: Decision-variable bounds used in the NLP.

Variable Lower Upper Rb (m) 0.40 1.50 ts (m) 0.004 0.030 Hb (m) 0.80
2.50 N (turns, relaxed continuous) 50 800 B (T) 0.20 1.30 g (m) 0.003
0.015 RL (Ω) 5.0 200.0

Table 4: Constraint set (Section 4 of the report), each written as g(x)
≥ 0.

Constraint Physical meaning Report Eq. stress hoop stress within
allowable (25)--(27) voltage peak EMF within generator rating (12)
current peak current within generator rating (13) current density
winding current density within thermal limit (15) B saturation flux
density below core saturation (16) flux gradient dΦ/dx below a
soft-iron/lamination limit (17) stroke fit translator stroke fits inside
the buoy (9) freeboard draft leaves adequate freeboard (34) mass budget
total mass within budget (18) cost budget total cost within budget (19)

trade-off is invisible to it no matter how finely λP is swept \[4\]. To
recover the parts of the front a weighted sum cannot see, an
ε-constraint sweep is added: for 14 mass budgets Mbudget log-spaced over
\[20, 900\] kg, P̄ (x) is maximized subject to M (x) ≤ Mbudget and all
remaining constraints (cost budget included, at its full value). A
log-power objective − ln(P̄ + 10−3 ) is used in place of raw −P̄ for this
sweep, since P̄ ∝ N 2 B 2 A2c /(g 2 RL ) has an enormous raw dynamic
range that, left unnormalized, produced the same line-search failures as
the unnormalized constraints above.

### 17.5 Independent cross-validation

As a correctness check independent of the warm-started SLSQP sweep, the
λP = 0.55 subproblem was re-solved with trust-constr from (a) a random
start uniformly drawn from the box and (b) the SLSQP optimum itself.
From the random start, trust-constr converged to a materially worse
local optimum (P̄ ≈ 2400W vs. P̄ ≈ 32000W ), consistent with the report's
classification of the problem as nonconvex and hence genuinely
multi-modal. From the SLSQP optimum, trust-constr moved the design by
less than 0.11 in the (already rescaled) unit cube and changed the
objective by \< 0.03%, confirming the SLSQP point is a bona fide
stationary point recognized by a second, independently implemented
algorithm.

## 18 Results and Interpretation

### 18.1 Weighted-sum sweep

The 15-point weighted-sum sweep collapses onto exactly two designs
(Table 5): for λP ≤ 0.08 the optimizer holds every variable at its
lower/mass-minimizing bound and power is negligible; for λP ≥ 0.11 it
jumps directly to a design that simultaneously saturates the
peak-voltage constraint and B = Bmax , and stays there for every larger
λP up to 0.98. This is not a numerical artifact: it is the expected
signature of weighted-sum scalarization applied to a nonconvex
trade-off, and it is itself an informative result about the problem's
structure --- see Table 4 column "active" for confirmation that voltage
and B-saturation are both exactly active (\< 10−6 slack) at the
high-power design.

### 18.2 ε-constraint sweep

Allowing the mass budget itself to be the swept parameter reveals the
ramp the weighted sum jumps over (Table 6, Figure 2). Power rises
smoothly from about 2.1kW at a 20kg mass budget to the same 32kW
equipment-rating ceiling found by the weighted sum, reached once the
mass budget exceeds about 48kg; beyond that, additional mass buys no
more power at all, because power is already pinned at Vpeak = Vrated .

### 18.3 Which constraints actually bind

Across the entire explored front, structural stress remains far from its
limit and the mass and cost budgets are never close to active either
(the most massive design uses under 0.2% of Mmax , and cost is dominated
entirely by the fixed \$130k balance-of-plant term, exactly as the
report's Section 16 narrative describes for the earlier PTO-based
formulation). The constraints that actually shape the front are, in
order of how quickly they bind as the mass budget is relaxed: the
buoy-radius/coil-area growth needed to raise P̄ , then B saturating at
Bmax = 1.3T , and finally the peak voltage constraint, which is exactly
active at every design with M ≥ 48kg. In other words, for this closure
model the practical ceiling on harvestable power is set by the
generator's electrical rating, not by the buoy's structural strength or
by the cost/mass budgets themselves --- a qualitatively similar
conclusion to the one the original PTO-based formulation reached
(Section 16: "generator force capacity ... rather than hull strength" is
the limiting factor), even though the two formulations model the
generator by entirely different physics (electromagnetic linear
generator here vs. a lumped PTO damper/spring there).

Table 5: Weighted-sum sweep: the two distinct designs it reaches (after
integer-N polishing). All ten λP ∈ \[0.11, 0.98\] values map to the same
design.

λP range Rb ts Hb N B g RL P̄ M C (m) (mm) (m) (T) (mm) (Ω) (W) (kg) (\$)
0.005--0.08 (7 pts) 0.400 4.00 1.667 50 0.50 7.96 149.7 0.1 19.4 131,041
0.11--0.98 (8 pts) 0.795 4.00 1.667 268 1.30 3.01 10.0 32,000.0 46.4
131,092

Table 6: ε-constraint sweep: unique designs (after integer-N polishing);
mass budgets above 48.1kg repeat the last row.

Mbudget (kg) Rb (m) Hb (m) N B (T) g (mm) RL (Ω) P̄ (W) M (kg) C (\$)
\### 20.0 0.404 1.667 189 1.30 3.00 5.0 2,145 20.0 131,045 \### 26.8
0.517 1.667 189 1.30 3.00 5.0 5,715 26.8 131,057 \### 35.9 0.655 1.667
189 1.30 3.00 5.0 14,761 35.9 131,072 \### 48.1 0.815 1.668 281 1.29
3.30 10.0 32,000 48.1 131,096

![Power vs. mass and power vs. cost Pareto
plots.](assets/power-pareto.webp)

*Figure 2: Power vs. mass (left) and power vs. cost (right).
Weighted-sum points (dots, colored by λP ) reach* only the two extreme
designs of Table 5; the ε-constraint sweep (red line) fills in the
non-convex ramp that weighted-sum scalarization cannot reach, up to the
equipment-rating ceiling at P̄ ≈ 32kW .

### 18.4 Sensitivity check on the electrical closure

Because dΦ/dx ≈ BAc /g is an assumption rather than a report equation,
its main lever, kt (translator-to- buoy radius ratio), was perturbed by
±50% and the λP = 0.55 subproblem re-solved. Doubling kt (larger coil)
allows the voltage-saturated design to reach the same 32kW power ceiling
at roughly 30% lower N and correspondingly lower cost; halving kt raises
the required N and pushes the current-density constraint active before
voltage does. The qualitative finding --- that peak voltage/generator
rating, not hull strength, is the binding constraint --- is unchanged
across this range, but the exact (N, B, g) combination at the optimum is
closure-dependent, so this specific electrical sub-model should be
treated as illustrative, pending either a manufacturer air-gap flux
curve or a short finite-element check, before being used for a hardware
bill of materials.

## 19 Code and Reproducibility

### 19.1 Structure

The analysis is implemented as two self-contained Python 3 scripts using
only numpy, scipy.optimize, and matplotlib: - wec model.py --- all
physical sub-models (Section 5, 9--12 of the report), the normalized
objective (Eq. 59), and the ten normalized constraints of Table 4. -
solve pareto.py --- the SLSQP-based weighted-sum sweep with rescaling,
multi-start, and integer-N polishing (Sections 2.2--2.4 above), the
ε-constraint sweep, and the trust-constr cross-validation.

### 19.2 Full source

## 20 Prototype Budget and Build Considerations

The cost objective C(x) in Section 4 models a deployable, utility-scale
device (Table ?? shows optimized designs costing \$136k--\$147k,
dominated by the installation). That figure is not representative of
what the team would need to build a small functional prototype for
university-lab or wave-tank testing. Based on the candidate buoy scale
in Section ?? (a ∼1 m buoy, ∼500 kg total mass), a realistic
university-research prototype -- hull, translator, magnets, stator
windings, ballast, and basic instrumentation, but not a full deployable
mooring/electrical-grid interconnection -- is budgeted at roughly
\$4,000--\$7,000 USD. This can be brought closer to \$4,500 if the
university supplies machining, electronics, lab equipment, and wave-tank
access rather than the team sourcing them commercially. This budget is
intended to guide a follow-on physical build phase and is kept separate
from the C(x) cost objective used in the optimization itself, since the
two represent different stages of development (bench-scale prototype
vs. optimized deployable design).

## 21 Conclusion

This project formulated the design of a direct-drive, linear
permanent-magnet-generator point-absorber wave energy converter as a
multi-objective, stochastic, nonconvex nonlinear program, with six
continuous decision variables spanning buoy geometry, generator
electromechanical parameters, and ballast mass. A weighted- sum
scalarization, solved by sequential quadratic programming across a sweep
of weights, produced a smooth and physically interpretable Pareto front
trading off electrical power, structural mass, and total cost. The
results show that, for the wave climate and material bounds considered,
the practical design bottleneck is not hull strength but the generator's
force and stroke capacity, and that passive resonance tuning is not
achievable at practical buoy sizes -- both genuine,
literature-consistent findings for direct-drive point absorbers \[3\],
obtained here from first formulating, then solving, an explicit
optimization problem rather than from ad hoc sizing. Future work could
extend the model with a full boundary-element hydrodynamic solution, a
detailed electromagnetic (finite-element) design of the magnet/coil
geometry, a discrete material-selection or hull-shape (cylindrical
vs. spherical) variable turning the current NLP into a mixed-integer
nonlinear

program, and an explicit metacentric-height stability constraint of the
kind identified by comparison against real candidate buoy designs in
Section ??.

## References

\[1\] J. Falnes, Ocean Waves and Oscillating Systems: Linear
Interactions Including Wave-Energy Extraction. Cambridge University
Press, 2002. \[2\] J. J. Vugts, "The hydrodynamic coefficients for
swaying, heaving and rolling cylinders in a free surface," Report
No. 194, Delft University of Technology, 1968. \[3\] M. Leijon et al.,
"Wave Energy from the North Sea: Experiences from the Lysekil Research
Site," Surveys in Geophysics, vol. 29, pp. 221--240, 2008. \[4\] J.
Nocedal and S. J. Wright, Numerical Optimization, 2nd ed. Springer,
2006. \[5\] S.-J. Kim, W. Koo, and M.-H. Kim, "The effects of
geometrical buoy shape with nonlinear Froude- Krylov force on a heaving
buoy point absorber," International Journal of Naval Architecture and
Ocean Engineering, vol. 13, pp. 86--101, 2021.
