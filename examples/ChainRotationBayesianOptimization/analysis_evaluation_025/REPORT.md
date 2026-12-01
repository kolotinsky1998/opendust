# Detailed analysis: evaluation 025

## Plasma and numerical parameters

- Electron temperature: **4.86842 eV**
- Quasineutral density: **1.568472e+14 m^-3**
- Electron Debye length: **1.3097 mm**
- Cylinder radius / height: **2.1155 / 8.2967 mm**
- Superions: **131072**, weight **139.592 real ions/superion**
- Final inlet Mach: **0.44147**
- Production duration: **83.0 ion plasma periods**; burn-in **16.6**

## Force objective

- Total objective: **J = 0.4650 ± 0.4885**
- Tangential component: **0.3459**, corresponding combined-residual RMS **0.832 σ**
- Normal component: **0.1191**, corresponding combined-residual RMS **0.488 σ**
- Fitted radial-field gradient: **G = (-8.6620e+06 ± 3.68e+05) V/m²**
- Moving-block bootstrap: **1000 replicates**, block length **132 samples**

## Charge statistics

- Charge range: **-26581 to -23114 e**
- Relative charge SEM range: **0.282% to 0.502%**
- Charge effective sample size: **30.6 to 70.8**
- Charge stationarity warning particles: **[7]**

## Axial field and force balance

- Stage-6 field: E0 = **2934 V/m**, α = **-2.719e+04 V/m²**, β = **-1.449e+08 V/m³**
- Active quadratic interval: **[-2.8387, 1.5290] mm**; constant endpoint values outside
- Max proposed field change after stage 6: **4.60%**
- Axial force-balance RMS residual: **5.18% of mg**
- Maximum particle axial residual: **9.85% of mg**

The transverse-force optimum is statistically good, especially after fitting the radial field. The charge means are precise (<1% SEM), but the run carries a stationarity warning and the axial-field iteration has not reached a strict 1% fixed-point criterion: the next fitted field differs by 4.60% at the worst particle. Use this evaluation as the BO optimum, while treating the final axial field as converged to several-percent rather than sub-percent accuracy.

## Files

- `particle_analysis.csv`: per-particle geometry, charges, experimental/simulated forces, uncertainties, fields, and force balance.
- `stage_convergence.csv`: all six inner stages and convergence metrics.
- Figures `01`–`10` and `13`: geometry, charge, force comparison, radial correction, axial balance, force mechanisms, convergence, plasma maps, background profiles, final axial ion-density profile, and the hypothetical Boltzmann-electron profile.
