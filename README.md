Information-Based Dynamics of Targeted Digital Advertising
An extended algebraic general equilibrium framework of media-leisure and welfare effects in FMCG markets, comparing:
Traditional Model (Butters, 1978) — Untargeted advertising only (`t`).
Exogenous Digital Model (GMY, 2025) — Exogenous full consent (`q_h = q_l = 1`) and zero privacy cost.
Developed Research Model — Endogenous privacy consent (`q_h`, `q_l`), algorithmic classification feedback (`eta`), and net welfare after privacy costs.
Files
`targeted_advertising_model.py`: Full equilibrium solver, household-level Monte Carlo simulation, summary table output, and 4-panel analytical plot (`figure1_equilibrium_dynamics.png`).
Requirements
Python 3.8+
`numpy`
`scipy`
`matplotlib`
Install dependencies:
```bash
pip install numpy scipy matplotlib
```
Usage
```bash
python targeted_advertising_model.py
```
Output
Console Summary: Equilibrium consent rates (`q_h`, `q_l`, `q_bar`), platform classification precision (`eta`), true high-type share (`Pr(h|H)`), average transaction price (`P_avg`), purchase probability (`Prob`), weighted net welfare (`W_H`), and media supply (`m`) across all three regimes.
Figure 1 (`figure1_equilibrium_dynamics.png`):
(A) Equilibrium Price Dispersion $f(p)$
(B) Welfare Dynamics vs. Privacy Sensitivity ($\bar{\xi}$ Multiplier)
(C) High-Label Conversion Rate Sensitivity to Precision ($\eta$)
(D) Macro-Market Equilibrium Comparison
