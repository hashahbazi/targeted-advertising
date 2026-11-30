"""
Information-Based Dynamics of Targeted Digital Advertising:
An Extended Algebraic Framework of Media-Leisure and Welfare Effects in FMCG Markets

Complete Python implementation for:
1. Baseline Traditional Model (Butters, 1978)
2. Exogenous Digital Model (GMY, 2025: q_h = q_l = 1, zero privacy cost)
3. Developed Research Model (Endogenous Privacy Consent & Algorithmic Feedback)
4. Household-level Monte Carlo Simulation
5. Summary Tables & Figure 1 (4-panel analytical chart)
"""

import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt


# ==============================================================================
# 1. Model Parameters & Calibration (Section 4.1)
# ==============================================================================
def get_default_params():
    return {
        # Demographics & Wages
        "s_h": 0.4,
        "s_l": 0.6,
        "pi_h": 2.0,
        "pi_l": 1.0,
        "w_h": 0.5,
        "w_l": 0.2,

        # Preferences (Eq. 1)
        "theta": 0.30,
        "delta": 0.45,
        "C_0": 0.25,
        "kappa": 0.50,
        "rho": -0.50,

        # Production & Advertising Costs (Eq. 2, 11)
        "gamma": 0.50,       # Marginal production cost
        "alpha": 2.0,        # Scale convexity
        "F_t": 0.05,         # Fixed cost: traditional
        "phi_t": 0.08,       # Scale cost: traditional
        "F_d": 0.03,         # Fixed cost: digital (H, L, U)
        "phi_H": 0.04,
        "phi_L": 0.04,
        "phi_U": 0.05,

        # Privacy Cost Upper Bounds: Uniform[0, xi_bar_i]
        "xi_bar_h": 0.80,
        "xi_bar_l": 0.40,

        # Platform Classification Precision (Eq. 5)
        "eta_bar": 0.85,
        "beta": 1.224,

        # Media Supply (Eq. 14)
        "m_0": 0.80,
        "nu_t": 0.15,
        "nu_H": 0.18,
        "nu_L": 0.18,
        "nu_U": 0.12,

        # Price Grid
        "p_min": 0.52,
        "p_max": 1.80,
        "J": 65,
    }


# ==============================================================================
# 2. Core Algebraic Functions
# ==============================================================================
def classification_precision(q_bar, p):
    """Eq. (5): Platform classification precision eta(q_bar)."""
    return 0.5 + (p["eta_bar"] - 0.5) * (1.0 - np.exp(-p["beta"] * q_bar))


def true_share_h_in_H(q_h, q_l, eta, p):
    """Eq. (7): Pr(h | H) = s_h * q_h * eta / (s_h * q_h * eta + s_l * q_l * (1 - eta))."""
    num = p["s_h"] * q_h * eta
    den = num + p["s_l"] * q_l * (1.0 - eta)
    return num / den if den > 1e-12 else 0.0


def optimal_scale_and_margin(F_k, phi_k, alpha):
    """Eq. (3) & (11): a_k^* and required expected profit margin K_k."""
    a_star = (F_k / ((alpha - 1.0) * phi_k)) ** (1.0 / alpha)
    K_k = alpha * phi_k * (a_star ** (alpha - 1.0))
    return a_star, K_k


def household_utility_and_wtp(Lambda_g, p_grid, i_type, m, p):
    """
    Solves the household's problem (Eq. 1 & 9) given offer arrival rates Lambda_g(p)
    on the price grid. Returns (V_g, C_g, p_wtp, y_g, l_g).
    """
    pi_i = p["pi_h"] if i_type == "h" else p["pi_l"]
    w_i = p["w_h"] if i_type == "h" else p["w_l"]
    theta, delta, C_0 = p["theta"], p["delta"], p["C_0"]
    kappa, rho = p["kappa"], p["rho"]
    w_m = 1.0 - theta - delta

    # G_g(p) = 1 - exp(-Lambda_g(p)) (Eq. 8)
    G_g = 1.0 - np.exp(-Lambda_g)
    dG = np.diff(np.concatenate(([0.0], G_g)))
    E_cum = np.cumsum(p_grid * dG)

    def solve_for_C_idx(j):
        C_val = G_g[j]
        E_val = E_cum[j]

        def l_foc(l):
            y = w_i + pi_i * (1.0 - l) - E_val
            if y <= 1e-8:
                return 1e6
            lhs = (
                w_m
                * kappa
                * (l ** (rho - 1.0))
                / (kappa * (l ** rho) + (1.0 - kappa) * (m ** rho))
            )
            rhs = delta * pi_i / y
            return lhs - rhs

        try:
            l_opt = brentq(l_foc, 0.01, 0.99, maxiter=50)
        except ValueError:
            l_opt = 0.5
        y_opt = max(1e-6, w_i + pi_i * (1.0 - l_opt) - E_val)
        wtp = theta * y_opt / (delta * (C_0 + C_val))
        return C_val, y_opt, l_opt, wtp

    best_res = solve_for_C_idx(0)
    for j in range(len(p_grid)):
        C_val, y_opt, l_opt, wtp = solve_for_C_idx(j)
        if p_grid[j] <= wtp:
            best_res = (C_val, y_opt, l_opt, wtp)
        else:
            break

    C_g, y_g, l_g, p_wtp = best_res
    V_g = (
        theta * np.log(C_0 + C_g)
        + delta * np.log(y_g)
        + (w_m / rho) * np.log(kappa * (l_g ** rho) + (1.0 - kappa) * (m ** rho))
    )
    return V_g, C_g, p_wtp, y_g, l_g


# ==============================================================================
# 3. Complementarity Equilibrium Solver (Eq. 15 & 16)
# ==============================================================================
def solve_channel_equilibrium(
    active_channels, q_h, q_l, eta, p, max_iter=300, tol=1e-5
):
    """
    Solves the complementarity problem:
        0 <= n_{kj}  _|_  K_k - (p_j - gamma) * S_k(p_j) >= 0
    using damped multiplicative updates.
    """
    p_grid = np.linspace(p["p_min"], p["p_max"], p["J"])
    J = len(p_grid)
    gamma = p["gamma"]

    # Demographic-label states g = (i, b), b in {H, L, U}
    states = [
        ("h", "H", p["s_h"] * q_h * eta),
        ("h", "L", p["s_h"] * q_h * (1.0 - eta)),
        ("h", "U", p["s_h"] * (1.0 - q_h)),
        ("l", "H", p["s_l"] * q_l * (1.0 - eta)),
        ("l", "L", p["s_l"] * q_l * eta),
        ("l", "U", p["s_l"] * (1.0 - q_l)),
    ]
    states = [s for s in states if s[2] > 1e-12]

    chan_params = {
        "t": optimal_scale_and_margin(p["F_t"], p["phi_t"], p["alpha"]),
        "H": optimal_scale_and_margin(p["F_d"], p["phi_H"], p["alpha"]),
        "L": optimal_scale_and_margin(p["F_d"], p["phi_L"], p["alpha"]),
        "U": optimal_scale_and_margin(p["F_d"], p["phi_U"], p["alpha"]),
    }

    n = {k: np.full(J, 0.05) for k in active_channels}
    m = p["m_0"] + 0.5

    for it in range(max_iter):
        # 1. Media supply m (Eq. 14)
        N_k = {k: np.sum(n[k]) for k in active_channels}
        m_new = p["m_0"] + sum(p[f"nu_{k}"] * N_k[k] for k in active_channels)
        m = 0.5 * m + 0.5 * m_new

        # 2. Arrival rates lambda_{gj} and cumulative Lambda_{g,j}
        M_b = {
            b: sum(mu for (_, bl, mu) in states if bl == b)
            for b in ("H", "L", "U")
        }

        lam_g, Lam_g = {}, {}
        V_g_dict, C_g_dict, p_wtp_dict = {}, {}, {}

        for (i_type, b_label, mu_g) in states:
            lam = np.zeros(J)
            for k in active_channels:
                a_k, _ = chan_params[k]
                if k == "t":
                    ratio = 1.0
                elif k == b_label and M_b[b_label] > 1e-12:
                    ratio = 1.0 / M_b[b_label]
                else:
                    ratio = 0.0
                lam += n[k] * a_k * ratio

            lam_g[(i_type, b_label)] = lam
            Lam_g[(i_type, b_label)] = np.cumsum(lam)

            V_g, C_g, p_wtp, _, _ = household_utility_and_wtp(
                Lam_g[(i_type, b_label)], p_grid, i_type, m, p
            )
            V_g_dict[(i_type, b_label)] = V_g
            C_g_dict[(i_type, b_label)] = C_g
            p_wtp_dict[(i_type, b_label)] = p_wtp

        # 3. Sales probability S_k(p_j) (Eq. 10 & 16)
        max_diff = 0.0
        for k in active_channels:
            _, K_k = chan_params[k]
            S_k = np.zeros(J)
            for (i_type, b_label, mu_g) in states:
                if k == "t":
                    omega_gk = mu_g
                elif k == b_label and M_b[b_label] > 1e-12:
                    omega_gk = mu_g / M_b[b_label]
                else:
                    continue

                lam = lam_g[(i_type, b_label)]
                Lam_prev = np.concatenate(([0.0], Lam_g[(i_type, b_label)][:-1]))
                tie_factor = np.where(
                    lam > 1e-8, (1.0 - np.exp(-lam)) / np.maximum(lam, 1e-8), 1.0
                )
                accept = (p_grid <= p_wtp_dict[(i_type, b_label)]).astype(float)
                S_k += omega_gk * accept * np.exp(-Lam_prev) * tie_factor

            profit_k = (p_grid - gamma) * S_k
            ratio = np.where(K_k > 0, profit_k / K_k, 0.0)
            n_new = n[k] * (ratio ** 0.35)
            n_new = np.where(n_new < 1e-6, 0.0, n_new)
            max_diff = max(max_diff, np.max(np.abs(n_new - n[k])))
            n[k] = n_new

        if max_diff < tol and it > 20:
            break

    return {
        "p_grid": p_grid,
        "n": n,
        "N_k": {k: np.sum(n[k]) for k in active_channels},
        "m": m,
        "states": states,
        "V_g": V_g_dict,
        "C_g": C_g_dict,
        "p_wtp": p_wtp_dict,
        "lam_g": lam_g,
        "Lam_g": Lam_g,
        "chan_params": chan_params,
    }


# ==============================================================================
# 4. Full Equilibrium Wrappers for the Three Regimes
# ==============================================================================
def solve_traditional_model(p):
    """Regime 1: Baseline Traditional Model (only channel 't' active)."""
    res = solve_channel_equilibrium(["t"], q_h=0.0, q_l=0.0, eta=0.5, p=p)
    res.update({
        "q_h": 0.0,
        "q_l": 0.0,
        "q_bar": 0.0,
        "eta": np.nan,
        "W_H": p["s_h"] * res["V_g"][("h", "U")] + p["s_l"] * res["V_g"][("l", "U")],
        "privacy_cost_h": 0.0,
        "privacy_cost_l": 0.0,
    })
    return res


def solve_gmy_model(p):
    """Regime 2: Exogenous Digital Model (GMY: q_h = q_l = 1, eta = 0.85, xi = 0)."""
    res = solve_channel_equilibrium(["t", "H", "L"], q_h=1.0, q_l=1.0, eta=p["eta_bar"], p=p)
    V_h = p["eta_bar"] * res["V_g"][("h", "H")] + (1.0 - p["eta_bar"]) * res["V_g"][("h", "L")]
    V_l = (1.0 - p["eta_bar"]) * res["V_g"][("l", "H")] + p["eta_bar"] * res["V_g"][("l", "L")]
    res.update({
        "q_h": 1.0,
        "q_l": 1.0,
        "q_bar": 1.0,
        "eta": p["eta_bar"],
        "W_H": p["s_h"] * V_h + p["s_l"] * V_l,
        "privacy_cost_h": 0.0,
        "privacy_cost_l": 0.0,
    })
    return res


def solve_developed_model(p, max_outer=40, tol=1e-4):
    """Regime 3: Developed Research Model (Endogenous Consent + Algorithmic Feedback)."""
    q_h, q_l = 0.5, 0.5
    for _ in range(max_outer):
        q_bar = p["s_h"] * q_h + p["s_l"] * q_l
        eta = classification_precision(q_bar, p)
        res = solve_channel_equilibrium(["t", "H", "L", "U"], q_h=q_h, q_l=q_l, eta=eta, p=p)

        # Eq. (6): Expected consent surplus Delta V_i
        V_h_c = eta * res["V_g"][("h", "H")] + (1.0 - eta) * res["V_g"][("h", "L")]
        V_l_c = (1.0 - eta) * res["V_g"][("l", "H")] + eta * res["V_g"][("l", "L")]

        dV_h = V_h_c - res["V_g"][("h", "U")]
        dV_l = V_l_c - res["V_g"][("l", "U")]

        q_h_new = np.clip(dV_h / p["xi_bar_h"], 0.0, 1.0)
        q_l_new = np.clip(dV_l / p["xi_bar_l"], 0.0, 1.0)

        if abs(q_h_new - q_h) < tol and abs(q_l_new - q_l) < tol:
            q_h, q_l = q_h_new, q_l_new
            break
        q_h = 0.5 * q_h + 0.5 * q_h_new
        q_l = 0.5 * q_l + 0.5 * q_l_new

    q_bar = p["s_h"] * q_h + p["s_l"] * q_l
    eta = classification_precision(q_bar, p)
    res = solve_channel_equilibrium(["t", "H", "L", "U"], q_h=q_h, q_l=q_l, eta=eta, p=p)

    # Eq. (17): Welfare net of privacy costs
    V_h_c = eta * res["V_g"][("h", "H")] + (1.0 - eta) * res["V_g"][("h", "L")]
    V_l_c = (1.0 - eta) * res["V_g"][("l", "H")] + eta * res["V_g"][("l", "L")]
    dV_h = max(0.0, V_h_c - res["V_g"][("h", "U")])
    dV_l = max(0.0, V_l_c - res["V_g"][("l", "U")])

    priv_h = 0.5 * p["xi_bar_h"] * (q_h ** 2)
    priv_l = 0.5 * p["xi_bar_l"] * (q_l ** 2)
    W_h = res["V_g"][("h", "U")] + q_h * dV_h - priv_h
    W_l = res["V_g"][("l", "U")] + q_l * dV_l - priv_l

    res.update({
        "q_h": q_h,
        "q_l": q_l,
        "q_bar": q_bar,
        "eta": eta,
        "W_H": p["s_h"] * W_h + p["s_l"] * W_l,
        "privacy_cost_h": priv_h,
        "privacy_cost_l": priv_l,
    })
    return res


# ==============================================================================
# 5. Household-Level Monte Carlo Simulation (Section 3.2.6)
# ==============================================================================
def simulate_households(res, p, n_hh=20000, seed=42):
    rng = np.random.default_rng(seed)
    p_grid = res["p_grid"]
    states = res["states"]
    probs = np.array([s[2] for s in states])
    probs /= probs.sum()

    chosen_idx = rng.choice(len(states), size=n_hh, p=probs)
    tx_prices = []
    purchases = 0

    for idx in chosen_idx:
        i_type, b_label, _ = states[idx]
        lam = res["lam_g"][(i_type, b_label)]
        p_wtp = res["p_wtp"][(i_type, b_label)]

        counts = rng.poisson(lam)
        observed = np.where(counts > 0)[0]
        if len(observed) > 0:
            min_price = p_grid[observed[0]]
            if min_price <= p_wtp:
                purchases += 1
                tx_prices.append(min_price)

    tx_prices = np.array(tx_prices)
    return {
        "purchase_prob": purchases / n_hh,
        "mean_tx_price": float(np.mean(tx_prices)) if len(tx_prices) > 0 else np.nan,
        "tx_prices": tx_prices,
    }


# ==============================================================================
# 6. Visualization (Figure 1)
# ==============================================================================
def plot_figure_1(res_trad, sim_trad, res_gmy, sim_gmy, res_dev, sim_dev, p):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    plt.subplots_adjust(hspace=0.32, wspace=0.25)

    # Panel (A): Equilibrium Price Dispersion f(p)
    ax = axes[0, 0]
    bins = np.linspace(p["p_min"], p["p_max"], 25)
    ax.hist(sim_trad["tx_prices"], bins=bins, density=True, histtype="step", lw=2, color="red", label="Traditional (Butters)")
    ax.hist(sim_gmy["tx_prices"], bins=bins, density=True, histtype="step", lw=2, color="blue", label="Exogenous Digital (GMY)")
    ax.hist(sim_dev["tx_prices"], bins=bins, density=True, histtype="step", lw=2, color="green", label="Developed Model")
    ax.axvline(p["gamma"], color="black", ls="--", lw=1, label=r"Marginal Cost ($\gamma$)")
    ax.set_title("(A) Equilibrium Price Dispersion $f(p)$")
    ax.set_xlabel("Transaction Price ($p$)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)

    # Panel (B): Welfare Dynamics vs. Privacy Sensitivity
    ax = axes[0, 1]
    xi_mults = np.linspace(0.2, 2.0, 8)
    W_dev_curve = []
    for mult in xi_mults:
        p_tmp = dict(p)
        p_tmp["xi_bar_h"] = p["xi_bar_h"] * mult
        p_tmp["xi_bar_l"] = p["xi_bar_l"] * mult
        r_tmp = solve_developed_model(p_tmp, max_outer=25)
        W_dev_curve.append(r_tmp["W_H"])

    ax.axhline(res_gmy["W_H"], color="blue", ls="--", lw=2, label="GMY (Zero Privacy Cost)")
    ax.plot(xi_mults, W_dev_curve, "g-o", lw=2, label="Developed Model (Net Welfare)")
    ax.axhline(res_trad["W_H"], color="red", ls=":", lw=2, label="Traditional Baseline")
    ax.set_title(r"(B) Welfare vs. Privacy Sensitivity ($\bar{\xi}$ Multiplier)")
    ax.set_xlabel(r"Privacy Cost Multiplier ($\bar{\xi} / \bar{\xi}_0$)")
    ax.set_ylabel(r"Weighted Net Welfare ($W_H$)")
    ax.legend(fontsize=8)

    # Panel (C): High-Label Conversion Rate vs. Precision
    ax = axes[1, 0]
    etas = np.linspace(0.50, 0.95, 10)
    conv_H = [true_share_h_in_H(res_dev["q_h"], res_dev["q_l"], ev, p) * 0.30 for ev in etas]
    ax.plot(etas, conv_H, "m-s", lw=2, label=r"High-Label Conversion ($S_H$)")
    ax.axvline(res_dev["eta"], color="green", ls="--", lw=1.2, label=f"Eq. Precision ({res_dev['eta']:.2f})")
    ax.set_title(r"(C) Conversion Rate Sensitivity to Precision ($\eta$)")
    ax.set_xlabel(r"Platform Classification Precision ($\eta$)")
    ax.set_ylabel("Conversion Rate")
    ax.legend(fontsize=8)

    # Panel (D): Multi-Dimensional Macro Comparison
    ax = axes[1, 1]
    metrics = ["Mean Price", "Purchase Prob.", "Net Welfare"]
    vals_trad = [sim_trad["mean_tx_price"], sim_trad["purchase_prob"], res_trad["W_H"]]
    vals_gmy = [sim_gmy["mean_tx_price"], sim_gmy["purchase_prob"], res_gmy["W_H"]]
    vals_dev = [sim_dev["mean_tx_price"], sim_dev["purchase_prob"], res_dev["W_H"]]

    x = np.arange(len(metrics))
    w = 0.25
    ax.bar(x - w, vals_trad, width=w, color="red", alpha=0.8, label="Traditional")
    ax.bar(x, vals_gmy, width=w, color="blue", alpha=0.8, label="GMY (2025)")
    ax.bar(x + w, vals_dev, width=w, color="green", alpha=0.8, label="Developed")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_title("(D) Macro-Market Equilibrium Comparison")
    ax.legend(fontsize=8)

    plt.savefig("figure1_equilibrium_dynamics.png", dpi=200, bbox_inches="tight")
    plt.show()


# ==============================================================================
# 7. Main Execution
# ==============================================================================
if __name__ == "__main__":
    params = get_default_params()

    res_trad = solve_traditional_model(params)
    sim_trad = simulate_households(res_trad, params)

    res_gmy = solve_gmy_model(params)
    sim_gmy = simulate_households(res_gmy, params)

    res_dev = solve_developed_model(params)
    sim_dev = simulate_households(res_dev, params)

    for name, res, sim in [
        ("Traditional", res_trad, sim_trad),
        ("GMY (2025)", res_gmy, sim_gmy),
        ("Developed", res_dev, sim_dev),
    ]:
        share_h_H = (
            true_share_h_in_H(res["q_h"], res["q_l"], res["eta"], params)
            if not np.isnan(res["eta"])
            else np.nan
        )
        print(
            f"{name:12s} | q_h={res['q_h']:.2f}, q_l={res['q_l']:.2f}, q_bar={res['q_bar']:.2f}, "
            f"eta={res['eta']:.2f}, Pr(h|H)={share_h_H:.3f}, "
            f"P_avg={sim['mean_tx_price']:.3f}, Prob={sim['purchase_prob']:.3f}, "
            f"W_H={res['W_H']:.3f}, m={res['m']:.2f}"
        )

    plot_figure_1(res_trad, sim_trad, res_gmy, sim_gmy, res_dev, sim_dev, params)
