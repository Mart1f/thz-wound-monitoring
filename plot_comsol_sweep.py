# Plots the COMSOL thickness sweep (Study 3, f0 = 275 GHz) against the analytical model.
# Usage: python plot_comsol_sweep.py <path/to/m1_thickness_sweep_f0.csv>
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv = sys.argv[1]
out = os.path.dirname(os.path.abspath(csv))
data = np.genfromtxt(csv, delimiter=",", comments="%")
td_col, t_col = data[:, 0], data[:, 1]
G_sim = data[:, 4] + 1j * data[:, 5]

c, f0 = 299792458.0, 275e9


def gamma_ana(t_mm, td):
    """Independent Python analytical model (exp(jwt) convention)."""
    n2 = np.sqrt(2.5 * (1 - 1j * td))
    n3 = np.sqrt(4 - 3j)
    k0 = 2 * np.pi * f0 / c
    r12, r23 = (1 - n2) / (1 + n2), (n2 - n3) / (n2 + n3)
    p = np.exp(-2j * k0 * n2 * t_mm * 1e-3)
    return (r12 + r23 * p) / (1 + r12 * r23 * p)


colors = {0.01: "tab:blue", 0.05: "tab:orange", 0.1: "tab:green"}
n3 = np.sqrt(4 - 3j)
G_bare = 20 * np.log10(abs((1 - n3) / (1 + n3)))

fig5, ax5 = plt.subplots(figsize=(9, 5))
fig6, ax6 = plt.subplots(figsize=(9, 5))
tt = np.linspace(0, 10, 4001)
for td in (0.01, 0.05, 0.1):
    m = np.isclose(td_col, td)
    t, Gs = t_col[m], G_sim[m]
    Ga = gamma_ana(t, td)
    ax5.plot(tt, 20 * np.log10(abs(gamma_ana(tt, td))), color=colors[td], lw=1.2,
             label=f"Analytical, tan δ = {td}")
    ax5.plot(t[::4], 20 * np.log10(abs(Gs[::4])), "o", ms=3.5, mfc="none", color=colors[td],
             label=f"COMSOL, tan δ = {td}")
    err = abs(Gs - Ga)
    ax6.semilogy(t, err, color=colors[td], label=f"tan δ = {td}")
    print(f"tanδ={td}: {m.sum()} points, max |Γsim-Γana| = {err.max():.2e}, "
          f"median = {np.median(err):.2e}")

ax5.plot(0, G_bare, "ks", ms=6, label="Bare skin (t = 0)")
ax5.axhline(20 * np.log10(abs((1 - np.sqrt(2.5)) / (1 + np.sqrt(2.5)))), color="k", ls="--", lw=0.8,
            label="Air/plaster interface only")
ax5.set(xlabel="Plaster thickness [mm]", ylabel="|S11| [dB]",
        title="Reflection vs plaster thickness at 275 GHz — COMSOL (markers) vs analytical (lines)")
ax5.grid(alpha=.3); ax5.legend(fontsize=8, ncol=2, loc="lower right")
fig5.tight_layout(); fig5.savefig(os.path.join(out, "Fig5_reflexion_vs_espesor.png"), dpi=200)

ax6.set(xlabel="Plaster thickness [mm]", ylabel="|Γ_COMSOL − Γ_analytical|",
        title="Absolute complex error vs plaster thickness at 275 GHz")
ax6.grid(alpha=.3, which="both"); ax6.legend(fontsize=8)
fig6.tight_layout(); fig6.savefig(os.path.join(out, "Fig6_error_vs_espesor.png"), dpi=200)
print("Saved in", out)
