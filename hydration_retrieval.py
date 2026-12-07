# hydration_retrieval.py — skin hydration retrieval from S11 (see README_hydration_retrieval.md)
# Usage: python hydration_retrieval.py [output_folder]

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "figures_hydration")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


# --- 0. Settings ---------------------------------------------------------------
c = 299792458.0
f = np.linspace(220e9, 330e9, 111)
EPS_PLASTER_REAL = 2.5
EPS_DRY_TISSUE = 1.20 ** 2 + 0j
NOISE_LEVELS_DB = [-40, -60]
N_REPEATS = 500
H_GRID = np.arange(0.20, 0.9001, 0.001)


# --- A1. Water permittivity (double Debye) -------------------------------------
def eps_water(freq):
    w = 2 * np.pi * freq
    eps_static, eps_2, eps_inf = 78.4, 4.9, 3.5
    tau_1, tau_2 = 8.2e-12, 0.18e-12
    slow_term = (eps_static - eps_2) / (1 + 1j * w * tau_1)
    fast_term = (eps_2 - eps_inf) / (1 + 1j * w * tau_2)
    return eps_inf + slow_term + fast_term


# --- A2. Skin permittivity (Bruggeman mixing) ----------------------------------
def eps_skin(freq, water):
    e_water = eps_water(freq)
    e_dry = EPS_DRY_TISSUE
    h = water
    b = (3 * h - 1) * e_water + (2 - 3 * h) * e_dry
    discriminant = np.sqrt(b ** 2 + 8 * e_water * e_dry)
    solution_plus = (b + discriminant) / 4
    solution_minus = (b - discriminant) / 4
    is_physical = (solution_plus.real > 0) & (solution_plus.imag <= 1e-12)
    return np.where(is_physical, solution_plus, solution_minus)


# --- B + C. Fresnel coefficients and S11 (Ulaby eq. 2.138) ---------------------
def refractive_index(eps):
    n = np.sqrt(eps + 0j)
    return np.where(n.imag > 0, -n, n)


def s11(freq, eps_sk, thickness, tan_delta):
    n1 = 1.0
    n2 = refractive_index(EPS_PLASTER_REAL * (1 - 1j * tan_delta))
    n3 = refractive_index(eps_sk)
    r12 = (n1 - n2) / (n1 + n2)
    r23 = (n2 - n3) / (n2 + n3)
    k0 = 2 * np.pi * freq / c
    round_trip = np.exp(-2j * k0 * n2 * thickness)
    return (r12 + r23 * round_trip) / (1 + r12 * r23 * round_trip)


# --- D. Catalogue and search ---------------------------------------------------
EPS_TABLE = eps_skin(f[None, :], H_GRID[:, None])

header = "water_percent," + ",".join(f"{x:.0f}GHz" for x in f / 1e9)
first_column = (H_GRID * 100)[:, None]
np.savetxt(os.path.join(OUT, "eps_skin_table_real.csv"), np.hstack([first_column, EPS_TABLE.real]),
           delimiter=",", fmt="%.4f", header=header, comments="")
np.savetxt(os.path.join(OUT, "eps_skin_table_imag.csv"), np.hstack([first_column, -EPS_TABLE.imag]),
           delimiter=",", fmt="%.4f", header=header, comments="")


def model_table(thickness, tan_delta):
    return s11(f[None, :], EPS_TABLE, thickness, tan_delta)


def retrieve(measured, table):
    mismatch = np.sum(np.abs(table - measured[None, :]) ** 2, axis=1)
    best_index = np.argmin(mismatch)
    return H_GRID[best_index], mismatch


# --- E. Synthetic noisy measurement --------------------------------------------
def measure(true_water, thickness, tan_delta, noise_db):
    clean = s11(f, eps_skin(f, true_water), thickness, tan_delta)
    sigma = 10 ** (noise_db / 20)
    noise = sigma / np.sqrt(2) * (rng.standard_normal(f.size)
                                  + 1j * rng.standard_normal(f.size))
    return clean + noise


# --- Figure 1. One retrieval example --------------------------------------------
true_w, d_ex, td_ex, nz_ex = 0.70, 3e-3, 0.05, -40

meas = measure(true_w, d_ex, td_ex, nz_ex)
table = model_table(d_ex, td_ex)
found_w, mismatch = retrieve(meas, table)
best = table[np.argmin(mismatch)]

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].plot(f / 1e9, 20 * np.log10(abs(meas)), ".", ms=4, label="measurement (with noise)")
ax[0].plot(f / 1e9, 20 * np.log10(abs(best)), lw=1.5, label=f"best model: {found_w*100:.1f} % water")
ax[0].set(xlabel="Frequency [GHz]", ylabel="|S11| [dB]", title="(a) Measured vs best-fitting S11")
ax[1].plot(f / 1e9, np.degrees(np.angle(meas)), ".", ms=4, label="measurement")
ax[1].plot(f / 1e9, np.degrees(np.angle(best)), lw=1.5, label="best model")
ax[1].set(xlabel="Frequency [GHz]", ylabel="Phase of S11 [deg]", title="(b) Phase")
ax[2].semilogy(H_GRID * 100, mismatch)
ax[2].axvline(true_w * 100, color="k", ls="--", lw=1, label=f"true value {true_w*100:.0f} %")
ax[2].set(xlabel="Water content tried [%]", ylabel="Mismatch with the measurement",
          title="(c) The minimum gives the answer")
for a in ax:
    a.grid(alpha=.3); a.legend(fontsize=8)
fig.suptitle(f"{d_ex*1e3:.0f} mm plaster, tan δ = {td_ex}, noise {nz_ex} dB, true water = {true_w*100:.0f} %")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "01_retrieval_example.png"), dpi=150)
print(f"true water = {true_w*100:.0f} %  ->  found = {found_w*100:.1f} %")


# --- Figure 2. Retrieved vs true hydration (5 mm) --------------------------------
true_values = np.arange(0.40, 0.801, 0.05)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for td, col in zip([0.01, 0.05, 0.1], ["tab:blue", "tab:orange", "tab:green"]):
    table = model_table(5e-3, td)
    means, stds = [], []
    for tw in true_values:
        found = [retrieve(measure(tw, 5e-3, td, -40), table)[0] for _ in range(N_REPEATS)]
        means.append(np.mean(found)); stds.append(np.std(found))
    ax.errorbar(true_values * 100, np.array(means) * 100, yerr=np.array(stds) * 100,
                fmt="o-", capsize=3, color=col, label=f"tan δ = {td}")
ax.plot([40, 80], [40, 80], "k--", lw=1, label="perfect retrieval")
ax.set(xlabel="True water content [%]", ylabel="Retrieved water content [%]",
       title=f"Retrieved vs true hydration\n5 mm plaster, noise -40 dB, {N_REPEATS} repeats")
ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "02_retrieved_vs_true.png"), dpi=150)


# --- Figure 3 + table. Error vs plaster thickness -------------------------------
thicknesses = np.arange(0.5, 10.01, 0.5) * 1e-3
rows = []
fig, ax = plt.subplots(figsize=(8, 5))
for noise_db, style in zip(NOISE_LEVELS_DB, ["-", "--"]):
    for td, col in zip([0.01, 0.05, 0.1], ["tab:blue", "tab:orange", "tab:green"]):
        errors = []
        for d in thicknesses:
            table = model_table(d, td)
            found = np.array([retrieve(measure(0.60, d, td, noise_db), table)[0]
                              for _ in range(N_REPEATS)])
            rms_error = max(np.sqrt(np.mean((found - 0.60) ** 2)) * 100, 0.1)
            errors.append(rms_error)
            rows.append((d * 1e3, td, noise_db, rms_error))
        ax.plot(thicknesses * 1e3, errors, style, color=col, marker="o", ms=3,
                label=f"tan δ = {td}, noise {noise_db} dB")
ax.axhline(5, color="r", lw=1)
ax.text(0.2, 5.6, "±5 % water: useful accuracy (illustrative)", color="r", fontsize=8)
ax.set_yscale("log")
ax.set_ylim(0.05, 100)
ax.text(0.2, 0.11, "search step (0.1 %): lowest error we can resolve", color="gray", fontsize=8)
ax.set(xlabel="Plaster thickness [mm]", ylabel="Error on water content [% points, RMS]",
       title="How precisely can we find the skin hydration? (true value 60 %)")
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "03_error_vs_thickness.png"), dpi=150)

np.savetxt(os.path.join(OUT, "hydration_error_table.csv"), np.array(rows), delimiter=",", fmt="%.4g",
           header="thickness_mm,tan_delta,noise_dB,rms_error_water_percent", comments="")
print("\nThickest plaster that still gives an error below 5 % water:")
for noise_db in NOISE_LEVELS_DB:
    for td in [0.01, 0.05, 0.1]:
        limit = None
        for r in rows:
            if r[1] == td and r[2] == noise_db:
                if r[3] < 5:
                    limit = r[0]
                else:
                    break
        text = f"{limit:.1f} mm" if limit else "none"
        print(f"  noise {noise_db} dB, tan δ = {td}:  {text}")
print("\nFigures and table saved in", OUT)
