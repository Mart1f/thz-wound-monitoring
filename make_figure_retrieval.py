# =============================================================================
# make_figure_retrieval.py — Figure 3 of the extended abstract
#
# Same model and method as hydration_retrieval.py (stages A–E), written
# compactly to produce the retrieval figure in black and white, in the style
# of Figure 2:
#   tan δ = 0.01 -> solid / circles, 0.05 -> dashed / squares, 0.10 -> dash-dot / triangles
#   (a) retrieved vs true hydration, 5 mm plaster, -40 dB noise
#   (b) RMS error vs plaster thickness, -40 dB noise, true hydration 60 %
# Outputs:
#   figure_retrieval.pdf/.png    both panels (full-width figure, 3-page version)
#   figure_retrieval_a.pdf/.png  panel (a) only (half-width)
#   figure_retrieval_b.pdf/.png  panel (b) only (half-width, compact version)
# It also prints the numbers used in Table 1 (both noise levels).
#
# Usage: python make_figure_retrieval.py [output_folder]
# =============================================================================
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

# --- settings (same as hydration_retrieval.py) -------------------------------
c = 299792458.0
f = np.linspace(220e9, 330e9, 111)
EPS_PLASTER_REAL = 2.5
EPS_DRY_TISSUE = 1.20 ** 2 + 0j   # dehydrated porcine skin, n = 1.20 (Bennett 2011, as in Ding 2024)
H_GRID = np.arange(0.20, 0.9001, 0.001)
N_REPEATS = 500
TAN_DELTAS = [0.01, 0.05, 0.10]
# black-and-white style: (line style, marker, grey level, marker face)
STYLE = {0.01: ("-", "o", "0.0", "0.0"),
         0.05: ("--", "s", "0.0", "white"),
         0.10: ("-.", "^", "0.45", "0.45")}


# --- stage A: hydration -> skin permittivity (double Debye + Bruggeman) ------
def eps_water(freq):
    # double Debye, Kindt & Schmuttenmaer (1996), as in Ding 2024:
    # ε_s = 78.4, ε_2 = 4.9, ε_inf = 3.5, τ1 = 8.2 ps, τ2 = 0.18 ps
    w = 2 * np.pi * freq
    return 3.5 + (78.4 - 4.9) / (1 + 1j * w * 8.2e-12) + (4.9 - 3.5) / (1 + 1j * w * 0.18e-12)


def eps_skin(freq, h):
    ew, ed = eps_water(freq), EPS_DRY_TISSUE
    b = (3 * h - 1) * ew + (2 - 3 * h) * ed
    disc = np.sqrt(b ** 2 + 8 * ew * ed)
    plus, minus = (b + disc) / 4, (b - disc) / 4
    return np.where((plus.real > 0) & (plus.imag <= 1e-12), plus, minus)


# --- stages B + C: Fresnel + Ulaby Eq. (2.138) --------------------------------
def n_of(eps):
    n = np.sqrt(eps + 0j)
    return np.where(n.imag > 0, -n, n)


def s11(freq, eps_sk, d, td):
    n2, n3 = n_of(EPS_PLASTER_REAL * (1 - 1j * td)), n_of(eps_sk)
    r12, r23 = (1 - n2) / (1 + n2), (n2 - n3) / (n2 + n3)
    P = np.exp(-2j * (2 * np.pi * freq / c) * n2 * d)
    return (r12 + r23 * P) / (1 + r12 * r23 * P)


# --- stages D + E: catalogue, noisy measurement, search ----------------------
EPS_TABLE = eps_skin(f[None, :], H_GRID[:, None])


def measure(h, d, td, noise_db):
    sigma = 10 ** (noise_db / 20)
    noise = sigma / np.sqrt(2) * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    return s11(f, eps_skin(f, h), d, td) + noise


def retrieve(meas, table):
    return H_GRID[np.argmin(np.sum(np.abs(table - meas[None, :]) ** 2, axis=1))]


# --- compute panel (a): retrieved vs true hydration, 5 mm, -40 dB -------------
true_values = np.arange(0.40, 0.801, 0.05)
panel_a = {}
for td in TAN_DELTAS:
    table = s11(f[None, :], EPS_TABLE, 5e-3, td)
    found = np.array([[retrieve(measure(h, 5e-3, td, -40), table) for _ in range(N_REPEATS)]
                      for h in true_values])
    panel_a[td] = (found.mean(axis=1) * 100, found.std(axis=1) * 100)

# --- compute panel (b): RMS error vs thickness, both noise levels -------------
thicknesses = np.arange(0.5, 10.01, 0.5) * 1e-3
panel_b, summary = {}, {}
for noise_db in (-40, -60):
    for td in TAN_DELTAS:
        errs = []
        for d in thicknesses:
            table = s11(f[None, :], EPS_TABLE, d, td)
            found = np.array([retrieve(measure(0.60, d, td, noise_db), table) for _ in range(N_REPEATS)])
            errs.append(max(np.sqrt(np.mean((found - 0.60) ** 2)) * 100, 0.1))
        errs = np.array(errs)
        panel_b[(noise_db, td)] = errs
        bad = np.where(errs >= 5)[0]
        summary[(noise_db, td)] = (">10" if not len(bad) else
                                   (None if bad[0] == 0 else thicknesses[bad[0] - 1] * 1e3))

# --- plotting helpers ---------------------------------------------------------
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})


def draw_panel_a(ax, title=True):
    for td in TAN_DELTAS:
        ls, mk, col, face = STYLE[td]
        mean, std = panel_a[td]
        ax.errorbar(true_values * 100, mean, yerr=std, ls=ls, marker=mk, ms=3.5, capsize=2,
                    lw=1, color=col, mfc=face, mec=col, label=rf"$\tan\delta={td:.2f}$")
    ax.plot([40, 80], [40, 80], color="0.6", lw=0.8, ls=":", zorder=0, label="ideal")
    ax.set(xlabel="True hydration (%)", ylabel="Retrieved hydration (%)", xlim=(37, 83))
    ax.grid(alpha=.3); ax.legend(loc="upper left", frameon=False)
    if title:
        ax.set_title("(a) $d$ = 5 mm, noise $-40$ dB", fontsize=8)


def draw_panel_b(ax, title=True):
    for td in TAN_DELTAS:
        ls, mk, col, face = STYLE[td]
        ax.plot(thicknesses * 1e3, panel_b[(-40, td)], ls=ls, marker=mk, ms=3, lw=1,
                color=col, mfc=face, mec=col, label=rf"$\tan\delta={td:.2f}$")
    ax.axhline(5, color="0.4", lw=0.8, ls=":")
    ax.text(9.0, 3.4, r"$\pm5\%$", color="0.3", fontsize=7)
    ax.set_yscale("log"); ax.set_ylim(0.08, 60)
    ax.set(xlabel="Plaster thickness $d$ (mm)", ylabel="RMS hydration error (% points)")
    ax.grid(alpha=.3, which="both"); ax.legend(loc="upper left", frameon=False)
    if title:
        ax.set_title("(b) true hydration 60 %, noise $-40$ dB", fontsize=8)


# full-width figure, both panels (3-page version)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.5))
draw_panel_a(ax1); draw_panel_b(ax2)
fig.tight_layout(w_pad=1.5)
fig.savefig(os.path.join(OUT, "figure_retrieval.pdf"))
fig.savefig(os.path.join(OUT, "figure_retrieval.png"), dpi=200)

# half-width figure, panel (a) only (compact version)
fig, ax = plt.subplots(figsize=(3.2, 2.4))
draw_panel_a(ax, title=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figure_retrieval_a.pdf"))
fig.savefig(os.path.join(OUT, "figure_retrieval_a.png"), dpi=200)

# half-width figure, panel (b) only (compact version)
fig, ax = plt.subplots(figsize=(3.2, 2.4))
draw_panel_b(ax, title=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "figure_retrieval_b.pdf"))
fig.savefig(os.path.join(OUT, "figure_retrieval_b.png"), dpi=200)

print("Thickest plaster with RMS error < 5 % (Table 1):")
for (noise_db, td), v in summary.items():
    txt = v if isinstance(v, str) else ("none" if v is None else f"{v:.1f} mm")
    print(f"  noise {noise_db} dB, tan δ = {td:.2f}: {txt}")
print("Saved figure_retrieval, figure_retrieval_a and figure_retrieval_b (.pdf/.png) in", OUT)
