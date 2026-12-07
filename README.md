# THz wound monitoring — sub-THz reflection sensing of skin beneath a plaster cast

Python simulations, analytical solution: can a 220–330 GHz reflection measurement retrieve information about the skin, and in particular its hydration, through a plaster cast?

The structure is modelled as a planar **air / plaster / skin** stack at normal incidence:

- Plaster: εr = 2.5·(1 − j·tan δ), with tan δ = 0.01, 0.05, 0.10
- Skin: εr = 4 − 3j (semi-infinite), or a water–dry tissue mixture for the hydration study
- Convention exp(jωt): lossy media have ε = ε' − j·ε''

## Repository contents

| Script | Purpose | Outputs |
|---|---|---|
| `s11_simple.py` | **Task 1 (forward problem):** S11 of the air–plaster–skin stack vs frequency and vs plaster thickness | `simple_vs_frecuencia.png`, `simple_vs_espesor.png` |
| `plot_comsol_sweep.py` | **Validation:** compares the COMSOL thickness sweep with the analytical model | `Fig5_reflexion_vs_espesor.png`, `Fig6_error_vs_espesor.png` |
| `hydration_retrieval.py` | **Inverse problem:** retrieves the skin hydration from S11 (least squares + Monte Carlo) | figures and CSV tables in `figures_hydration/` |
| `make_figure_retrieval.py` | Same model as `hydration_retrieval.py`, black-and-white figure for the extended abstract | `figure_retrieval*.pdf/.png` |

All scripts share the same analytical model: Fresnel coefficients at each interface combined with the three-layer reflection formula of Ulaby & Long (2014), sec. 2-10, eq. (2.138):

```
S11 = (r12 + r23·P) / (1 + r12·r23·P),   r_ij = (n_i − n_j)/(n_i + n_j),   P = exp(−2j·k0·n2·d)
```

- `r12`: air → plaster (echo from the plaster surface); `r23`: plaster → skin (echo from the skin, which carries the skin information).
- `P`: round trip inside the plaster (2d), k0 = 2πf/c, n = √ε; the real part of n2 gives the phase delay, its imaginary part the attenuation due to tan δ.
- Numerator: plaster echo + skin echo; denominator: multiple bounces inside the plaster.

---

## 1. `s11_simple.py` — Task 1

```
python s11_simple.py
```

Computes the reflection coefficient S11 at normal incidence for the air–plaster–skin stack (skin εr = 4 − 3j, semi-infinite).

- Prints the refractive indices, the Fresnel coefficients |r12| and |r23|, the round-trip attenuation in the plaster and S11 at 275 GHz for 5 mm of plaster.
- **Plot 1:** |S11| (dB) vs frequency, 220–330 GHz, 5 mm plaster, tan δ = 0.01 / 0.05 / 0.10.
- **Plot 2:** |S11| (dB) vs plaster thickness, 0–10 mm, at 275 GHz, same three loss tangents.

Main observations: S11 oscillates because the plaster echo and the skin echo interfere (ripple period ≈ 19 GHz for 5 mm); higher tan δ flattens the curves towards the plaster-only level (≈ −13 dB), i.e. the skin becomes less visible.

---

## 2. `plot_comsol_sweep.py` — COMSOL vs analytical model

```
python plot_comsol_sweep.py path/to/m1_thickness_sweep_f0.csv
```

Reads the table exported from COMSOL Study 3 (thickness sweep 0.02–10 mm at 275 GHz, tan δ = 0.01 / 0.05 / 0.10; columns: tan δ, thickness, frequency, S11 and Re/Im of Γ) and compares it with an independent Python implementation of the analytical model.

- **Fig5_reflexion_vs_espesor.png:** |S11| (dB) vs thickness; markers = COMSOL, lines = analytical; reference levels for bare skin and air/plaster interface only.
- **Fig6_error_vs_espesor.png:** absolute complex error |Γ_COMSOL − Γ_analytical| vs thickness.
- Prints the maximum and median error for each tan δ (maximum ≈ 4.4·10⁻⁴), which validates the analytical model used in the other scripts.

Figures are saved in the same folder as the CSV file.

---

## 3. `hydration_retrieval.py` — hydration retrieval (inverse problem)

```
python hydration_retrieval.py [output_folder]      # default: ./figures_hydration
```
Runtime: about 30 s (500 Monte Carlo repetitions).

- **Forward problem (Task 1):** known skin → compute S11.
- **This script (inverse problem):** measured S11 → deduce the skin hydration.

### The full chain

```
hydration h --[A]--> skin ε --[B]--> r23 --[C]--> S11
(% water)         (Debye + Bruggeman)  (Fresnel)    (Ulaby eq. 2.138)
```

| Stage | Code | What it does | Source |
|---|---|---|---|
| A1 | `eps_water` | Permittivity of water | Double Debye, Kindt & Schmuttenmaer (1996), as in Ding et al. (2024) |
| A2 | `eps_skin` | Hydration → skin permittivity | Bruggeman mixing rule, Ding et al. (2024), eq. (1) |
| B | `refractive_index`, `r12`, `r23` | How much each interface reflects | Fresnel coefficients (Ulaby & Long 2014, ch. 2) |
| C | `s11` | Sum of plaster and skin echoes | Ulaby & Long (2014), sec. 2-10, eq. (2.138) |
| D | `model_table`, `retrieve` | Catalogue of S11 for every hydration + best-match search | Least squares (grid search) |
| E | `measure` | Synthetic noisy measurement | Monte Carlo |

### Settings

| Variable | Value | Meaning |
|---|---|---|
| `f` | 111 points, 220–330 GHz (1 GHz step) | Frequency sweep |
| `EPS_PLASTER_REAL` | 2.5 | ε' of the plaster; full plaster ε = 2.5·(1 − j·tan δ) |
| `EPS_DRY_TISSUE` | 1.44 (n = 1.20) | Dehydrated porcine skin, Bennett et al. (2011), as in Ding et al. (2024) |
| `NOISE_LEVELS_DB` | −40, −60 dB | Instrument noise relative to the incident wave (1 % and 0.1 %); illustrative values |
| `N_REPEATS` | 500 | Noisy measurements per case (Monte Carlo) |
| `H_GRID` | 0.20 … 0.90, step 0.001 | Hydrations tried in the search (701 values) |
| `rng` seed | 0 | Every run gives exactly the same results |

### A1. Water permittivity — double Debye model

Water molecules are small dipoles that try to rotate with the wave. At low frequency they follow it (ε ≈ 79); at 275 GHz the wave is too fast, ε drops to ≈ 5.1, and the delay turns energy into heat (absorption, imaginary part ≈ 5.6).

```
ε_water(f) = ε_inf + (ε_s − ε_2)/(1 + jωτ1) + (ε_2 − ε_inf)/(1 + jωτ2),   ω = 2πf
```

| Parameter | Value | Meaning |
|---|---|---|
| ε_s | 78.4 | Low-frequency (static) value |
| ε_2 | 4.9 | Intermediate value |
| ε_inf | 3.5 | Very-high-frequency value |
| τ1 | 8.2 ps | Slow relaxation time |
| τ2 | 0.18 ps | Fast relaxation time |

Source: Kindt & Schmuttenmaer, *J. Phys. Chem.* 100, 10373 (1996), Table 1 (78.36 / 4.93 / 3.48 / 8.24 ps / 0.18 ps, rounded as in Ding et al. 2024).
Result at 275 GHz: ε_water ≈ 5.14 − j5.56.

### A2. Skin permittivity — Bruggeman mixing rule

The skin is a mixture of a fraction h of water and (1 − h) of dry tissue. Bruggeman requires that each ingredient, placed inside the mixture, does not disturb it on average:

```
h·(ε_water − ε)/(ε_water + 2ε) + (1 − h)·(ε_dry − ε)/(ε_dry + 2ε) = 0
```

Multiplying by both denominators gives a second-degree equation:

```
2ε² − b·ε − ε_water·ε_dry = 0,   b = (3h − 1)·ε_water + (2 − 3h)·ε_dry
ε = ( b ± √(b² + 8·ε_water·ε_dry) ) / 4
```

The physical solution is kept: positive real part and imaginary part ≤ 0 (the material absorbs energy).

Examples at 275 GHz: 40 % → 2.75 − j1.25 · 60 % → 3.46 − j2.48 · 80 % → 4.25 − j3.96.

### B + C. Fresnel coefficients and S11

Same formulas as in the shared model above. Example |r23| (tan δ = 0.05): 40 % water ≈ 0.11 · 60 % ≈ 0.20 · 80 % ≈ 0.27 → more water, stronger skin echo.

### D. Catalogue and search (inverse problem)

1. `EPS_TABLE`: skin ε for all 701 hydrations × 111 frequencies, computed once. Saved as `eps_skin_table_real.csv` (ε') and `eps_skin_table_imag.csv` (ε'', positive) — rows = hydration (%), columns = frequency (GHz).
2. `model_table`: applies stages B and C to the whole table → 701 S11 curves for a given plaster.
3. `retrieve`: for each hydration, the mismatch with the measurement

   ```
   mismatch(h) = Σ_f |S11_measured(f) − S11_model(f; h)|²
   ```

   uses amplitude and phase together; the hydration with the smallest mismatch (`np.argmin`) is the answer. This is a least-squares fit solved by grid search.

### E. Synthetic noisy measurements (Monte Carlo)

A real instrument adds a small random error to each of the 111 S11 values:

```
S11_measured = S11_true + noise,   noise = complex Gaussian, standard deviation σ = 10^(noise_dB/20)
```

σ is relative to the incident amplitude (−40 dB → 0.01, −60 dB → 0.001), split equally between real and imaginary parts (hence `/√2`). Each case is repeated `N_REPEATS` times with independent noise to estimate the retrieval error.

### Outputs (in the output folder)

| File | Content |
|---|---|
| `01_retrieval_example.png` | One example: noisy measurement vs best-fitting S11 (amplitude, phase) and the mismatch curve; set the case in `true_w, d_ex, td_ex, nz_ex` |
| `02_retrieved_vs_true.png` | Retrieved vs true hydration (40–80 %), 5 mm plaster, −40 dB; dots = mean, bars = spread |
| `03_error_vs_thickness.png` | RMS hydration error vs plaster thickness (true hydration 60 %), three tan δ, two noise levels; red line = ±5 % illustrative target; floor 0.1 % = search step |
| `hydration_error_table.csv` | Data of figure 3: thickness, tan δ, noise, RMS error |
| `eps_skin_table_real.csv`, `eps_skin_table_imag.csv` | Skin permittivity for every hydration and frequency |

The terminal also prints the thickest plaster giving an RMS error below 5 % for each tan δ and noise level.

RMS error definition: `error = √( mean over repeats of (h_found − h_true)² )`, in percentage points of water.

### Assumptions

- Plaster known: ε' = 2.5, tan δ and thickness d.
- No air gap between plaster and skin; planar layers, normal incidence.
- Phase calibrated at the plaster surface (as in COMSOL).
- Homogeneous skin (single layer, no stratum corneum gradient).
- The synthetic measurement uses the same model as the inversion, so the accuracies are upper bounds.

### Related script: `make_figure_retrieval.py`

Uses the same model, parameters and seed to produce the black-and-white figure of the extended abstract (`figure_retrieval*.pdf`) and prints the values of Table 1. If a parameter is changed, change it in both scripts.

```
python make_figure_retrieval.py [output_folder]
```

---

## Key results

| tan δ | Round-trip loss (dB/mm) | Skin echo through 5 mm (dB) | Max. thickness for ±5 % hydration (−40 dB) | (−60 dB) |
|---|---|---|---|---|
| 0.01 | 0.8 | −17 | ≥ 10 mm | ≥ 10 mm |
| 0.05 | 4 | −33 | 8 mm | ≥ 10 mm |
| 0.10 | 8 | −53 | 3.5 mm | 6.5 mm |

- COMSOL and the analytical model agree within ≈ 4·10⁻⁴ over 0–10 mm at 275 GHz.
- Plaster loss and measurement noise, rather than thickness alone, set the limits of through-cast sensing.

## Requirements

Python 3 with `numpy` and `matplotlib`.

## References

- F. T. Ulaby and D. G. Long, *Microwave Radar and Radiometric Remote Sensing*, Univ. of Michigan Press, 2014, sec. 2-10.
- X. Ding et al., *Biomedical Optics Express* 15(9), 5180–5198, 2024.
- J. T. Kindt and C. A. Schmuttenmaer, *J. Phys. Chem.* 100(24), 10373–10379, 1996.
- D. B. Bennett et al., *IEEE Sensors Journal* 11(5), 1253–1262, 2011.
