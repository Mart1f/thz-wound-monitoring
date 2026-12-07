# Hydration retrieval — `hydration_retrieval.py`

Finds the skin hydration (water content) from the wave reflected through a plaster cast.

- **Task 1 (forward problem):** known skin → compute S11.
- **This script (inverse problem):** measured S11 → deduce the skin hydration.

```
python hydration_retrieval.py [output_folder]      # default: ./figures_hydration
```
Runtime: about 30 s (500 Monte Carlo repetitions).

---

## The full chain (forward model)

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

---

## 0. Settings

| Variable | Value | Meaning |
|---|---|---|
| `f` | 111 points, 220–330 GHz (1 GHz step) | Frequency sweep |
| `EPS_PLASTER_REAL` | 2.5 | ε' of the plaster (given by the tutor); full plaster ε = 2.5·(1 − j·tan δ) |
| `EPS_DRY_TISSUE` | 1.44 (n = 1.20) | Dehydrated porcine skin, Bennett et al. (2011), as in Ding et al. (2024) |
| `NOISE_LEVELS_DB` | −40, −60 dB | Instrument noise relative to the incident wave (1 % and 0.1 %); illustrative values |
| `N_REPEATS` | 500 | Noisy measurements per case (Monte Carlo) |
| `H_GRID` | 0.20 … 0.90, step 0.001 | Hydrations tried in the search (701 values) |
| `rng` seed | 0 | Every run gives exactly the same results |

---

## A1. Water permittivity — double Debye model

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

## A2. Skin permittivity — Bruggeman mixing rule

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

## B. Fresnel coefficients

Refractive index n = √ε: its real part slows the wave (speed c/n), its imaginary part attenuates it (≤ 0 with the exp(jωt) convention).

At each interface (normal incidence): `r_ij = (n_i − n_j)/(n_i + n_j)`. The more different the materials, the stronger the reflection.

- `r12` (air → plaster): plaster-surface echo, independent of the skin.
- `r23` (plaster → skin): skin echo, **carries the water information**.

Example |r23| (tan δ = 0.05): 40 % water ≈ 0.11 · 60 % ≈ 0.20 · 80 % ≈ 0.27 → more water, stronger echo.

## C. S11 — Ulaby & Long (2014), eq. (2.138)

```
S11 = (r12 + r23·P) / (1 + r12·r23·P),   P = exp(−2j·k0·n2·d)
```

- P is the round trip inside the plaster: 2d (there and back), k0 = 2πf/c, n2 = plaster index (real part → phase delay, imaginary part → attenuation due to tan δ).
- Numerator: plaster echo + skin echo (attenuated and delayed).
- Denominator: multiple bounces inside the plaster.

## D. Catalogue and search (inverse problem)

1. `EPS_TABLE`: skin ε for all 701 hydrations × 111 frequencies, computed once. Saved as `eps_skin_table_real.csv` (ε') and `eps_skin_table_imag.csv` (ε'', positive) — rows = hydration (%), columns = frequency (GHz).
2. `model_table`: applies stages B and C to the whole table → 701 S11 curves for a given plaster.
3. `retrieve`: for each hydration, the mismatch with the measurement

   ```
   mismatch(h) = Σ_f |S11_measured(f) − S11_model(f; h)|²
   ```

   uses amplitude and phase together; the hydration with the smallest mismatch (`np.argmin`) is the answer. This is a least-squares fit solved by grid search.

## E. Synthetic noisy measurements (Monte Carlo)

A real instrument adds a small random error to each of the 111 S11 values:

```
S11_measured = S11_true + noise,   noise = complex Gaussian, standard deviation σ = 10^(noise_dB/20)
```

σ is relative to the incident amplitude (−40 dB → 0.01, −60 dB → 0.001), split equally between real and imaginary parts (hence `/√2`). Each case is repeated `N_REPEATS` times with independent noise to estimate the retrieval error.

---

## Outputs (in the output folder)

| File | Content |
|---|---|
| `01_retrieval_example.png` | One example: noisy measurement vs best-fitting S11 (amplitude, phase) and the mismatch curve; set the case in `true_w, d_ex, td_ex, nz_ex` |
| `02_retrieved_vs_true.png` | Retrieved vs true hydration (40–80 %), 5 mm plaster, −40 dB; dots = mean, bars = spread |
| `03_error_vs_thickness.png` | RMS hydration error vs plaster thickness (true hydration 60 %), three tan δ, two noise levels; red line = ±5 % illustrative target; floor 0.1 % = search step |
| `hydration_error_table.csv` | Data of figure 3: thickness, tan δ, noise, RMS error |
| `eps_skin_table_real.csv`, `eps_skin_table_imag.csv` | Skin permittivity for every hydration and frequency |

The terminal also prints the thickest plaster giving an RMS error below 5 % for each tan δ and noise level (Table 1 of the extended abstract).

RMS error definition: `error = √( mean over repeats of (h_found − h_true)² )`, in percentage points of water.

## Assumptions

- Plaster known: ε' = 2.5, tan δ and thickness d.
- No air gap between plaster and skin; planar layers, normal incidence.
- Phase calibrated at the plaster surface (as in COMSOL).
- Homogeneous skin (single layer, no stratum corneum gradient).
- The synthetic measurement uses the same model as the inversion, so the accuracies are upper bounds.

## Related script

`make_figure_retrieval.py` uses the same model, parameters and seed to produce the black-and-white figure of the extended abstract (`figure_retrieval*.pdf`). If a parameter is changed, change it in both scripts.

## References

- F. T. Ulaby and D. G. Long, *Microwave Radar and Radiometric Remote Sensing*, Univ. of Michigan Press, 2014, sec. 2-10.
- X. Ding et al., *Biomedical Optics Express* 15(9), 5180–5198, 2024.
- J. T. Kindt and C. A. Schmuttenmaer, *J. Phys. Chem.* 100(24), 10373–10379, 1996.
- D. B. Bennett et al., *IEEE Sensors Journal* 11(5), 1253–1262, 2011.
