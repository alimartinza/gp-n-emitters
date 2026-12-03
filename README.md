# Chiral tuning of the Tavis-Cummings model to protect geometric phases against dissipation — code

This repo is a minimal working copy of a much larger and disorganized project. Thus, the code and figures are all copies made with IA. 

Numerical code accompanying

> A. Martin Zynda, P. I. Villar, F. C. Lombardo,
> *Chiral tuning of the Tavis-Cummings model to protect geometric phases
> against dissipation*.

Every figure of the paper, and the numbers listed below, can be regenerated
with the scripts in this repo. Units are g = 1. Unless stated otherwise the
parameters are γ = 0.1, p = 0.05, k = 0.25, J = 0.15, with χ = 2(k − J) and
Δ = χ(2n − N) (chiral condition).

On the chiral condition the traceless block does not depend on k and J, so
every result on the condition, or along a detuning δΔ away from it, is the
same for any choice of k and J. The supplementary scripts `table_lindblad.py`,
`staircase.py` and the Spanish scripts in `checks/` were written with
J = −0.15 (χ = 0.8); only their results that change χ (the "χ × 1.3" rows)
depend on that choice.

## Requirements

Python ≥ 3.10, NumPy, SciPy, Matplotlib, and QuTiP 5. Install them with

```bash
pip install -r requirements.txt
```

The results in the paper were produced with Python 3.12.3, NumPy 2.5.2, SciPy 1.18.1,
Matplotlib 3.11.1, and QuTiP 5.3.1 (OpenBLAS 0.3.34).

## Contents

| Script | Reproduces | Runtime |
|---|---|---|
| `make_figures.py` | Figs. 1–5 (written to `figs/`) | ~10 s |
| `checks/check_sensitivity.py` | δφ is about ten times more sensitive to the detuning condition than to χ = 2(k − J) (Sec. *Numerical verification*) | ~3 s |
| `table_lindblad.py` | Supplementary, not in the paper: full Lindblad diagnostics on and off the chiral condition | ~20 s |
| `staircase.py` | Supplementary: δφ(t) along the whole evolution. On the chiral condition it takes only the values 0 and ±π, with ±π only in the short windows around the zeros of the overlap (0.07% of the time for N = 3) | ~1 s |
| `checks/` | Extended verification of the analytical results (see below) | ~5 min |

```bash
python make_figures.py                     # all paper figures
python make_figures.py fig3_quantization   # a single figure
cd checks && python check_sensitivity.py
python table_lindblad.py
python staircase.py
```

`make_figures.py` also prints the numbers quoted in the text:

- Fig. 4 (Sec. *Example: two-emitter Tavis-Cummings*): the maximum ray
  infidelity (9.6 × 10⁻⁵), the maximum zero-mode weight |c_Z|² (9.3 × 10⁻⁵,
  ~10⁻⁴ in the text), and the doublet imbalance ||c₊|² − |c₋|²| ≲ 10⁻¹⁵.
- Fig. 3: the distance D_𝒫 from the protected family, at round-off level on the
  chiral condition and of order 10⁻² to 10⁻¹ for δΔ = 0.05 and 0.3.
- Fig. 5: the windows with |δφ| = π for |u⟩ (six windows of 3–5 × 10⁻⁴ T_R),
  which are the isolated points in panel (c).

Two supplementary figures are not part of the default run and are not in the paper:

```bash
python make_figures.py extra_initial_states   # also prints the drift slope of δφ
                                              # (1.3e-5 π per Rabi period, θ = 0.4π,
                                              # quoted in Sec. "States outside P")
python make_figures.py extra_site_energies
```

### Map from figures to functions

| Paper | Function in `make_figures.py` | Method |
|---|---|---|
| Fig. 1 | `fig1_chain` | schematic |
| Fig. 2 | `fig_residual` | symmetric-sector block, exact propagation |
| Fig. 3 | `fig3_quantization` | full Lindblad equation (`qutip.mesolve`): (a) D_𝒫, (b) δφ vs. detuning |
| Fig. 4 | `fig4_ray_deviation` | N = 2 no-jump evolution, panel (b) over two Rabi periods |
| Fig. 5 | `fig5_bargmann` | N = 2 no-jump evolution, panel (c) \|δφ\| |

### `checks/`

Each script is self-contained and is run from inside `checks/`.

- `check_sensitivity.py` (in English): slopes of δφ along D_Δ = Δ − χ(2n − N)
  and D_χ = χ − 2(k − J) at the chiral condition, for N = 2, n = 2 after six
  Rabi periods. The ratio is 11, the "about ten times" of the text, and it is
  the same for J = +0.15 and J = −0.15.

The other three are the original verification scripts used while preparing
the paper. Their comments and output are in Spanish.

- `check_N_emitters.py`: the analytical block against the full QuTiP model,
  the chiral conditions, the scalings of the residual, the spectrum, the
  spin sectors, disorder (block J), and full Lindblad diagnostics (block K).
- `check_N_emitters_part2.py`: the protected family 𝒫 = {ψ : Pψ = ψ*} and its
  invariance under the dissipative flow, the agreement of the pointer state of
  ρ(t) with the no-jump ket, the entanglement on and off the chiral condition,
  and (block P) the staircase of δφ(t).
- `check_dephasing.py`: pure dephasing, thermal excitation at χ = Δ = 0, k = J,
  classical frequency noise and non-protected dissipators. Together with block J
  of `check_N_emitters.py`, it backs Sec. *Scope of the protection*, including
  the statement that for k = 0 the protection survives inhomogeneous couplings,
  decay rates and dephasing rates, but not inhomogeneous emitter frequencies
  (~4 min).

## Numerical notes

- The Lindblad simulations use absolute and relative tolerances of 10⁻¹² and
  10⁻¹⁰. Truncating the cavity at n photons is exact, because the dynamics never
  leaves the blocks with at most n excitations.
- The pointer state is the eigenvector of ρ(t) followed by continuity
  (maximum overlap with the previous step), not the one with the largest
  eigenvalue, because eigenvalues of different excitation blocks cross exactly.
- δφ is computed in the parallel-transport gauge, anchored at ψ₊(0) = ψ₀,
  where arg z = φ. Fig. 5(c) drops the samples at which z vanishes to machine
  precision (|z| < 10⁻¹⁰), where the geometric phase is undefined.
- Membership in the protected family is measured with
  D_𝒫 = (1 − |⟨ψ*|P|ψ⟩|)^{1/2}, which is gauge invariant and stays defined
  where z vanishes.
- On the chiral condition D_𝒫 and δφ are at the level of round-off
  (10⁻¹⁸ to 10⁻¹⁵). Their exact digits depend on the time grid, the library
  versions and the BLAS build, so only their order of magnitude is reproducible.
