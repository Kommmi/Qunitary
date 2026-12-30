# Projected ensembles as a probe of noise in quantum simulations

How much of the intended unitary dynamics survives when a circuit runs on noisy
hardware, and can entanglement be told apart from noise? The reduced state of one
qubit cannot answer this, because both make it mixed. The projected ensemble can:
entanglement spreads its members apart, while noise shortens them.

## Status

| Part | State |
|---|---|
| Kicked top: exact, ideal | done |
| Kicked top: IonQ Forte-1 noise model | code ready, runs still to be submitted |
| Kicked top: IBM noise model, routed and all-to-all | to do |
| Transverse field Ising model, all runs | to do |
| Validation under known noise, synthesis, appendix | to do |

The results are for noise models, not for device runs.

## Install

    pip install -e ".[dev,ionq]"
    pytest

## Reproduce

Run `notebooks/01_qkt.ipynb`. It reads saved raw counts from `data/` and creates the
ideal ones locally if they are missing.

To submit the Forte-1 runs, set `IONQ_API_KEY` in your environment (never in the repo)
and set `SUBMIT_IONQ = True` in the notebook. That is 60 circuits for each κ. An
interrupted run continues where it stopped.

## Layout

    config/parameters.yaml     agreed parameter values
    docs/notation.md           symbols and definitions
    src/projected_ensembles/
        models.py              exact evolution and circuits
        ensembles.py           projected ensembles, exact ensemble of a state
        tomography.py          measurement circuits, counts to ensembles
        backends.py            run, save and load
        metrics.py             Λ, D, Γ, Γ_dir, η, Γ_agg
        plotting.py            figures and GIFs
    notebooks/  data/  figures/  tests/

## Notes

- IonQ changed its Forte noise model in September 2025 and compiles circuits before
  simulating them, so the gates it runs can differ from the ones submitted. The date of
  every step is saved with the counts.
- Files from the original notebook can be read with `backends.load_notebook_run`.
