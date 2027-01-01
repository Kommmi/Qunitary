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

## Use in Colab

Open `QuantumKickedTop.ipynb` in Colab and run the cells from the top. The first cell clones the repo
and installs everything. After that:

    from src import QKT, backends, exact_trajectory, metrics, plotting

To submit the Forte-1 runs, store your key as a Colab secret named `IONQ_API_KEY` (never in
the repo or in a cell) and follow section 4 of the notebook. Results are saved to Google
Drive, and an interrupted run continues where it stopped.

## Use on your own computer

    git clone https://github.com/Kommmi/Qunitary.git
    cd Qunitary
    pip install -r requirements.txt

Then start Jupyter in the `Qunitary` folder and skip the first cell of the notebook.

## Layout

    config/parameters.yaml     agreed parameter values
    docs/notation.md           symbols and definitions
    src/
        models.py              exact evolution and circuits
        ensembles.py           projected ensembles, exact ensemble of a state
        tomography.py          measurement circuits, counts to ensembles
        backends.py            run, save and load
        metrics.py             Λ, D, Γ, Γ_dir, η, Γ_agg
        plotting.py            figures and GIFs
    QuantumKickedTop.ipynb     kicked top: protocol, runs and metrics

## Notes

- IonQ changed its Forte noise model in September 2025 and compiles circuits before
  simulating them, so the gates it runs can differ from the ones submitted. The date of
  every step is saved with the counts.
- Files from the original notebook can be read with `backends.load_notebook_run`.
