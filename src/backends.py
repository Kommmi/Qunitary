"""Run tomography circuits, save raw counts, and load them again.

Every run is one JSON file, data/<model label>/<run>_shots=<shots>.json, that
holds the model parameters, the run settings and the raw counts of every step.
Loading checks the stored parameters against the ones requested.
"""
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

from .config import REPO
from .tomography import AXES, ensemble_from_counts, tomography_circuits

DATA_DIR = REPO / "data"


# --- saved runs ---------------------------------------------------------------

def run_path(model, run, shots, data_dir=DATA_DIR):
    return Path(data_dir) / model.label() / f"{run}_shots={shots}.json"


def _new_record(model, run, shots, **settings):
    return {"run": run, "params": model.params(), "shots_per_axis": shots,
            "settings": settings, "steps": {}}


def _save(record, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=1))
    temporary.replace(path)


def _read(model, run, shots, data_dir):
    record = json.loads(run_path(model, run, shots, data_dir).read_text())
    if record["params"] != model.params() or record["shots_per_axis"] != shots:
        raise ValueError(f"Saved parameters of {run!r} do not match the request.")
    return record


def has_run(model, run, steps, shots, data_dir=DATA_DIR):
    """True if the initial state (step 0) and steps 1 to `steps` are all saved."""
    if not run_path(model, run, shots, data_dir).exists():
        return False
    saved = _read(model, run, shots, data_dir)["steps"]
    return all(str(n) in saved for n in range(steps + 1))


def load_trajectory(model, run, steps, shots, data_dir=DATA_DIR):
    """Ensembles for steps 1 to `steps` from saved counts. Entry [n - 1] is step n."""
    saved = _read(model, run, shots, data_dir)["steps"]
    return [ensemble_from_counts(saved[str(n)]["counts"], model.L) for n in range(1, steps + 1)]


def load_snapshots(model, run, kicks, shots, data_dir=DATA_DIR):
    """{n: ensemble} at the chosen kicks, from saved counts. Kick 0 is the initial state."""
    saved = _read(model, run, shots, data_dir)["steps"]
    return {n: ensemble_from_counts(saved[str(n)]["counts"], model.L) for n in kicks}


# --- ideal: finite shots, no noise --------------------------------------------

def run_ideal(model, steps, shots, seed=1234, data_dir=DATA_DIR):
    """Noiseless shots on the local Aer simulator, for steps 0 (initial state) to `steps`."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    simulator = AerSimulator(method="statevector")
    record = _new_record(model, "ideal", shots, backend="AerSimulator", seed=seed,
                         date=datetime.now(timezone.utc).isoformat())
    for n in range(steps + 1):
        circuits = tomography_circuits(model, n)
        compiled = transpile([circuits[a] for a in AXES], simulator, optimization_level=0)
        result = simulator.run(compiled, shots=shots, seed_simulator=seed + n).result()
        record["steps"][str(n)] = {
            "counts": {a: dict(result.get_counts(i)) for i, a in enumerate(AXES)}}
    _save(record, run_path(model, "ideal", shots, data_dir))


# --- IonQ cloud simulator -----------------------------------------------------

def ionq_simulator():
    """IonQ cloud simulator. Reads the key from the IONQ_API_KEY environment variable."""
    from qiskit_ionq import IonQProvider

    key = os.getenv("IONQ_API_KEY")
    if not key:
        raise RuntimeError("Set the IONQ_API_KEY environment variable first.")
    return IonQProvider(key).get_backend("simulator")


def run_ionq(model, steps, shots, backend, noise_model="forte-1", data_dir=DATA_DIR):
    """Submit 3 circuits per step to IonQ, for steps 0 (initial state) to `steps`.

    Saves after every step. Steps already in the file are skipped, so an
    interrupted run can be repeated without submitting them again. The date is
    stored with each step because IonQ updates its noise models.
    """
    path = run_path(model, noise_model, shots, data_dir)
    record = (_read(model, noise_model, shots, data_dir) if path.exists()
              else _new_record(model, noise_model, shots, backend="ionq_simulator"))
    for n in range(steps + 1):
        if str(n) in record["steps"]:
            continue
        circuits = tomography_circuits(model, n)
        counts, jobs = {}, {}
        for axis in AXES:
            job = backend.run(circuits[axis], shots=shots, noise_model=noise_model)
            counts[axis] = {k: int(v) for k, v in job.get_counts().items()}
            jobs[axis] = job.job_id()
        record["steps"][str(n)] = {"counts": counts, "job_ids": jobs,
                                   "date": datetime.now(timezone.utc).isoformat()}
        _save(record, path)


def load_notebook_run(folder, noise_model, steps, shots=10_000, L=3):
    """Read the per-axis JSON files written by the original notebook.

    Those files do not record kappa or the initial state, so this cannot check
    that they belong to the model you compare them with.
    """
    warnings.warn("The notebook's files do not store kappa, theta0 or phi0; "
                  "make sure they match your model.", stacklevel=2)
    trajectory = []
    for n in range(1, steps + 1):
        counts = {}
        for axis in AXES:
            name = f"{noise_model}_QKT_kicks={n}_shots={shots}_axis={axis}.json"
            counts[axis] = json.loads((Path(folder) / name).read_text())["distribution"]
        trajectory.append(ensemble_from_counts(counts, L))
    return trajectory
