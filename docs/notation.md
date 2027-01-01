# Notation used in the code

ħ = 1. Qubit 0 is the system S; qubits 1 and 2 are the environment E. A tilde marks
anything obtained from a circuit run (ideal, Forte or IBM). Agreed values are in
`config/parameters.yaml`.

## Kicked top

- U = exp[−i(κ/L) J_z²] exp[−iα J_y], with J_a = ½ Σᵢ σᵢᵃ
- Circuit step: R_Y(α) on every qubit, then R_ZZ(κ/L) on every pair. This is exact.
- Initial state |θ₀, φ₀⟩ on every qubit; the default is θ₀ = φ₀ = π/2 (along +y).

## Projected ensemble

- Exact: |Ψ(n)⟩ = Σ_j √p_j |ψ_j⟩|e_j⟩, giving {p_j, ψ_j}
- Implemented: {p̃_j, ρ̃_j}, with ρ̃_j = ½(1 + r̃_j · σ)
- Reduced state: r_S = Σ_j p_j r_j
- Outcomes are written q₁q₂, so j = 1, 2, 3, 4 is 00, 01, 10, 11. Qiskit prints q₂q₁q₀.

## Metrics

| Symbol | Function in `src/metrics.py` | Definition |
|---|---|---|
| Λ | `noise_mixedness` | 1 − Σ_j p̃_j \|r̃_j\| |
| D | `resolved_mixedness` | Σ_j p̃_j \|r̃_j\| − \|r̃_S\| |
| Γ | `total_deviation` | W₁(implemented, exact), full states |
| Γ_dir | `direction_deviation` | as Γ, with every r̃_j rescaled to length 1 |
| η | `survival_score` | 1 − Γ/(π/4) |
| Γ_agg | `aggregate_direction_deviation` | W₁ between directions pooled over all steps |

- Λ + D = 1 − |r̃_S|.
- Ground distance: Bures angle, d = arccos √F.
- Members with |r̃_j| < 0.1 are left out of Γ_dir and Γ_agg. `dropped_weight` reports how much.
- Shot noise can make |r̃_j| slightly larger than 1. Λ and D use the raw lengths, so Λ
  scatters around 0 and can be slightly negative. Γ and `reduced_state_infidelity`
  shorten such vectors to length 1, because fidelity is only defined for physical states.
