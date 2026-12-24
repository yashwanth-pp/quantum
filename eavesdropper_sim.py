"""Intercept-resend Eve implementation and Monte Carlo sweep."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler

from bb84_channel import prepare_qubit


def intercept_resend(
    alice_circuits: list[QuantumCircuit],
    p_eve: float,
    seed: int | None = None,
) -> list[QuantumCircuit]:
    """
    Intercept each signal independently with probability p_eve.
    Eve chooses a random Z/X basis, measures once, then prepares a fresh
    state in that basis for Bob. Unintercepted circuits pass through unchanged.
    """
    if not 0.0 <= p_eve <= 1.0:
        raise ValueError("p_eve must be in [0.0, 1.0]")
    rng = np.random.default_rng(seed)
    count = len(alice_circuits)
    intercepted = rng.random(count) < p_eve
    eve_bases = rng.integers(0, 2, count, dtype=np.uint8)
    indices = np.flatnonzero(intercepted)
    resent = [qc.copy() for qc in alice_circuits]

    if len(indices) == 0:
        return resent

    eve_measurements = []
    for i in indices:
        qc = alice_circuits[int(i)].copy()
        if int(eve_bases[i]) == 1:
            qc.h(0)
        qc.measure(0, 0)
        qc.name = f"eve_{int(i)}"
        eve_measurements.append(qc)

    sampler = StatevectorSampler(default_shots=1, seed=int(rng.integers(0, 2**31 - 1)))
    results = sampler.run(eve_measurements, shots=1).result()
    eve_bits = [int(pub.data.c.get_bitstrings()[0]) for pub in results]

    for i, eve_bit in zip(indices, eve_bits):
        resent[int(i)] = prepare_qubit(eve_bit, int(eve_bases[i]), f"eve_resend_{int(i)}")
    return resent


def monte_carlo_sweep(
    alice_circuits: list[QuantumCircuit],
    alice_bits: np.ndarray,
    alice_bases: np.ndarray,
    p_values=(0.0, 0.25, 0.50, 0.75, 1.0),
    seed: int = 1234,
    trials: int = 5,
) -> dict[float, float]:
    """Estimate sifted-key QBER over independent trials for each Eve probability."""
    from bb84_channel import measure_batch

    alice_bits = np.asarray(alice_bits, dtype=np.uint8)
    alice_bases = np.asarray(alice_bases, dtype=np.uint8)
    if len(alice_circuits) != len(alice_bits) or len(alice_bits) != len(alice_bases):
        raise ValueError("circuits, Alice bits, and Alice bases must have equal length")
    if trials <= 0:
        raise ValueError("trials must be positive")

    output = {}
    for probability_index, p in enumerate(p_values):
        p = float(p)
        if not 0.0 <= p <= 1.0:
            raise ValueError("p_values must contain probabilities in [0.0, 1.0]")
        errors = 0
        sifted = 0
        for trial in range(trials):
            trial_seed = seed + probability_index * trials + trial
            rng = np.random.default_rng(trial_seed)
            eve_circuits = intercept_resend(alice_circuits, p, trial_seed + 1)
            bob_bases = rng.integers(0, 2, len(alice_bits), dtype=np.uint8)
            bob_bits = measure_batch(eve_circuits, bob_bases, trial_seed + 2)
            keep = alice_bases == bob_bases
            errors += int(np.count_nonzero(alice_bits[keep] != bob_bits[keep]))
            sifted += int(np.count_nonzero(keep))
        output[p] = errors / sifted if sifted else 0.0
    return output
