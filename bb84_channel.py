"""Alice/Bob BB84 preparation and measurement primitives."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.primitives import StatevectorSampler


def random_bits_and_bases(n: int, seed: int | None = None):
    """Return independent Alice bits and bases (0=Z, 1=X)."""
    if n <= 0:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, n, dtype=np.uint8), rng.integers(0, 2, n, dtype=np.uint8)


def prepare_qubit(bit: int, basis: int, name: str | None = None) -> QuantumCircuit:
    """Prepare |0>, |1>, |+>, or |-> using the requested encoding convention."""
    if bit not in (0, 1) or basis not in (0, 1):
        raise ValueError("bit and basis must each be 0 or 1")
    qc = QuantumCircuit(1, 1, name=name)
    if bit:
        qc.x(0)
    if basis == 1:
        qc.h(0)
    return qc


def prepare_batch(bits: Sequence[int], bases: Sequence[int]) -> list[QuantumCircuit]:
    if len(bits) != len(bases):
        raise ValueError("bits and bases must have equal length")
    return [prepare_qubit(int(b), int(a), f"alice_{i}") for i, (b, a) in enumerate(zip(bits, bases))]


def measure_batch(
    circuits: Sequence[QuantumCircuit],
    bob_bases: Sequence[int],
    seed: int | None = None,
) -> np.ndarray:
    """Measure a batch with StatevectorSampler, exactly one shot per qubit."""
    if len(circuits) != len(bob_bases):
        raise ValueError("circuits and bob_bases must have equal length")
    measured = []
    for i, (source, basis) in enumerate(zip(circuits, bob_bases)):
        if int(basis) not in (0, 1):
            raise ValueError("bases must be 0 or 1")
        qc = source.copy()
        qc.name = f"bob_{i}"
        if int(basis) == 1:
            qc.h(0)
        qc.measure(0, 0)
        measured.append(qc)

    sampler = StatevectorSampler(default_shots=1, seed=seed)
    if not measured:
        return np.array([], dtype=np.uint8)
    result = sampler.run(measured, shots=1).result()
    return np.asarray(
        [int(pub.data.c.get_bitstrings()[0]) for pub in result],
        dtype=np.uint8,
    )


def measure_with_aer(
    circuits: Sequence[QuantumCircuit],
    bob_bases: Sequence[int],
    seed: int | None = None,
    shots: int = 1,
) -> np.ndarray:
    """Measure a batch on AerSimulator; each circuit is still sampled once."""
    from qiskit_aer import AerSimulator

    if shots != 1:
        raise ValueError("BB84 benchmark uses exactly one shot per qubit circuit")
    if len(circuits) != len(bob_bases):
        raise ValueError("circuits and bob_bases must have equal length")

    measured = []
    for i, (source, basis) in enumerate(zip(circuits, bob_bases)):
        if int(basis) not in (0, 1):
            raise ValueError("bases must be 0 or 1")
        qc = source.copy()
        qc.name = f"aer_bob_{i}"
        if int(basis) == 1:
            qc.h(0)
        qc.measure(0, 0)
        measured.append(qc)
    if not measured:
        return np.array([], dtype=np.uint8)

    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

    noise = NoiseModel()
    gate_error = depolarizing_error(0.01, 1)
    noise.add_all_qubit_quantum_error(gate_error, ["id", "x", "h"])
    readout_error = ReadoutError([[0.99, 0.01], [0.01, 0.99]])
    noise.add_all_qubit_readout_error(readout_error)

    backend = AerSimulator(noise_model=noise)
    compiled = transpile(measured, backend, optimization_level=0, seed_transpiler=seed)
    result = backend.run(compiled, shots=1, memory=True, seed_simulator=seed).result()
    return np.asarray(
        [int(result.get_memory(i)[0][-1]) for i in range(len(compiled))],
        dtype=np.uint8,
    )
