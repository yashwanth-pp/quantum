"""Run BB84 protocol benchmarks and write report artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bb84_channel import random_bits_and_bases, prepare_batch, measure_batch, measure_with_aer
from eavesdropper_sim import intercept_resend, monte_carlo_sweep
from sifting_auditor import sift_keys, sample_and_pop_bits, security_status, otp_encrypt, otp_decrypt


def run_case(name, alice_bits, alice_bases, circuits, p_eve, seed, noisy=False):
    rng = np.random.default_rng(seed)
    bob_bases = rng.integers(0, 2, len(alice_bits), dtype=np.uint8)
    channel_circuits = intercept_resend(circuits, p_eve, seed + 1) if p_eve else circuits
    if noisy:
        bob_bits = measure_with_aer(channel_circuits, bob_bases, seed=seed + 2)
    else:
        bob_bits = measure_batch(channel_circuits, bob_bases, seed=seed + 2)
    a_key, b_key, _ = sift_keys(alice_bits, alice_bases, bob_bits, bob_bases)
    a_final, b_final, qber, sample_size = sample_and_pop_bits(
        a_key, b_key, sample_fraction=0.25, seed=seed + 3
    )
    status = security_status(qber)
    return {
        "name": name,
        "qber": qber,
        "status": status,
        "sifted_bits": int(len(a_key)),
        "check_bits_removed": int(sample_size),
        "final_key_bits": int(len(a_final)),
        "bob_key_matches": bool(np.array_equal(a_final, b_final)),
    }, a_final, b_final


def main():
    parser = argparse.ArgumentParser(description="BB84 QKD and eavesdropper detector")
    parser.add_argument("--n", type=int, default=512, help="Number of transmitted qubits (default: 512)")
    parser.add_argument("--seed", type=int, default=2026, help="Reproducibility seed")
    parser.add_argument("--output-dir", default="outputs", help="Directory for generated artifacts")
    args = parser.parse_args()
    if args.n < 32:
        parser.error("--n must be at least 32 for a meaningful sample")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    alice_bits, alice_bases = random_bits_and_bases(args.n, args.seed)
    circuits = prepare_batch(alice_bits, alice_bases)

    cases = [
        ("Ideal channel (no Eve)", 0.0, False),
        ("Partial Eve (p=0.50)", 0.50, False),
        ("Full Eve (p=1.00)", 1.0, False),
        ("Noisy AerSimulator (no Eve)", 0.0, True),
        ("Noisy + full Eve", 1.0, True),
    ]
    summaries = []
    for i, (name, p, noisy) in enumerate(cases):
        summary, _, _ = run_case(name, alice_bits, alice_bases, circuits, p, args.seed + 10 * i, noisy)
        summaries.append(summary)

    print(f"\nBB84 benchmark - N={args.n}, seed={args.seed}")
    print(f"{'Scenario':34} {'QBER':>8} {'Status':>22} {'Sifted':>8} {'Final':>8}")
    print("-" * 86)
    for item in summaries:
        print(f"{item['name']:34} {item['qber']:7.2%} {item['status']:>22} "
              f"{item['sifted_bits']:8d} {item['final_key_bits']:8d}")

    p_values = [0.0, 0.25, 0.50, 0.75, 1.0]
    sweep_results = monte_carlo_sweep(
        circuits,
        alice_bits,
        alice_bases,
        p_values=p_values,
        seed=args.seed + 500,
        trials=5,
    )
    sweep_qber = [sweep_results[p] for p in p_values]

    plt.figure(figsize=(7.5, 4.8))
    plt.plot(p_values, np.array(sweep_qber) * 100, marker="o", linewidth=2)
    plt.axhline(11, linestyle="--", label="11% security threshold")
    plt.xlabel("Eve interception probability")
    plt.ylabel("Observed sifted-key QBER (%)")
    plt.title("BB84: QBER versus intercept-resend probability")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "qber_vs_eve.png", dpi=160)
    plt.close()

    # OTP demo uses the surviving ideal key; remove a whole-byte-safe prefix.
    demo_text = "BB84 secure demo"
    ideal_summary, ideal_a, ideal_b = run_case(
        "OTP source", alice_bits, alice_bases, circuits, 0.0, args.seed + 900
    )
    byte_count = len(demo_text.encode("utf-8"))
    usable = min(len(ideal_a) // 8, byte_count) * 8
    otp_demo = {"plaintext": demo_text, "executed": False}
    if ideal_summary["status"] == "SAFE" and usable >= byte_count * 8 and np.array_equal(ideal_a[:usable], ideal_b[:usable]):
        key = ideal_a[:byte_count * 8]
        encrypted = otp_encrypt(demo_text, key)
        decrypted = otp_decrypt(encrypted, key)
        otp_demo = {
            "plaintext": demo_text,
            "ciphertext_hex": encrypted.hex(),
            "decrypted_text": decrypted,
            "round_trip_success": decrypted == demo_text,
            "executed": True,
        }

    payload = {
        "project": "1M1B Quantum Computing Virtual Internship — Project 14: BB84 QKD",
        "configuration": {"n_qubits": args.n, "seed": args.seed, "security_threshold": 0.11},
        "benchmarks": summaries,
        "qber_sweep": [{"p_eve": p, "qber": q} for p, q in zip(p_values, sweep_qber)],
        "otp_demo": otp_demo,
        "artifacts": ["qber_vs_eve.png", "benchmark_summary.json"],
        "notes": [
            "Finite-size QBER estimates fluctuate around theoretical expectations.",
            "The 11% threshold is an educational Shor-Preskill-style abort rule, not a complete finite-key security proof.",
            "The OTP demo runs only when the sampled ideal key is safe and has enough remaining bits."
        ],
    }
    (out_dir / "benchmark_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nArtifacts written to: {out_dir.resolve()}")
    print(f"OTP demo: {otp_demo.get('round_trip_success', False)}")


if __name__ == "__main__":
    main()
