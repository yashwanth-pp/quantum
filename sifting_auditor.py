"""BB84 sifting, check-bit removal, security decision, and OTP helpers."""

from __future__ import annotations

import numpy as np

SECURITY_THRESHOLD = 0.11


def sift_keys(alice_bits, alice_bases, bob_bits, bob_bases):
    arrays = [np.asarray(x, dtype=np.uint8) for x in (alice_bits, alice_bases, bob_bits, bob_bases)]
    if len({len(x) for x in arrays}) != 1:
        raise ValueError("All BB84 arrays must have equal length")
    a_bits, a_bases, b_bits, b_bases = arrays
    indices = np.flatnonzero(a_bases == b_bases)
    return a_bits[indices].copy(), b_bits[indices].copy(), indices


def sample_and_pop_bits(
    alice_key,
    bob_key,
    sample_fraction: float = 0.25,
    seed: int | None = None,
):
    """
    Reveal a random subset of sifted bits to estimate QBER, then remove those
    positions from BOTH keys. Returns (remaining_alice, remaining_bob, qber, sample_size).
    """
    a = np.asarray(alice_key, dtype=np.uint8)
    b = np.asarray(bob_key, dtype=np.uint8)
    if len(a) != len(b):
        raise ValueError("Sifted keys must have equal length")
    if not 0.0 < sample_fraction <= 1.0:
        raise ValueError("sample_fraction must be in (0, 1]")
    k = min(len(a), max(1, int(round(len(a) * sample_fraction))))
    if k == 0:
        raise ValueError("sample_fraction selects no check bits")
    rng = np.random.default_rng(seed)
    sample_indices = np.sort(rng.choice(len(a), size=k, replace=False))
    mismatches = int(np.count_nonzero(a[sample_indices] != b[sample_indices]))
    qber = mismatches / k
    keep = np.ones(len(a), dtype=bool)
    keep[sample_indices] = False
    return a[keep], b[keep], float(qber), k


def security_status(qber: float) -> str:
    if not 0.0 <= qber <= 1.0:
        raise ValueError("QBER must be between 0 and 1")
    return "SAFE" if qber < SECURITY_THRESHOLD else "ABORT / INTRUSION"


def _key_to_bytes(key_bits) -> bytes:
    bits = np.asarray(key_bits, dtype=np.uint8)
    if np.any(bits > 1):
        raise ValueError("Key must contain only 0/1 bits")
    if len(bits) % 8:
        raise ValueError("OTP key length must be a multiple of 8 bits")
    return np.packbits(bits, bitorder="big").tobytes()


def otp_encrypt(plaintext: str, key_bits) -> bytes:
    """Encrypt ASCII/UTF-8 text with a one-time pad; key must be at least as long as text."""
    data = plaintext.encode("utf-8")
    key = _key_to_bytes(key_bits)
    if len(key) < len(data):
        raise ValueError("OTP key is shorter than the plaintext")
    return bytes(x ^ y for x, y in zip(data, key))


def otp_decrypt(ciphertext: bytes, key_bits) -> str:
    key = _key_to_bytes(key_bits)
    if len(key) < len(ciphertext):
        raise ValueError("OTP key is shorter than the ciphertext")
    plain = bytes(x ^ y for x, y in zip(ciphertext, key))
    return plain.decode("utf-8")
