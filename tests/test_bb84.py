import numpy as np
import pytest

from bb84_channel import random_bits_and_bases, prepare_batch, measure_batch
from eavesdropper_sim import intercept_resend
from sifting_auditor import sift_keys, sample_and_pop_bits, otp_encrypt, otp_decrypt, security_status


def _run(n, p_eve, seed):
    alice_bits, alice_bases = random_bits_and_bases(n, seed)
    circuits = prepare_batch(alice_bits, alice_bases)
    eve_circuits = intercept_resend(circuits, p_eve, seed + 1)
    rng = np.random.default_rng(seed + 2)
    bob_bases = rng.integers(0, 2, n, dtype=np.uint8)
    bob_bits = measure_batch(eve_circuits, bob_bases, seed + 3)
    return sift_keys(alice_bits, alice_bases, bob_bits, bob_bases)[:2]


def test_ideal_channel_has_zero_qber():
    a, b = _run(1200, 0.0, 41)
    assert np.array_equal(a, b)
    assert np.mean(a != b) == 0.0


def test_full_intercept_resend_is_about_25_percent_qber():
    a, b = _run(12000, 1.0, 42)
    qber = np.mean(a != b)
    assert 0.21 <= qber <= 0.29


def test_sample_bits_are_popped_from_both_keys():
    a = np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.uint8)
    b = a.copy()
    a_remaining, b_remaining, qber, sample_size = sample_and_pop_bits(
        a, b, sample_fraction=0.25, seed=5
    )
    assert sample_size == 2
    assert len(a_remaining) == len(b_remaining) == 6
    assert np.array_equal(a_remaining, b_remaining)
    assert qber == 0.0


def test_zero_check_bits_are_rejected():
    key = np.array([0, 1, 0, 1], dtype=np.uint8)
    with pytest.raises(ValueError, match="sample_fraction"):
        sample_and_pop_bits(key, key, sample_fraction=0.0, seed=5)


def test_otp_round_trip():
    message = "Quantum keys!"
    key = np.random.default_rng(9).integers(0, 2, len(message.encode()) * 8, dtype=np.uint8)
    ciphertext = otp_encrypt(message, key)
    assert otp_decrypt(ciphertext, key) == message


def test_security_threshold():
    assert security_status(0.10) == "SAFE"
    assert security_status(0.11) == "ABORT / INTRUSION"
