"""Nano (XNO) addresses in the checksum-gated `crypto` recognizer."""
import hashlib

import openscrub

_ALPHABET = "13456789abcdefghijkmnopqrstuwxyz"


def _encode(key):
    """Spec encoder, written independently of openscrub's decoder: 4 zero
    pad bits + the 32-byte public key + its Blake2b-40 digest reversed,
    as 60 base32 characters."""
    chk = hashlib.blake2b(key, digest_size=5).digest()[::-1]
    n = int.from_bytes(key, "big") << 40 | int.from_bytes(chk, "big")
    return "nano_" + "".join(_ALPHABET[n >> 5 * (59 - i) & 31]
                             for i in range(60))


# A synthetic account (fixed made-up key) and the network's published burn
# account, which no one owns: the all-zero key, a known-answer vector.
SYNTH = _encode(bytes(range(32)))
BURN = "nano_1111111111111111111111111111111111111111111111111111hifc8npp"


def _typo(addr):
    """Change the last character: breaks the checksum."""
    return addr[:-1] + ("4" if addr[-1] != "4" else "5")


def test_nano_checksum():
    assert _encode(bytes(32)) == BURN           # encoder matches the network
    assert openscrub._nano_ok(SYNTH)
    assert openscrub._nano_ok(BURN)
    assert openscrub._nano_ok("xrb_" + SYNTH[5:])
    assert not openscrub._nano_ok(_typo(SYNTH))           # checksum broken
    assert not openscrub._nano_ok("nano_4" + SYNTH[6:])   # pad bits set
    assert not openscrub._nano_ok(SYNTH[:-1])             # too short
    assert not openscrub._nano_ok("btc_" + SYNTH[5:])     # wrong prefix
    for i in range(6, len(SYNTH)):                        # any one typo
        swapped = "1" if SYNTH[i] != "1" else "3"
        assert not openscrub._nano_ok(SYNTH[:i] + swapped + SYNTH[i + 1:]), i


def test_nano_address_is_crypto_only_with_a_valid_checksum():
    words = [
        (SYNTH, (0, 0, 100, 10), 0.9),
        ("to:" + BURN, (0, 20, 100, 30), 0.9),
        (_typo(SYNTH), (0, 40, 100, 50), 0.9),   # OCR-style misread
        ("nanoseconds", (0, 60, 100, 70), 0.9),
    ]
    dets = openscrub.detect_phi(words, [], 0.0, (0, 0), None, None)
    crypto = sorted(d.text for d in dets if d.category == "crypto")
    assert crypto == sorted([SYNTH, "to:" + BURN]), crypto


def test_nano_address_still_blurred_without_crypto_selected():
    """Before Nano joined the crypto recognizer the API-key pattern caught
    these addresses. Under the default categories (API keys on, crypto
    off) a verified address must stay blurred, and a misread one too."""
    words = [(SYNTH, (0, 0, 100, 10), 0.9),
             (_typo(SYNTH), (0, 20, 100, 30), 0.9)]
    dets = openscrub.detect_phi(words, [], 0.0, (0, 0), None, None)
    default = set(openscrub.build_parser().parse_args(["x.mp4"])
                  .categories.split(","))
    kept = openscrub.keep_selected(dets, default)
    assert sorted(d.text for d in kept) == sorted([SYNTH, _typo(SYNTH)])
    assert {d.category for d in kept} == {"apikey"}
