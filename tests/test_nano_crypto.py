"""Nano (XNO) addresses in the checksum-gated `crypto` recognizer."""
import openscrub

# The Nano network's published genesis and burn accounts.
GENESIS = "nano_3t6k35gi95xu6tergt6p69ck76ogmitsa8mnijtpxm9fkcm736xtoncuohr3"
BURN = "nano_1111111111111111111111111111111111111111111111111111hifc8npp"


def test_nano_checksum():
    assert openscrub._nano_ok(GENESIS)
    assert openscrub._nano_ok(BURN)
    assert openscrub._nano_ok("xrb_" + GENESIS[5:])
    assert not openscrub._nano_ok(GENESIS[:-1] + "4")      # checksum broken
    assert not openscrub._nano_ok("nano_4" + GENESIS[6:])  # pad bits set
    assert not openscrub._nano_ok(GENESIS[:-1])            # too short
    assert not openscrub._nano_ok("btc_" + GENESIS[5:])    # wrong prefix
    for i in range(6, len(GENESIS)):                       # any one typo
        swapped = "1" if GENESIS[i] != "1" else "3"
        assert not openscrub._nano_ok(GENESIS[:i] + swapped + GENESIS[i + 1:]), i


def test_nano_address_is_crypto_only_with_a_valid_checksum():
    words = [
        (GENESIS, (0, 0, 100, 10), 0.9),
        ("to:" + BURN, (0, 20, 100, 30), 0.9),
        (GENESIS[:-1] + "4", (0, 40, 100, 50), 0.9),   # OCR-style misread
        ("nanoseconds", (0, 60, 100, 70), 0.9),
    ]
    dets = openscrub.detect_phi(words, [], 0.0, (0, 0), None, None)
    crypto = sorted(d.text for d in dets if d.category == "crypto")
    assert crypto == sorted([GENESIS, "to:" + BURN]), crypto
