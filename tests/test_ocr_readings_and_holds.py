"""Issue #29 (ambiguous word breaks / clipped underscores in the ONNX OCR
engine) and issue #30 (masks held over new content after a screen change),
both reported by yuancheng-ux. All text is synthetic."""
import inspect
import os

import cv2
import numpy as np
import pytest
from rapidfuzz import fuzz

import openscrub

D = openscrub.Detection
FPS = 30


# ---------------------------------------------------------------- issue #29

class _Rec:
    """Stands in for the recognizer session: returns fixed logits and
    remembers the crop widths it was asked to read."""

    def __init__(self, logits):
        self.logits, self.calls = logits, 0

    def run(self, _out, _feed):
        self.calls += 1
        return [self.logits[None]]


def _backend(text, gaps, boxes):
    """An OnnxOcrBackend whose model 'sees' `text`; gaps = {index: space
    probability in the blank step before that character}."""
    chars = sorted(set(text) - {" "})
    be = object.__new__(openscrub.OnnxOcrBackend)
    be.charmap = [""] + chars + [" "]
    n, rows = len(be.charmap), []
    for i, ch in enumerate(text):
        blank = np.full(n, 0.0005, np.float32)
        blank[0], blank[-1] = 0.9, gaps.get(i, 0.0005)
        step = np.full(n, 0.0005, np.float32)
        step[be.charmap.index(ch)] = 0.95
        rows += [blank, step]
    be.rec, be._rin = _Rec(np.array(rows)), "x"
    be._detect = lambda frame: [b + (0.9,) for b in boxes]
    return be


def _detect(words, **kw):
    def one(ws):
        return openscrub.detect_phi(ws, openscrub.group_lines(ws), 0.0,
                                    (0, 0), None, None, **kw)
    found = one(words)
    for alt in words.alt:
        openscrub.add_reading(found, one(alt))
    return found


def test_weak_spaces_inside_a_word_no_longer_hide_an_email():
    """A 0.04 space probability inside a word is over the 0.01 recovery
    threshold: the primary reading shreds the address. The alternatives
    must still carry it whole, and detection must cover all of it."""
    text = "jane.doe@example.com"
    be = _backend(text, {5: 0.04, 13: 0.04, 17: 0.05}, [(20, 20, 420, 50)])
    words = openscrub.read_adaptive(be, np.full((80, 500, 3), 255, np.uint8))
    assert [w[0] for w in words] == ["jane.", "doe@exam", "ple.", "com"]
    assert [w[0] for w in words.alt[0]] == [text]
    assert len(words.alt) == 1            # identical readings are dropped
    hits = [d for d in _detect(words) if d.category == "email"]
    assert [d.text for d in hits] == [text]
    assert hits[0].cbox[0] <= 30 and hits[0].cbox[2] >= 410
    assert be.rec.calls == 1              # nothing drawn below: one inference


def test_primary_reading_keeps_weak_but_real_spaces():
    """The other direction: a real gap can be as weak as 0.02. Dropping
    the eager reading would weld 'SSN 123-45-6789' and lose the SSN."""
    be = _backend("SSN123-45-6789", {3: 0.02}, [(20, 20, 320, 50)])
    words = openscrub.read_adaptive(be, np.full((80, 400, 3), 255, np.uint8))
    assert [w[0] for w in words] == ["SSN", "123-45-6789"]
    assert "ssn" in {d.category for d in _detect(words)}


def test_taller_crop_only_when_something_is_drawn_below_the_line():
    be = _backend("ab", {}, [])
    frame = np.full((200, 300, 3), 255, np.uint8)
    line = (20, 40, 200, 70)
    assert be._tall_bottom(frame, line, [line]) is None       # blank below
    cv2.rectangle(frame, (60, 69), (80, 73), (0, 0, 0), -1)   # underscore
    assert be._tall_bottom(frame, line, [line]) == 79         # +30%
    # never reads into the next line of text
    assert be._tall_bottom(frame, line, [line, (20, 75, 200, 105)]) == 75
    # a line beside it (other column) does not limit it
    assert be._tall_bottom(frame, line, [line, (210, 75, 290, 105)]) == 79


def test_add_reading_only_ever_adds_cover():
    def d(cat, box, text):
        return D(0, 0, box, cat, text, 0.9, (0, 0))
    found = [d("email", (50, 0, 200, 20), "doe@example.com"),
             d("phone", (300, 0, 400, 20), "555-867-5309")]
    openscrub.add_reading(found, [
        d("email", (10, 0, 202, 20), "jane_doe@example.com"),   # wider
        d("phone", (300, 0, 390, 21), "867-5309"),              # narrower
        d("ssn", (300, 0, 400, 20), "123-45-6789")])            # new
    assert [(f.category, f.cbox, f.text) for f in found] == [
        ("email", (10, 0, 202, 20), "jane_doe@example.com"),
        ("phone", (300, 0, 400, 21), "555-867-5309"),
        ("ssn", (300, 0, 400, 20), "123-45-6789")]


def test_email_split_at_a_real_space_is_rejoined():
    def emails(*ws):
        return [d.text for d in _detect(openscrub.OcrWords(ws))
                if d.category == "email"]
    # the recognizer put a space after the "@" / before the dot
    assert emails(("jane_doe@", (10, 0, 150, 30), 0.9),
                  ("example.com", (156, 0, 300, 30), 0.9)) \
        == ["jane_doe@example.com"]
    assert emails(("jane_doe@example", (10, 0, 230, 30), 0.9),
                  (".com", (236, 0, 290, 30), 0.9)) \
        == ["jane_doe@example.com"]
    # other row, or a column away: not one address
    assert emails(("jane_doe@", (10, 0, 150, 30), 0.9),
                  ("example.com", (156, 60, 300, 90), 0.9)) == []
    assert emails(("jane_doe@", (10, 0, 150, 30), 0.9),
                  ("example.com", (400, 0, 540, 30), 0.9)) == []


def test_scan_checks_every_reading():
    src = inspect.getsource(openscrub.run_scan)
    assert "for alt in words.alt:" in src and "words.alt_only()" in src


def test_plain_engines_and_normalization_cover_all_readings():
    class Fake:
        def read(self, frame):
            return openscrub.OcrWords(
                [("123\u201345", (0, 0, 50, 20), 0.9),
                 ("6789", (55, 0, 90, 20), 0.9)],
                [[("123\u201345\u20136789", (0, 0, 90, 20), 0.9)]])
    words = openscrub.read_adaptive(Fake(), np.zeros((40, 200, 3), np.uint8))
    assert words[0][0] == "123-45"
    assert words.alt[0][0][0] == "123-45-6789"
    assert [w[0] for w in words.alt_only()] == ["123-45-6789"]


def test_garbled_primary_read_does_not_end_cover_the_alternative_confirms():
    """merge_detections un-bridges a gap when scans steadily read DIFFERENT
    text there. A stable misread must not count while another reading of
    the same scan still sees the value."""
    def scan(t, alt):
        w = openscrub.OcrWords([("zzqqxx", (10, 10, 100, 30), 0.9)], alt)
        return (t, (0, 0), w)

    def run(alt):
        dets = [D(t, t, (10, 10, 100, 30), "email", "jane_doe@example.com",
                  0.9, (0, 0)) for t in (0.0, 3.0)]
        return openscrub.merge_detections(
            dets, hold=0.8, scans=[scan(1.0, alt), scan(2.0, alt)],
            fuzz=fuzz)
    seen = [[("jane_doe@example.com", (10, 10, 100, 30), 0.9)]]
    assert len(run([])) == 2
    assert len(run(seen)) == 1


def test_real_model_reads_underscored_identifiers():
    md = openscrub._model_dir()
    if not all(os.path.exists(os.path.join(md, f)) for f in (
            "text_detection_ppocrv5_mobile.onnx",
            "text_recognition_ppocrv5_mobile.onnx",
            "text_recognition_ppocrv5_mobile.yml")):
        pytest.skip("PP-OCR models not downloaded")
    ImageFont = pytest.importorskip("PIL.ImageFont")
    from PIL import Image, ImageDraw
    fonts = os.path.join(os.path.dirname(openscrub.__file__), "assets",
                         "fonts")
    ttf = sorted(f for f in os.listdir(fonts) if f.endswith(".ttf"))[0] \
        if os.path.isdir(fonts) else pytest.skip("fonts not shipped")
    im = Image.new("RGB", (900, 220), "white")
    dr = ImageDraw.Draw(im)
    font = ImageFont.truetype(os.path.join(fonts, ttf), 28)
    dr.text((60, 40), "jane_doe@example.com", font=font, fill="black")
    dr.text((60, 130), "wx_demo_009", font=font, fill="black")
    words = openscrub.read_adaptive(openscrub.OnnxOcrBackend("cpu"),
                                    np.array(im)[:, :, ::-1].copy())
    import re
    hits = _detect(words, custom_res=[
        ("exactid", re.compile(r"wx_[A-Za-z0-9_]{4,20}"))])
    assert {"email", "exactid"} <= {d.category for d in hits}, \
        [[w[0] for w in r] for r in [words] + words.alt]


# ---------------------------------------------------------------- issue #30

BOX = (200, 90, 470, 125)
OLD, NEW = "wx demo 009", "Contact us"


def _screen(value):
    f = np.full((240, 640, 3), 255, np.uint8)
    cv2.putText(f, value, (205, 118), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 0, 0), 2, cv2.LINE_AA)
    return f


def _video(path, frames):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                        (640, 240))
    for f in frames:
        w.write(f)
    w.release()
    return str(path)


def _trim(path, words, scan_t=2.0, cum=None, off=(0.0, 0.0)):
    m = D(0.0, 1.8667 + 0.8, BOX, "flexid", OLD, 0.9, (0, 0))
    m.last_seen = 1.8667
    scans = [(1.8667, (0.0, 0.0), openscrub.OcrWords([(OLD, BOX, 0.9)])),
             (scan_t, off, words)]
    n, _ = openscrub.trim_held_tails([m], scans, path, FPS, fuzz, cum)
    return n, m.t_end


def _words(text=NEW, box=BOX, conf=0.95, alt=()):
    return openscrub.OcrWords([(text, box, conf)], alt)


def test_hold_ends_at_a_confirmed_screen_change(tmp_path):
    a, b = _screen(OLD), _screen(NEW)
    p = _video(tmp_path / "cut.mp4", [a] * 58 + [b] * 40)
    n, end = _trim(p, _words())
    assert n == 1
    # frame 57 is the last with the old text: still covered; 58 is not
    assert 57 / FPS <= end + 0.01 < 58 / FPS
    # a hard cut the scroll tracker mistook for a 38 px scroll
    cum = [(0.0, 0.0)] * 58 + [(-38.0, 0.0)] * 40
    box = (BOX[0] + 38, BOX[1], BOX[2] + 38, BOX[3])
    assert _trim(p, _words(box=box), cum=cum, off=(-38.0, 0.0))[0] == 1


def test_hold_is_kept_without_two_witnesses(tmp_path):
    a, b = _screen(OLD), _screen(NEW)
    cut = _video(tmp_path / "cut.mp4", [a] * 58 + [b] * 40)
    full = (0, pytest.approx(2.6667))
    # OCR: unsure, blind, still seeing it (in any reading, anywhere), late
    assert _trim(cut, _words(conf=0.5)) == full
    assert _trim(cut, openscrub.OcrWords()) == full
    assert _trim(cut, _words(alt=[[(OLD, BOX, 0.4)]])) == full
    assert _trim(cut, openscrub.OcrWords(
        [(NEW, BOX, 0.95), (OLD, (20, 200, 180, 230), 0.9)])) == full
    assert _trim(cut, _words(), scan_t=2.9) == full
    # pixels: OCR claims new text but the old text is still on screen
    same = _video(tmp_path / "same.mp4", [a] * 98)
    assert _trim(same, _words()) == full
    # a fade that is not finished by the time of the scan
    mix = [cv2.addWeighted(a, 1 - k / 20, b, k / 20, 0) for k in range(20)]
    fade = _video(tmp_path / "fade.mp4", [a] * 56 + mix + [b] * 22)
    assert _trim(fade, _words()) == full
    # the old text returns inside the hold (a popup that closed)
    back = _video(tmp_path / "back.mp4",
                  [a] * 58 + [b] * 8 + [a] * 6 + [b] * 26)
    assert _trim(back, _words()) == full
