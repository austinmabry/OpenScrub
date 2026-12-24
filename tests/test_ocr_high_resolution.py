"""v1.0.101: small text on high-resolution frames and very long lines.

The text finder looked at every frame shrunk to 960 px, so 14 px text on a
4K frame was never found; and a line much longer than the recognizer's
input was squeezed until nothing in it could be read. Both leaked."""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import openscrub  # noqa: E402


def _reader(normal, fine, texts):
    """OnnxOcrBackend with scripted line boxes; texts = {box: text}."""
    be = object.__new__(openscrub.OnnxOcrBackend)
    be.sides = []

    def detect(frame, side=960):
        be.sides.append(side)
        return [b + (0.9,) for b in (normal if side == 960 else fine)]
    be._detect = detect

    def read_box(frame, b, boxes):
        words = [(texts[b], b, 0.9)]
        return [words] * (1 + len(be.SPACE_THRESHOLDS))
    be._read_box = read_box
    return be


def test_fine_pass_only_runs_on_high_resolution_frames():
    a = (10, 10, 200, 30)
    be = _reader([a], [a], {a: "one"})
    be.read(np.zeros((1080, 1920, 3), np.uint8))
    assert be.sides == [960]
    for w, h, side in ((3840, 2160, 1920), (2560, 1440, 1920),
                       (2160, 3840, 1920), (7680, 4320, 3840)):
        be.sides = []
        words = be.read(np.zeros((h, w, 3), np.uint8))
        assert be.sides == [960, side]
        assert [x[0] for x in words] == ["one"] and words.alt == []


def test_fine_pass_adds_missed_lines_and_never_replaces():
    big, small = (10, 10, 900, 60), (2000, 1500, 2150, 1518)
    left, right = (10, 10, 400, 58), (460, 10, 900, 60)
    be = _reader([big], [left, right, small],
                 {big: "merged", left: "left", right: "right",
                  small: "tiny"})
    words = be.read(np.zeros((2160, 3840, 3), np.uint8))
    # the missed line joins the main reading; the different split of the
    # big line is an alternative beside it, not a replacement
    assert [w[0] for w in words] == ["merged", "tiny"]
    assert [[w[0] for w in a] for a in words.alt] == [
        ["left", "right", "tiny"]]


def _long_line(words, h=20, word_w=90, gap=14):
    """A crop of `words` dark blocks separated by blank gaps."""
    w = words * (word_w + gap)
    crop = np.full((h, w, 3), 255, np.uint8)
    for i in range(words):
        x = i * (word_w + gap)
        for k in range(x, x + word_w, 6):     # strokes with letter gaps
            crop[4:16, k:k + 4] = 0
    return crop


def test_long_lines_are_cut_between_words_not_squeezed():
    crop = _long_line(20)
    h, w = crop.shape[:2]
    be = object.__new__(openscrub.OnnxOcrBackend)
    piece = int(0.8 * be.MAX_REC_W * h / 48.0)
    cuts = be._cut_points(crop, piece)
    assert cuts and all(is_gap for _, is_gap in cuts)
    edges = [0] + [x for x, _ in cuts] + [w]
    assert all(0 < b - a <= piece for a, b in zip(edges, edges[1:]))
    for x, _ in cuts:
        assert crop[:, x].min() == 255, "cut went through a word"

    widths = []

    class Rec:                          # one step per 8 px, always blank
        def run(self, _o, feed):
            wide = feed["x"].shape[3]
            widths.append(wide)
            y = np.zeros((1, wide // 8, 4), np.float32)
            y[..., 0] = 0.9
            return [y]
    be.rec, be._rin = Rec(), "x"
    y = be._recognize(crop)
    # every piece keeps its natural scale instead of being squashed...
    assert max(widths) <= be.MAX_REC_W
    assert abs(sum(widths) - 48.0 * w / h) < 8
    # ...and the word gap each cut used up is still a space
    assert int((y.argmax(1) == 3).sum()) == len(cuts)
    # an ordinary line is one inference, exactly as before
    widths.clear()
    be._recognize(crop[:, :400])
    assert widths == [960]


def test_long_line_without_gaps_still_splits():
    be = object.__new__(openscrub.OnnxOcrBackend)
    solid = np.zeros((20, 3000, 3), np.uint8)
    cuts = be._cut_points(solid, 600)
    assert cuts and all(b - a <= 600 for (a, _), (b, _) in
                        zip([(0, 0)] + cuts, cuts + [(3000, 0)]))


def test_all_text_scan_tiles_high_resolution_frames(monkeypatch, tmp_path):
    """The "all text" category must hand 4K frames over in tiles too."""
    seen = []

    class Det:
        def __init__(self, cb=None):
            pass

        def available(self):
            return True

        def find(self, frame, scale=1.0):
            seen.append(frame.shape[1])
            return []
    monkeypatch.setattr(openscrub, "TextRegionDetector", Det)
    src = str(tmp_path / "in.mp4")
    vw = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 10,
                         (3840, 2160))
    if not vw.isOpened():
        pytest.skip("no mp4v encoder")
    for _ in range(3):
        vw.write(np.full((2160, 3840, 3), 200, np.uint8))
    vw.release()
    parser = openscrub.build_parser()
    args = parser.parse_args([src, "--categories", "anytext",
                              "-o", str(tmp_path / "o.mp4"),
                              "--report", str(tmp_path / "r.json")])
    openscrub.run_pipeline(openscrub._prep_args(args, parser))
    assert 3840 in seen and any(w < 2600 for w in seen)


def _model_ready():
    md = openscrub._model_dir()
    return all(os.path.exists(os.path.join(md, f)) for f in (
        "text_detection_ppocrv6_small.onnx",
        "text_recognition_ppocrv6_small.onnx",
        "text_recognition_ppocrv6_small.yml"))


def _found(frame):
    words = openscrub.read_adaptive(openscrub.OnnxOcrBackend("cpu"), frame)
    out = set()
    for ws in [words] + words.alt:
        out |= {d.category for d in openscrub.detect_phi(
            ws, openscrub.group_lines(ws), 0.0, (0, 0), None, None)}
    return out


@pytest.mark.parametrize("size,px,fill", [
    ((3840, 2160), 13, 0),                       # tiny text on 4K
    ((1920, 1080), 14, 0.95)])                   # full-width 1080p line
def test_real_model_small_4k_text_and_long_lines(size, px, fill):
    if not _model_ready():
        pytest.skip("PP-OCR models not downloaded")
    ImageFont = pytest.importorskip("PIL.ImageFont")
    from PIL import Image, ImageDraw
    fonts = os.path.join(os.path.dirname(openscrub.__file__), "assets",
                         "fonts")
    if not os.path.isdir(fonts):
        pytest.skip("fonts not shipped")
    ttf = sorted(f for f in os.listdir(fonts) if f.endswith(".ttf"))[0]
    font = ImageFont.truetype(os.path.join(fonts, ttf), px)
    tail = "jane_doe@example.com SSN 123-45-6789"
    lead = "the update was sent to the whole team on monday " * 12
    while lead and font.getlength(lead + tail) > size[0] * fill:
        lead = lead[:-1]
    im = Image.new("RGB", size, "white")
    ImageDraw.Draw(im).text((20, 300), lead + tail, font=font, fill="black")
    assert {"email", "ssn"} <= _found(np.array(im)[:, :, ::-1].copy())
