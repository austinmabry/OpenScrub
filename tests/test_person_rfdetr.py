"""v1.0.102: RF-DETR as the recommended person model, a lower person
threshold, and unattended download of permissively licensed person models."""

import json
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import openscrub  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Log(openscrub.Callbacks):
    def __init__(self):
        self.lines = []

    def log(self, m):
        self.lines.append(m)


def _logit(p):
    return float(np.log(p / (1 - p)))


def _outputs(items, q=6, m=78):
    """RF-DETR style outputs; items = (coco91 id, score, (cx,cy,w,h))."""
    logits = np.full((1, q, 91), -9.0, np.float32)
    boxes = np.zeros((1, q, 4), np.float32)
    masks = np.full((1, q, m, m), -5.0, np.float32)
    for i, (cid, score, (cx, cy, w, h)) in enumerate(items):
        logits[0, i, cid] = _logit(score)
        boxes[0, i] = (cx, cy, w, h)
        masks[0, i, int((cy - h / 2) * m):int((cy + h / 2) * m),
              int((cx - w / 2) * m):int((cx + w / 2) * m)] = 5.0
    return logits, boxes, masks


@pytest.fixture
def det(monkeypatch):
    monkeypatch.setattr(openscrub.PersonDetector, "resolve_model",
                        classmethod(lambda cls, mp=None: (None, None)))
    return openscrub.PersonDetector(Log())


def test_coco91_ids_line_up_with_the_80_class_names():
    ids = openscrub.COCO91_IDS
    assert len(ids) == 80 == len(openscrub.COCO_NAMES)
    for cid, name in ((1, "person"), (18, "dog"), (37, "sports ball"),
                      (72, "tv"), (73, "laptop"), (77, "cell phone"),
                      (90, "toothbrush")):
        assert openscrub.COCO_NAMES[ids.index(cid)] == name
    assert tuple(ids[c] for c in openscrub.SCREEN_CLASSES) == (72, 73, 77)


def test_decode_keeps_people_and_traces_them(det):
    """A wide frame: the model saw it squeezed to a square, so boxes and
    masks must be stretched back to the frame's real shape."""
    out = _outputs([(1, 0.9, (0.25, 0.5, 0.1, 0.6)),
                    (18, 0.9, (0.7, 0.5, 0.2, 0.2)),      # a dog
                    (1, 0.1, (0.9, 0.5, 0.1, 0.4))])      # below cutoff
    rows = det._decode_rfdetr(*out, 1920, 1080)
    assert len(rows) == 1 and len(rows[0]) == 6
    x1, y1, x2, y2, score, polys = rows[0]
    assert score == pytest.approx(0.9, abs=0.01)
    assert x1 <= 384 and x2 >= 576 and y1 <= 216 and y2 >= 864
    assert x1 > 300 and x2 < 660                 # expansion stays modest
    xs = [x1 + px * (x2 - x1) for pp in polys for px, _ in pp]
    ys = [y1 + py * (y2 - y1) for pp in polys for _, py in pp]
    assert min(xs) == pytest.approx(384, abs=30)
    assert max(xs) == pytest.approx(576, abs=30)
    assert min(ys) == pytest.approx(216, abs=20)
    assert max(ys) == pytest.approx(864, abs=20)


def test_decode_all_classes_for_screens_and_tracking(det):
    out = _outputs([(1, 0.9, (0.25, 0.5, 0.1, 0.6)),
                    (72, 0.8, (0.7, 0.5, 0.2, 0.2))])
    det.want_any = True
    rows = det._decode_rfdetr(*out, 1280, 720)
    assert sorted(r[6] for r in rows) == [0, 62]
    det.want_any = False
    det.rfdetr = True
    det._find_rfdetr = lambda fr: det._decode_rfdetr(*out, 1280, 720)
    got = det.find_classes(np.zeros((720, 1280, 3), np.uint8))
    assert len(got) == 1 and got[0][0] > 700


def test_decode_drops_duplicates_but_not_overlapping_people(det):
    a = (0.30, 0.5, 0.20, 0.6)
    twin = (0.305, 0.5, 0.20, 0.6)               # same person, twice
    behind = (0.36, 0.5, 0.20, 0.6)              # IoU ~0.54: someone else
    rows = det._decode_rfdetr(
        *_outputs([(1, 0.9, a), (1, 0.4, twin), (1, 0.5, behind)]), 1280, 720)
    assert [r[4] for r in rows] == [pytest.approx(0.9, abs=0.01),
                                    pytest.approx(0.5, abs=0.01)]


class _Sess:
    """Fake onnxruntime session."""

    def __init__(self, provider, out):
        self.provider, self.out = provider, out

    def get_providers(self):
        return [self.provider]

    def get_inputs(self):
        class I:
            name, shape = "pixel_values", [1, 3, 312, 312]
        return [I()]

    def run(self, names, feed):
        assert list(feed) == ["pixel_values"]
        assert feed["pixel_values"].shape == (1, 3, 312, 312)
        assert feed["pixel_values"].dtype == np.float32
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


def _load(monkeypatch, tmp_path, gpu, cpu):
    import onnxruntime
    p = tmp_path / "rf.onnx"
    p.write_bytes(b"\x08\x0a pred_boxes \x12 pred_masks")
    monkeypatch.setattr(openscrub, "_ort_session", lambda path: gpu)
    monkeypatch.setattr(onnxruntime, "InferenceSession",
                        lambda *a, **k: cpu)
    log = Log()
    d = openscrub.PersonDetector(log, model_path=str(p))
    return d, "\n".join(log.lines)


def test_gpu_that_disagrees_with_the_cpu_is_not_used(monkeypatch, tmp_path):
    good = _outputs([(1, 0.9, (0.5, 0.5, 0.2, 0.6))])
    bad = tuple(np.zeros_like(x) for x in good)
    nan = tuple(np.full_like(x, np.nan) for x in good)
    cpu = _Sess("CPUExecutionProvider", good)
    for broken in (bad, nan, RuntimeError("no kernel")):
        d, log = _load(monkeypatch, tmp_path,
                       _Sess("DmlExecutionProvider", broken), cpu)
        assert d.available() and d.ort is cpu and d.rfdetr
        assert "can't be trusted" in log
    # the same answer in another query order is still the same answer
    flipped = tuple(x[:, ::-1] for x in good)
    gpu = _Sess("CUDAExecutionProvider", flipped)
    d, log = _load(monkeypatch, tmp_path, gpu, cpu)
    assert d.ort is gpu and "can't be trusted" not in log
    assert d.seg and d.INPUT == 312 and d.tile_input == 640


def test_model_that_cannot_run_is_inactive_and_loud(monkeypatch, tmp_path):
    dead = _Sess("CPUExecutionProvider", RuntimeError("bad graph"))
    d, log = _load(monkeypatch, tmp_path, dead, dead)
    assert not d.available() and d.find(np.zeros((9, 9, 3), np.uint8)) == []
    assert "INACTIVE" in log


def test_yolo_models_still_tile_by_their_own_input(det):
    assert det.tile_input == det.INPUT == 640
    assert not openscrub._is_rfdetr_seg(__file__ + ".missing")


def test_person_threshold_default_and_editor_control():
    import openscrub_web as w
    import zones_ui
    p = openscrub.build_parser()
    assert p.parse_args(["x.mp4"]).person_threshold == 0.25
    assert openscrub.PersonDetector.__init__.__defaults__[2] == 0.25
    page = zones_ui.ZONES_PAGE
    assert 'id="psthr" value="0.25"' in page
    assert 'person_threshold:$("psthr").value.trim()===""?null' in page
    for given, want in ((None, "0.25"), ("", "0.25"), ("x", "0.25"),
                        (float("nan"), "0.25"), (0.4, "0.4"), (0, "0.05"),
                        (5, "0.95")):
        assert w._person_threshold(given) == want


def _job(monkeypatch, tmp_path, *cli):
    """Run a scan with no person model installed; returns fetches, log."""
    calls, log = [], Log()
    monkeypatch.setattr(openscrub.PersonDetector, "resolve_model",
                        classmethod(lambda cls, mp=None: (None, None)))
    monkeypatch.setattr(openscrub.PlateDetector, "resolve_model",
                        classmethod(lambda cls, mp=None: (None, None)))
    monkeypatch.setattr(openscrub, "autofetch_plate_model", lambda cb=None: None)
    monkeypatch.setattr(openscrub, "autofetch_person_model",
                        lambda cb=None: calls.append(1))
    v = str(tmp_path / "c.mp4")
    vw = cv2.VideoWriter(v, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for _ in range(3):
        vw.write(np.full((240, 320, 3), 200, np.uint8))
    vw.release()
    parser = openscrub.build_parser()
    args = parser.parse_args([v, "-o", str(tmp_path / "o.mp4"), "--report",
                              str(tmp_path / "r.json"),
                              "--engine", "tesseract", *cli])
    openscrub.run_pipeline(openscrub._prep_args(args, parser), log)
    return calls, "\n".join(log.lines)


def test_person_model_downloads_only_when_asked_for(monkeypatch, tmp_path):
    # a bare command-line run lists person in its defaults: no download,
    # and the scan still says the category does nothing
    calls, log = _job(monkeypatch, tmp_path)
    assert calls == [] and "'person' category is selected but has" in log
    calls, _ = _job(monkeypatch, tmp_path, "--categories", "qrcode,person")
    assert calls == [1]
    calls, _ = _job(monkeypatch, tmp_path, "--categories", "qrcode,screen")
    assert calls == [1]
    # the user's own choice of file is never substituted
    calls, _ = _job(monkeypatch, tmp_path, "--categories", "qrcode,person",
                    "--person-model", "mine.onnx")
    assert calls == []


def test_only_the_permissive_person_model_is_fetched_unattended(monkeypatch):
    reg = openscrub.load_model_registry("person")
    assert [m["id"] for m in reg if m.get("recommended")] == [
        "rf-detr-seg-nano"]
    assert openscrub.autofetchable_model("person")["id"] == "rf-detr-seg-nano"
    assert "/resolve/main/" not in reg[0]["download_url"]
    # an old per-user registry can list an AGPL model as recommended first
    agpl = dict(reg[1], recommended=True)
    monkeypatch.setattr(openscrub, "load_model_registry",
                        lambda kind="plate": [agpl, reg[0]])
    assert openscrub.autofetchable_model("person")["id"] == "rf-detr-seg-nano"
    monkeypatch.setattr(openscrub, "load_model_registry",
                        lambda kind="plate": [agpl])
    assert openscrub.autofetchable_model("person") is None


def test_old_registry_copy_gets_new_model_and_missing_pins(monkeypatch,
                                                           tmp_path):
    """pip and Windows installs keep their own registry copy."""
    monkeypatch.setattr(openscrub, "install_is_readonly", lambda: True)
    monkeypatch.setattr(openscrub, "user_data_dir", lambda: str(tmp_path))
    for kind in ("person", "plate"):
        d = json.load(open(os.path.join(HERE, kind + "_models.json"),
                           encoding="utf-8"))
        if kind == "person":
            d["models"] = [m for m in d["models"]
                           if m["id"] != "rf-detr-seg-nano"]
            d["models"][0]["recommended"] = True
        else:
            assert all(m["sha256"] for m in d["models"])
            d["models"][1]["sha256"] = ""
            d["models"][2]["sha256"] = "ab" * 32
        (tmp_path / (kind + "_models.json")).write_text(json.dumps(d),
                                                        encoding="utf-8")
    got = openscrub.load_model_registry("person")
    assert [m["id"] for m in got if m.get("recommended")] == [
        "rf-detr-seg-nano"]
    got = openscrub.load_model_registry("plate")
    assert got[1]["sha256"].startswith("2b878b38")       # filled in
    assert got[2]["sha256"] == "ab" * 32                 # never replaced
