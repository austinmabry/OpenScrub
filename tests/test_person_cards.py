"""Review cards for people: tile fragments welded, bodies tracked by outline
and clothing, small/doubtful figures grouped. None of it may uncover a pixel."""
import json
from dataclasses import asdict

import cv2
import numpy as np
import pytest

import openscrub

W, H = 1920, 1080
FULL = (0, 0, W, H)
TOP = (0, 0, 1104, 621)         # the real upper-left / lower-left tiles
LOW = (0, 459, 1104, 1080)
SQUARE = (((0, 0), (1, 0), (1, 1), (0, 1)),)


def _row(x1, y1, x2, y2, conf=0.8, polys=SQUARE, *tail):
    return (x1, y1, x2, y2, conf, polys) + tail


def _cover(rows):
    m = np.zeros((H, W), np.uint8)
    for r in rows:
        for p in r[5]:
            a = np.array([[x * (r[2] - r[0]) + r[0], y * (r[3] - r[1]) + r[1]]
                          for x, y in p])
            cv2.fillPoly(m, [np.round(a).astype(np.int32)], 1)
    return m > 0


def _weld(rows, views):
    return openscrub._weld_views(rows, views, (W, H))


def test_body_cut_by_a_tile_edge_becomes_one_row():
    top, low = _row(300, 200, 420, 621, 0.7), _row(300, 459, 420, 900, 0.9)
    assert openscrub._iou(top[:4], low[:4]) < 0.55     # box NMS kept both
    out = _weld([top, low], [TOP, LOW])
    assert len(out) == 1
    assert out[0][:4] == (300, 200, 420, 900) and out[0][4] == 0.9


def test_welding_never_uncovers_a_pixel():
    rng = np.random.default_rng(4)
    rows, views = [], []
    for k in range(40):
        x, y = rng.integers(0, 900), rng.integers(0, 900)
        w, h = rng.integers(20, 160), rng.integers(30, 170)
        blob = tuple((round(float(a), 4), round(float(b), 4))
                     for a, b in rng.random((6, 2)))
        rows.append(_row(int(x), int(y), int(x + w), int(y + h),
                         float(rng.random()), (blob,)))
        views.append([FULL, TOP, LOW][k % 3])
    out = _weld(rows, views)
    assert len(out) < len(rows)
    grown = cv2.dilate(_cover(out).astype(np.uint8), np.ones((3, 3), np.uint8))
    assert not (_cover(rows) & (grown == 0)).any()


def test_people_separated_in_one_view_are_never_joined():
    # two people side by side, plus a sloppy tile row spanning both of them:
    # it may join one person, never bridge the two
    a, b = _row(300, 500, 400, 610, 0.9), _row(405, 500, 505, 610, 0.9)
    both = _row(300, 500, 505, 610, 0.5)
    out = _weld([a, b, both], [FULL, FULL, TOP])
    assert len(out) == 2


def test_rows_without_outlines_keep_the_old_behaviour():
    rows = {(H, W): [(300, 200, 420, 621, 0.7, ())]}
    find = lambda f: rows.get(f.shape[:2], [])      # noqa: E731
    img = np.zeros((H, W, 3), np.uint8)
    assert openscrub._maybe_tiled(find, img, 640, "auto", weld=True) == \
        openscrub._maybe_tiled(find, img, 640, "auto")


def _look(hue):
    img = np.zeros((200, 80, 3), np.uint8)
    img[:] = cv2.cvtColor(np.uint8([[[hue, 200, 200]]]),
                          cv2.COLOR_HSV2BGR)[0, 0]
    return openscrub._crop_hist(img, (0, 0, 80, 200), SQUARE)


def _det(t, x, y=300, w=80, h=200, conf=0.9, look=None, **kw):
    d = openscrub.Detection(t, t + 0.02, (x, y, x + w, y + h), "person",
                            "person", conf, dense=True, poly=SQUARE,
                            last_seen=t, **kw)
    d._look = look
    return d


def test_crossing_people_do_not_share_a_track():
    red, blue = _look(0), _look(120)
    dets = []
    for i in range(41):
        x1, x2 = 200 + 10 * i, 600 - 10 * i     # meet in the middle, i=20
        dets.append(_det(i / 30, x1, look=red))
        if not 18 <= i <= 22:                   # hidden while crossing
            dets.append(_det(i / 30, x2, look=blue))
    openscrub.assign_dense_tracks(dets)
    worn = {}
    for d in dets:
        worn.setdefault(d.track, set()).add(d._look is red)
    assert all(len(v) == 1 for v in worn.values())


def test_someone_stepping_into_the_same_spot_gets_their_own_track():
    red, blue = _look(0), _look(120)
    dets = [_det(i / 30, 300, look=red if i < 10 else blue)
            for i in range(20)]
    assert openscrub.assign_dense_tracks(dets) == 2


def test_two_people_in_one_frame_get_two_tracks():
    dets = [_det(i / 30, x) for i in range(5) for x in (300, 340)]
    assert openscrub.assign_dense_tracks(dets) == 2


def test_other_dense_categories_track_as_before():
    dets = [openscrub.Detection(i / 30, i / 30 + 0.02, (x, 50, x + 40, 90),
                                "face", "face", 0.9, dense=True)
            for i in range(6) for x in (100 + 4 * i, 700)]
    assert openscrub.assign_dense_tracks(dets) == 2


def _cards(dets, look=None):
    openscrub.assign_dense_tracks(dets)
    return openscrub.person_cards(dets, (W, H), look)


def test_person_seen_again_shares_a_card_only_with_matching_clothes():
    red, blue = _look(0), _look(120)
    for second, cards in ((red, 1), (blue, 2)):
        dets = [_det(i / 30, 300, look=red) for i in range(15)]
        dets += [_det(1.5 + i / 30, 306, look=second) for i in range(15)]
        out, n = _cards(dets)
        assert len(out) == 2                    # still two tracks
        assert n["cards"] == cards


def test_small_and_brief_figures_are_grouped():
    dets = [_det(i / 30, 300) for i in range(20)]               # a person
    dets += [_det(i / 30, 900, w=14, h=30) for i in range(20)]  # tiny
    dets += [_det(0.0, 1500)]                                   # one frame
    out, n = _cards(dets)
    assert n == {"cards": 1, "small": 2, "unsure": 0}


@pytest.mark.parametrize("seen,group", [(True, ""), (False, "unsure"),
                                        (None, "small")])
def test_second_look_only_sorts_doubtful_figures(seen, group):
    asked = []
    dets = [_det(i / 30, 300, conf=0.4) for i in range(20)]
    dets += [_det(i / 30, 900, conf=0.8) for i in range(20)]

    def look(d):
        asked.append(d)
        return seen
    out, _ = _cards(dets, look)
    assert len(asked) == 1 and asked[0].confidence == 0.4
    assert out[dets[0].track][1] == group and out[dets[20].track][1] == ""


def test_second_look_checks_the_right_spot_and_restores_the_threshold(
        tmp_path):
    p = str(tmp_path / "v.avi")
    v = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    for _ in range(10):
        v.write(np.full((480, 640, 3), 90, np.uint8))
    v.release()

    class Det:
        thresh = 0.25
        hit = None

        def find(self, img):
            assert self.thresh == openscrub.LOOK_AGAIN
            h, w = img.shape[:2]
            return [] if self.hit is None else [
                (self.hit[0] * w, self.hit[1] * h, self.hit[2] * w,
                 self.hit[3] * h, 0.3, ())]
    det = Det()
    look = openscrub._second_look(det, p, 30)
    d = _det(0.1, 300, y=150, w=80, h=200, conf=0.4)
    assert look(d) is False
    det.hit = (0.35, 0.15, 0.65, 0.85)          # where the person was
    assert look(d) is True
    det.hit = (0.0, 0.0, 0.2, 0.2)              # a neighbour in the corner
    assert look(d) is False
    assert det.thresh == 0.25


def test_cards_survive_the_report_and_reach_review_blurred(
        tmp_path, monkeypatch):
    dets = [_det(0.0, 300, card=3, group="unsure"), _det(0.0, 900)]
    rows = [dict(asdict(d), enabled=True) for d in dets]
    old = {k: v for k, v in rows[1].items() if k not in ("card", "group")}
    doc = {"detections": rows + [old],
           "render_state": {"fps": 30.0, "cum": [[0, 0]] * 5, "bands": []}}
    p = tmp_path / "r.json"
    p.write_text(json.dumps(doc))
    back, _, _ = openscrub.load_report(str(p))
    assert [(d.card, d.group) for d in back] == \
        [(3, "unsure"), (-1, ""), (-1, "")]      # pre-1.0.102 rows load too

    import openscrub_web as w
    monkeypatch.setitem(w.JOBS, "cards", {"id": "cards"})
    monkeypatch.setattr(w, "_load_job_report", lambda job: doc)
    got = w.app.test_client().get("/api/jobs/cards/detections").get_json()
    assert [(d["card"], d["group"], d["enabled"])
            for d in got["detections"]] == \
        [(3, "unsure", True), (-1, "", True), (-1, "", True)]
