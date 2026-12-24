#!/usr/bin/env python3
"""Docker build helper: pre-fetch the auto-downloaded detection models
into the image so first run works offline.

Standalone ON PURPOSE — stdlib only, no openscrub import. The whole point
of this script is Docker layer caching: it is COPY'd and RUN in its own
layer BEFORE the app code is copied, so a release that only changes code
does not invalidate the ~215MB model layer (previously the prefetch lived
inside the app layer and every release re-downloaded every model). The
layer re-builds only when THIS FILE changes — i.e. when a model URL/hash
actually changes.

The (url, sha256, filename) table below MUST stay identical to the
constants in openscrub.py — test_docker_prefetch_matches_engine_pins
fails the suite when they drift.

Usage:  python prefetch_models.py <key> [<key> ...]     (or no args = all)
"""
import hashlib
import os
import sys
import time
import urllib.request

DEST = "/root/.openscrub/models"

# key -> (url, pinned sha256, filename the engine looks for)
MODELS = {
    "yunet": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "face_detection_yunet_2023mar.onnx"),
    "sface": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "main/models/face_recognition_sface/"
        "face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "face_recognition_sface_2021dec.onnx"),
    "vittrack": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
        "main/models/object_tracking_vittrack/"
        "object_tracking_vittrack_2023sep.onnx",
        "2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d",
        "object_tracking_vittrack_2023sep.onnx"),
    "ppdet": (
        "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/"
        "resolve/main/inference.onnx",
        "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
        "text_detection_ppocrv6_small.onnx"),
    "pprec": (
        "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/"
        "resolve/main/inference.onnx",
        "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
        "text_recognition_ppocrv6_small.onnx"),
    "pprec_yml": (
        "https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/"
        "resolve/main/inference.yml",
        "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
        "text_recognition_ppocrv6_small.yml"),
    # the RECOMMENDED plate model (MIT, hash pinned in plate_models.json —
    # this entry is pinned to the registry by the same sync test). Baked in
    # so plate jobs work out of the box (issue #18: a fresh Docker install
    # ran a plate-only scan with no model and found nothing). The filename
    # is the registry id — PlateDetector.resolve_model searches the
    # ~/.openscrub/models cache for <id>.onnx.
    "plate_t640": (
        "https://github.com/ankandrew/open-image-models/releases/download/"
        "assets/yolo-v9-t-640-license-plates-end2end.onnx",
        "c3c1026ca7d0585dd88084d68182dd897113712fa734ae1557ca70174440c076",
        "oim-yolov9-t-640.onnx"),
    # the RECOMMENDED person model (Apache-2.0, pinned to person_models.json
    # by the same sync test), so person/screen work out of the box too
    "person_rfdetr": (
        "https://huggingface.co/Younicorn/rf-detr-seg-nano-ONNX/resolve/"
        "ca884e906b9efdcad02547547202cdad3dd50af7/onnx/model.onnx",
        "c97d7fa779f7d3d94b16cf693904e46db0ff826350d50c65f067d0d3fbad99a8",
        "rf-detr-seg-nano.onnx"),
}


def fetch(url, dest, sha256, tries=8, delay=15):
    """Download + sha256-verify with retries (the opencv_zoo LFS media
    host throws transient quota 404s — same policy as _fetch_model)."""
    for attempt in range(1, tries + 1):
        try:
            tmp = dest + ".part"
            with urllib.request.urlopen(url, timeout=120) as r, \
                    open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            digest = hashlib.sha256(open(tmp, "rb").read()).hexdigest()
            if digest != sha256:
                os.remove(tmp)
                raise RuntimeError(
                    "sha256 mismatch for %s: got %s want %s"
                    % (url, digest, sha256))
            os.replace(tmp, dest)
            print("  ok  %s (%d bytes)" % (dest, os.path.getsize(dest)),
                  flush=True)
            return
        except Exception as e:
            print("  attempt %d/%d failed: %s" % (attempt, tries, e),
                  flush=True)
            if attempt == tries:
                raise
            time.sleep(delay)


def main():
    keys = sys.argv[1:] or list(MODELS)
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        raise SystemExit("unknown model key(s): %s" % ", ".join(unknown))
    os.makedirs(DEST, exist_ok=True)
    for k in keys:
        url, sha, name = MODELS[k]
        print("fetching %s -> %s" % (k, name), flush=True)
        fetch(url, os.path.join(DEST, name), sha)


if __name__ == "__main__":
    main()
