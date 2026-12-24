#!/usr/bin/env python3
"""
openscrub.py — the OpenScrub engine: automatic PII redaction for
videos and screen recordings. Windows + Linux. No name list required.

Detects and blurs 12 categories — names, dates of birth, phone numbers,
SSNs, MRNs, emails, addresses, card numbers, API keys, IP addresses,
license plates, and faces — using OCR + pattern matching, spaCy NER with
heuristic fallbacks, and DNN detectors for faces and plates.

Scroll-aware: blur boxes are anchored in content coordinates and ride
along with the text on every frame; any region that scrolled into view
since the last OCR scan stays covered until it has been scanned. Name
detection needs no list — spaCy PERSON entities, a label heuristic
("Patient:", "Name:", …), and a capitalized-pair fallback stack up, with
an --allow-names file to keep chosen names visible.

Usage (see README.md):
  python openscrub.py recording.mp4
  python openscrub.py recording.mp4 --allow-names providers.txt --preview
"""

import argparse
import copy
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import dataclasses
from dataclasses import dataclass, asdict

import cv2
import numpy as np

VERSION = "1.0.102"

# ----------------------------------------------------------------------------
# OCR backends
# ----------------------------------------------------------------------------

WINDOWS_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
]


class OcrBackend:
    """Returns list of (text, (x1, y1, x2, y2), confidence) for a BGR frame."""

    def read(self, frame):
        raise NotImplementedError

    # extra crop below a line, as a fraction of its height: DB boxes hug
    # the baseline and cut underscores off, which then read as spaces
    TALL_FRAC = 0.30

    def _tall_bottom(self, frame, box, boxes):
        """Bottom edge of a taller crop for this line, or None when nothing
        is drawn below it. Never reaches into a line underneath."""
        x1, y1, x2, y2 = box
        h = y2 - y1
        yb = min(frame.shape[0], y2 + int(round(self.TALL_FRAC * h)))
        for bx1, by1, bx2, _by2 in boxes:
            if by1 > y1 + 0.5 * h and bx1 < x2 and bx2 > x1:
                yb = min(yb, max(y2, by1))
        if yb - y2 < 2:
            return None
        strip = frame[y2:yb, x1:x2]
        # an underscore cut in half already shows below the crop edge; flat
        # background carries no ink and costs no second inference
        return yb if int(np.ptp(strip, axis=1).max()) >= 16 else None


# OCR returns typographic look-alikes for the separators every structured
# pattern expects: en/em dashes, Unicode hyphens and minus signs for "-",
# fraction/division/fullwidth slashes for "/". Sometimes it misreads a
# real hyphen, sometimes the document genuinely uses an en dash — either
# way "123–45–6789" slipped past the SSN, phone, date, card AND custom
# regex patterns (a fail-open leak). Normalize every OCR word before any
# detection sees it. Runs collapse ("-—" -> "-") so a doubled misread
# can't leave an invalid "--" separator. No characters are guessed or
# joined across words. Finding credited to Tuomas Aho (tahv0, issue #22).
_OCR_DASHES = re.compile("[-\u2010-\u2015\u2212\u2e3a\u2e3b\ufe58\ufe63"
                         "\uff0d]+")
_OCR_SLASHES = re.compile("[\u2044\u2215\u29f8\uff0f]")


def normalize_ocr_text(text):
    return _OCR_SLASHES.sub("/", _OCR_DASHES.sub("-", text))


class TesseractBackend(OcrBackend):
    def __init__(self):
        import pytesseract
        self.pt = pytesseract
        if os.name == "nt" and not shutil.which("tesseract"):
            for p in WINDOWS_TESSERACT_PATHS:
                if os.path.exists(p):
                    pytesseract.pytesseract.tesseract_cmd = p
                    break
            else:
                sys.exit("Tesseract not found. Install from "
                         "https://github.com/UB-Mannheim/tesseract/wiki "
                         "or add it to PATH.")

    def read(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        data = self.pt.image_to_data(gray, output_type=self.pt.Output.DICT)
        out = []
        def phi_shaped(t):
            s = t.strip(".,:;()[]")
            return ("@" in t or RE_SSN.search(t) or RE_PHONE.search(t)
                    or RE_DATE.search(t)
                    or sum(ch.isdigit() for ch in s) >= 6)
        for i in range(len(data["text"])):
            txt = normalize_ocr_text(data["text"][i].strip())
            conf = float(data["conf"][i]) if data["conf"][i] not in ("-1", -1) else 0.0
            if not txt:
                continue
            # low-confidence words are normally dropped, but words that are
            # structurally PII-shaped (emails, phones, SSNs, dates, long
            # digit runs) are rescued: a misread MRN is still an MRN
            if conf < 40 and not (conf >= 5 and phi_shaped(txt)):
                continue
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            out.append((txt, (x, y, x + w, y + h), conf / 100.0))
        return out


class PaddleBackend(OcrBackend):
    def __init__(self, device="auto"):
        import logging
        for name in ("paddlex", "paddleocr", "ppocr", "paddle"):
            try:
                logging.getLogger(name).setLevel(logging.ERROR)
            except Exception:
                pass
        import paddleocr
        from paddleocr import PaddleOCR
        ver = getattr(paddleocr, "__version__", "3.0.0")
        try:
            self.v3 = int(str(ver).split(".")[0]) >= 3
        except ValueError:
            self.v3 = True

        # resolve device
        if device == "auto":
            try:
                import paddle
                device = ("gpu" if paddle.device.is_compiled_with_cuda()
                          and paddle.device.cuda.device_count() > 0 else "cpu")
            except Exception:
                device = "cpu"
        self.device = device
        print(f"      paddle device: {self.device}")

        if self.v3:
            # PaddleOCR >= 3.0: new pipeline API. Disable the document
            # preprocessing stages — screen recordings are already flat,
            # upright, and undistorted, so they just cost time.
            # enable_mkldnn=False works around a paddlepaddle 3.x bug on
            # Windows CPU ("ConvertPirAttribute2RuntimeAttribute not
            # support" in onednn_instruction.cc); irrelevant on GPU.
            kwargs = dict(
                lang="en",
                device=self.device,
                use_textline_orientation=False,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
            )
            if self.device == "cpu":
                kwargs["enable_mkldnn"] = False
            try:
                self.ocr = PaddleOCR(**kwargs)
            except (TypeError, ValueError):
                # builds without enable_mkldnn / device args
                kwargs.pop("enable_mkldnn", None)
                kwargs.pop("device", None)
                self.ocr = PaddleOCR(**kwargs)
        else:
            # PaddleOCR 2.x: legacy API
            self.ocr = PaddleOCR(use_angle_cls=False, lang="en",
                                 show_log=False, use_gpu=(self.device == "gpu"))
        # Both are optional extras of newer pipelines, switched off (once,
        # loudly) if this PaddleOCR version doesn't have them.
        self._word_boxes = self.v3
        self._rec = None
        if self.v3:
            try:
                self._rec = self.ocr.paddlex_pipeline.text_rec_model
            except Exception as e:
                self._no_reread(e)
        else:
            self._no_reread(RuntimeError("PaddleOCR 2.x"))

    def _no_reread(self, e):
        self._rec = None
        print("      NOTE: this PaddleOCR version can't re-read a line "
              "(%s: %s) — underscores may be missed, so patterns that "
              "depend on them can miss too." % (type(e).__name__,
                                                str(e)[:120]))

    def _predict(self, frame):
        if self._word_boxes:
            try:
                return list(self.ocr.predict(frame, return_word_box=True)
                            or [])
            except Exception as e:
                # also covers a real inference failure: the plain call
                # below then raises it for the caller to handle
                self._word_boxes = False
                print("      NOTE: PaddleOCR word positions unavailable "
                      "(%s) — using wider estimated word boxes."
                      % type(e).__name__)
        return list(self.ocr.predict(frame) or [])

    def _lines(self, frame):
        """Yield (text, x1, y1, x2, y2, conf, spans) line-level results,
        either API. spans: [(token, x_start, x_end), ...] when the pipeline
        reports where each token sits, else None."""
        if self.v3:
            for res in self._predict(frame):
                texts = res.get("rec_texts") or []
                scores = res.get("rec_scores")
                polys = res.get("rec_polys")
                boxes = res.get("rec_boxes")
                toks = res.get("text_word")
                regs = res.get("text_word_region")
                for i, txt in enumerate(texts):
                    conf = (float(scores[i]) if scores is not None
                            and i < len(scores) else 1.0)
                    spans = None
                    try:
                        if len(toks[i]) == len(regs[i]):
                            spans = [(t, float(min(q[0] for q in r)),
                                      float(max(q[0] for q in r)))
                                     for t, r in zip(toks[i], regs[i])]
                    except (TypeError, IndexError, ValueError):
                        spans = None
                    if polys is not None and i < len(polys):
                        xs = [p[0] for p in polys[i]]
                        ys = [p[1] for p in polys[i]]
                        yield (txt, min(xs), min(ys), max(xs), max(ys), conf,
                               spans)
                    elif boxes is not None and i < len(boxes):
                        b = boxes[i]
                        yield txt, b[0], b[1], b[2], b[3], conf, spans
        else:
            result = self.ocr.ocr(frame, cls=False)
            if not result or result[0] is None:
                return
            for line in result[0]:
                box, (txt, conf) = line
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                yield (txt, min(xs), min(ys), max(xs), max(ys), float(conf),
                       None)

    @staticmethod
    def _split_line(txt, box, conf, spans):
        """One recognized line -> per-word boxes (pure, unit-tested).

        With `spans` each word gets its true x-range. The recognizer
        reports where a character PEAKS, not its edges, so a word is
        widened by up to half a line height, but only into the gap beside
        it. Without usable spans the line is divided by character count,
        which drifts by up to 0.74 of the font size in proportional fonts
        (measured: the end of a surname stayed readable), so those boxes
        are widened further, neighbours or not — fail closed."""
        x1, y1, x2, y2 = (float(v) for v in box)
        words = txt.split()
        if not words:
            return []
        h = max(1.0, y2 - y1)
        placed = []
        if spans:
            cur = None
            for tok, a, b in spans:
                for piece in re.findall(r"\s+|\S+", tok):
                    if piece.isspace():
                        cur = None
                    elif cur is None:
                        cur = [piece, a, b]
                        placed.append(cur)
                    else:
                        cur[0] += piece
                        cur[1], cur[2] = min(cur[1], a), max(cur[2], b)
        out = []
        if [p[0] for p in placed] == words:
            for k, (w, a, b) in enumerate(placed):
                lo = placed[k - 1][2] if k else x1
                hi = placed[k + 1][1] if k + 1 < len(placed) else x2
                wa = min(a, max(lo, a - 0.5 * h)) if k else min(a, x1)
                wb = (max(b, min(hi, b + 0.5 * h)) if k + 1 < len(placed)
                      else max(b, x2))
                out.append((w, (int(wa), int(y1), int(wb), int(y2)), conf))
            return out
        total = sum(len(w) for w in words) + (len(words) - 1)
        slack = 0.6 * h if len(words) > 1 else 0.0
        cursor = x1
        for w in words:
            nxt = cursor + (x2 - x1) * (len(w) + 1) / max(total, 1)
            out.append((w, (int(max(x1, cursor - slack)), int(y1),
                            int(max(min(nxt, x2), min(x2, nxt + slack))),
                            int(y2)), conf))
            cursor = nxt
        return out

    def _reread(self, frame, lines):
        """{line index: (text, conf, spans)} for the lines that have
        something drawn below their box — usually an underscore the tight
        crop cut off (issue #29) — read again from a taller crop."""
        if self._rec is None:
            return {}
        H, W = frame.shape[:2]
        boxes = [(max(0, int(ln[1])), max(0, int(ln[2])),
                  min(W, int(ln[3])), min(H, int(ln[4]))) for ln in lines]
        idx, crops = [], []
        for k, b in enumerate(boxes):
            if b[2] - b[0] < 6 or b[3] - b[1] < 6:
                continue
            yb = self._tall_bottom(frame, b, boxes)
            if yb is not None:
                idx.append(k)
                crops.append(frame[b[1]:yb, b[0]:b[2]].copy())
        if not crops:
            return {}
        out = {}
        try:
            kw = {"return_word_box": True} if self._word_boxes else {}
            for k, res in zip(idx, list(self._rec(crops, **kw))):
                txt, conf, spans = res["rec_text"], res["rec_score"], None
                if not isinstance(txt, str):
                    txt, info = txt
                    steps, toks, cols = info[0], info[1], info[2]
                    x0 = boxes[k][0]
                    cell = (boxes[k][2] - x0) / max(1.0, float(steps))
                    if [len(t) for t in toks] == [len(c) for c in cols]:
                        spans = [(ch, x0 + c * cell, x0 + (c + 1) * cell)
                                 for t, cs in zip(toks, cols)
                                 for ch, c in zip(t, cs)]
                out[k] = (txt, float(conf), spans)
        except Exception as e:
            self._no_reread(e)
            return {}
        return out

    def read(self, frame):
        """OcrWords: Paddle's own reading, plus — when any line has ink
        below its box — one alternative with those lines re-read taller."""
        lines = [ln for ln in self._lines(frame) if ln[0].strip()]
        again = self._reread(frame, lines)
        primary, alt, differs = [], [], False
        for k, (txt, x1, y1, x2, y2, conf, spans) in enumerate(lines):
            box = (x1, y1, x2, y2)
            # _ascii_forms maps 1:1, so token positions stay aligned
            sp = spans and [(_ascii_forms(t), a, b) for t, a, b in spans]
            first = self._split_line(_ascii_forms(txt), box, conf, sp)
            primary.extend(first)
            t2, c2, s2 = again.get(k, (txt, conf, None))
            if t2.split() == txt.split() or not t2.strip():
                alt.extend(first)
                continue
            differs = True
            s2 = s2 and [(_ascii_forms(t), a, b) for t, a, b in s2]
            alt.extend(self._split_line(_ascii_forms(t2), box, c2, s2))
        return OcrWords(primary, [alt] if differs else [])


class OcrWords(list):
    """One frame's OCR words [(text, box, conf), ...] — a plain list to
    every consumer — plus `alt`: complete ALTERNATIVE readings of the same
    frame, for engines whose word breaks are ambiguous (see
    OnnxOcrBackend.read). Detection runs over every reading and unions the
    hits, so an alternative can only ever ADD coverage."""

    def __init__(self, words=(), alt=()):
        super().__init__(words)
        self.alt = list(alt)

    def mapped(self, fn):
        """fn applied to every word of every reading."""
        return OcrWords([fn(w) for w in self],
                        [[fn(w) for w in a] for a in self.alt])

    def alt_only(self):
        """Words that appear only in the alternative readings."""
        seen, out = {(w[0], tuple(w[1])) for w in self}, []
        for a in self.alt:
            for w in a:
                k = (w[0], tuple(w[1]))
                if k not in seen:
                    seen.add(k)
                    out.append(w)
        return out


def read_adaptive(ocr, frame, mode="auto"):
    """OCR the frame (every engine) and normalize look-alike separators —
    the single point where OCR text enters detection. Returns OcrWords."""
    words = _read_adaptive_raw(ocr, frame, mode)
    if not isinstance(words, OcrWords):
        words = OcrWords(words)
    return words.mapped(lambda w: (normalize_ocr_text(w[0]), w[1], w[2]))


def _read_adaptive_raw(ocr, frame, mode="auto"):
    """OCR the frame; if the text is small (median word height < 15 px) or
    mode is 'on', re-OCR at 2x and keep whichever pass found more words.
    Upscaling helps small UI fonts but can hurt large text, so it's applied
    adaptively rather than blindly."""
    words = ocr.read(frame)
    if mode == "off":
        return words
    heights = sorted(b[3] - b[1] for _, b, _ in words) or [99]
    small = heights[len(heights) // 2] < 15
    if mode == "on" or small:
        # scale up for small text, but cap the result at ~4000 px on the
        # longest side — PaddleOCR resizes anything larger straight back
        # down, so exceeding it is pure waste
        scale = min(2.0, 4000.0 / max(frame.shape[:2]))
        if scale < 1.2:
            return words   # already near the cap: upscaling can't help
        big = cv2.resize(frame, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_CUBIC)
        w2 = ocr.read(big)
        if not isinstance(w2, OcrWords):
            w2 = OcrWords(w2)
        w2 = w2.mapped(lambda w: (w[0], tuple(v / scale for v in w[1]), w[2]))
        if len(w2) > len(words):
            return w2
    return words


def _ocr_selftest(backend):
    """One tiny inference at startup. GPU/cuDNN/driver failures surface at
    the first real kernel launch, not at import — so exercise a kernel HERE,
    where we can still fall back, instead of letting the first scan of a
    real job crash (seen: CUDNN error 5003 on a Paddle-GPU container)."""
    img = np.full((64, 256, 3), 255, np.uint8)
    cv2.putText(img, "TEST 123", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 0), 2)
    backend.read(img)                    # must simply not raise
    return backend


def make_ocr(engine, device="auto"):
    if engine == "tesseract":
        return TesseractBackend()
    # PaddleOCR first for auto/paddle: only the CUDA image installs it, so
    # on NVIDIA this keeps the GPU PaddleOCR path; on the Intel/CPU/Windows
    # builds the import fails and we drop straight to the ONNX engine below
    # (the SAME PP-OCR models, no paddlepaddle, GPU via OpenVINO/CUDA).
    if engine in ("auto", "paddle"):
        try:
            return _ocr_selftest(PaddleBackend(device=device))
        except Exception as e:
            print("      PaddleOCR unavailable: %s: %s"
                  % (type(e).__name__, str(e)[:200]))
            if engine == "paddle" and device != "cpu":
                try:
                    print("      retrying PaddleOCR on CPU "
                          "(GPU/cuDNN/driver problems are the usual cause)…")
                    return _ocr_selftest(PaddleBackend(device="cpu"))
                except Exception as e2:
                    print("      PaddleOCR on CPU also failed: %s"
                          % str(e2)[:150])
    if engine in ("auto", "onnx", "paddle"):
        try:
            return _ocr_selftest(OnnxOcrBackend(device=device))
        except Exception as e:
            print("      ONNX PP-OCR unavailable: %s: %s"
                  % (type(e).__name__, str(e)[:200]))
    print("      falling back to Tesseract — the job continues on CPU OCR."
          + (" (--engine %s requested but not usable here)" % engine
             if engine in ("paddle", "onnx") else ""))
    return TesseractBackend()


# ----------------------------------------------------------------------------
# Regex PII detectors
# ----------------------------------------------------------------------------

RE_DATE = re.compile(
    r"""(?ix)\b(
        \d{1,2}[/\-.]\d{1,2}[/\-.](?:\d{4}|\d{2})
      | (?:19|20)\d{2}[/\-.]\d{1,2}[/\-.]\d{1,2}
      | (?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+(?:19|20)\d{2}
    )\b"""
)
RE_PHONE = re.compile(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")
RE_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# --- structured-PII recognizers (Presidio-style: pattern + CHECKSUM, so
# a match is near-certain, never a lucky number). All three categories
# are selectable but NOT in the CLI default list.
RE_IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
RE_ROUTING = re.compile(r"\b\d{9}\b")
RE_SWIFT = re.compile(r"\b[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b")
RE_BTC = re.compile(r"\b[13][a-km-zA-HJ-NP-Z1-9]{25,34}\b")
RE_BECH32 = re.compile(r"\b(?:bc1|tb1)[ac-hj-np-z02-9]{25,60}\b")
RE_ETH = re.compile(r"\b0x[a-fA-F0-9]{40}\b")
RE_NANO = re.compile(r"\b(?:nano|xrb)_[13][13-9a-km-uw-z]{59}\b")
# machine-readable zone lines (passports/ID cards): long unspaced
# uppercase runs with the telltale "<" fillers
RE_MRZ = re.compile(r"[A-Z0-9<]{24,}")
# ISO-3166 alpha-2 codes — SWIFT positions 5-6 must be a real country,
# which is what separates a BIC from any 8-letter CAPS word
_ISO_CC = set(("AD AE AF AG AI AL AM AO AQ AR AS AT AU AW AX AZ BA BB BD"
               " BE BF BG BH BI BJ BL BM BN BO BQ BR BS BT BV BW BY BZ CA"
               " CC CD CF CG CH CI CK CL CM CN CO CR CU CV CW CX CY CZ DE"
               " DJ DK DM DO DZ EC EE EG EH ER ES ET FI FJ FK FM FO FR GA"
               " GB GD GE GF GG GH GI GL GM GN GP GQ GR GS GT GU GW GY HK"
               " HM HN HR HT HU ID IE IL IM IN IO IQ IR IS IT JE JM JO JP"
               " KE KG KH KI KM KN KP KR KW KY KZ LA LB LC LI LK LR LS LT"
               " LU LV LY MA MC MD ME MF MG MH MK ML MM MN MO MP MQ MR MS"
               " MT MU MV MW MX MY MZ NA NC NE NF NG NI NL NO NP NR NU NZ"
               " OM PA PE PF PG PH PK PL PM PN PR PS PT PW PY QA RE RO RS"
               " RU RW SA SB SC SD SE SG SH SI SJ SK SL SM SN SO SR SS ST"
               " SV SX SY SZ TC TD TF TG TH TJ TK TL TM TN TO TR TT TV TW"
               " TZ UA UG UM US UY UZ VA VC VE VG VI VN VU WF WS YE YT ZA"
               " ZM ZW").split())


def _iban_ok(s):
    """IBAN mod-97 == 1 (ISO 13616) — near-zero false positives."""
    s = s.upper()
    if s[:2] not in _ISO_CC:
        return False
    r = s[4:] + s[:4]
    n = "".join(str(int(c, 36)) for c in r)
    return int(n) % 97 == 1


def _aba_ok(d):
    """US bank routing number checksum (ABA)."""
    if len(d) != 9 or not d.isdigit():
        return False
    w = (3, 7, 1, 3, 7, 1, 3, 7, 1)
    return sum(int(c) * x for c, x in zip(d, w)) % 10 == 0 and d[0] in "01123"


_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def _btc_ok(s):
    """Base58Check: decode + double-sha256 checksum — a legacy BTC
    address either verifies exactly or it is not an address."""
    n = 0
    for c in s:
        i = _B58.find(c)
        if i < 0:
            return False
        n = n * 58 + i
    raw = n.to_bytes(25, "big")
    chk = hashlib.sha256(hashlib.sha256(raw[:-4]).digest()).digest()[:4]
    return raw[-4:] == chk


_NANO32 = "13456789abcdefghijkmnopqrstuwxyz"


def _nano_ok(s):
    """Nano (XNO) account: nano_/xrb_ + 60 base32 chars holding 4 zero
    pad bits, the 32-byte public key and a 5-byte checksum, which is the
    Blake2b-40 digest of the key in reverse byte order."""
    pre, _, body = s.partition("_")
    if pre not in ("nano", "xrb") or len(body) != 60:
        return False
    n = 0
    for c in body:
        i = _NANO32.find(c)
        if i < 0:
            return False
        n = n << 5 | i
    if n >> 296:
        return False
    key = (n >> 40).to_bytes(32, "big")
    chk = (n & ((1 << 40) - 1)).to_bytes(5, "big")
    return hashlib.blake2b(key, digest_size=5).digest()[::-1] == chk


def _mrz_ok(s):
    """MRZ heuristic: unspaced uppercase run with several '<' fillers
    and a plausible document-line shape."""
    return len(s) >= 20 and s.count("<") >= 4 and not s.strip("<").isdigit()
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
# API keys / tokens / secrets: common pref'd shapes + long high-entropy blobs.
RE_APIKEY = re.compile(r"""(?x)
    \b(?:
        sk-[A-Za-z0-9]{20,}                      # OpenAI-style
      | gh[pousr]_[A-Za-z0-9]{20,}               # GitHub tokens
      | xox[baprs]-[A-Za-z0-9-]{10,}             # Slack
      | AKIA[0-9A-Z]{16}                         # AWS access key id
      | AIza[0-9A-Za-z_\-]{35}                   # Google API key
      | ya29\.[0-9A-Za-z_\-]+                    # Google OAuth
      | eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}  # JWT
      | (?:api[_-]?key|secret|token|bearer)[=:\s"']{1,3}[A-Za-z0-9_\-]{16,}
    )\b""")
# generic high-entropy blob (>=32 chars) — but only if it mixes letters AND
# digits, so ordinary long words don't trip it.
RE_APIKEY_GENERIC = re.compile(r"\b(?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])[A-Za-z0-9_\-]{32,}\b")
# Credit/debit card: 13-19 digits, optionally split by spaces or hyphens in
# groups. Major-brand prefixes keep it specific; the Luhn checksum below
# rejects random number strings (dates, IDs, phone runs) that happen to match.
RE_CARD = re.compile(r"""(?x)
    \b(?:
        4\d{3}                                   # Visa
      | 5[1-5]\d{2} | 2(?:2[2-9]\d|[3-6]\d\d|7[01]\d|720)  # Mastercard
      | 3[47]\d{2}                               # Amex (15 digits)
      | 6(?:011|5\d\d|4[4-9]\d)                  # Discover
      | 3(?:0[0-5]|[68]\d)\d                     # Diners
    )[ -]?\d{4}[ -]?\d{4}[ -]?\d{1,4}\b""")


def _luhn_ok(digits):
    """Luhn checksum: real card numbers pass; random digit runs almost never
    do (1-in-10 by chance, and the brand-prefix gate removes most of those)."""
    if not (13 <= len(digits) <= 19):
        return False
    total, alt = 0, False
    for ch in reversed(digits):
        d = ord(ch) - 48
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0
# IPv4 (validated octets) and obvious IPv6.
RE_IP = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
    r"|\b(?:[A-Fa-f0-9]{1,4}:){2,7}[A-Fa-f0-9]{1,4}\b")
# Street address: a leading number, then words, ending in a street-type
# suffix (with or without a trailing abbreviation dot). Also matches secondary
# unit designators. Case-insensitive.
RE_STREET = re.compile(r"""(?ix)
    \b\d{1,6}\s+
    (?:[NSEW]\.?\s+|(?:north|south|east|west)\s+)?
    [A-Za-z0-9.'\-]+(?:\s+[A-Za-z0-9.'\-]+){0,4}?\s+
    (?:st|street|ave|avenue|blvd|boulevard|rd|road|dr|drive|ln|lane|ct|court|
       cir|circle|way|pl|place|ter|terrace|pkwy|parkway|hwy|highway|trl|trail|
       loop|pike|row|run|path|crossing|xing|square|sq)\.?
    (?:\s+(?:apt|apartment|suite|ste|unit|bldg|building|fl|floor|rm|room)\.?\s*
       \#?\s*\w+)?
    \b""")
# City, ST 12345  (the classic last line of a US address)
RE_CITYSTATEZIP = re.compile(
    r"(?i)\b[A-Za-z.\-]+(?:\s+[A-Za-z.\-]+)*,\s*"
    r"(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|"
    r"MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|"
    r"VA|WA|WV|WI|WY)\s+\d{5}(?:-\d{4})?\b")
# Secondary unit line on its own (address continuation):  "Apt 4B", "Suite 200"
RE_UNIT_LINE = re.compile(
    r"(?i)^\s*(?:apt|apartment|suite|ste|unit|bldg|building|fl|floor|rm|room|"
    r"#)\.?\s*\#?\s*\w+\s*$")
# A bare 5-digit (or ZIP+4) on its own line — a wrapped ZIP continuation.
RE_ZIP_LINE = re.compile(r"^\s*\d{5}(?:-\d{4})?\s*$")
# "City, ST" with the ZIP wrapped to the next line (continuation only).
RE_CITYSTATE_NOZIP = re.compile(
    r"(?i)^[A-Za-z.\-]+(?:\s+[A-Za-z.\-]+)*,\s*"
    r"(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|"
    r"MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|"
    r"VA|WA|WV|WI|WY)\s*$")
# Standalone ZIP+4 or 5-digit ZIP with a ZIP label nearby is weak on its own;
# we rely on the specific patterns above to avoid noise.

# Generic MRN token shape: a standalone 6-10 digit run, optionally with a
# short letter prefix (chart/system codes). detect_phi additionally requires
# a nearby id-ish label (mrn/record/acct/chart) OR 7+ digits, so it stays
# conservative. The 'mrn' ID-number category is BRING-YOUR-OWN-PATTERN:
# --mrn-regex defaults to empty and the category is inactive until the
# user supplies a regex for their identifier format (record numbers,
# claim numbers, account numbers…). RE_MRN_DEFAULT survives only as the
# documented example pattern.
RE_MRN_DEFAULT = r"^[A-Za-z]{0,3}\d{6,10}$"
RE_MRN_LABEL = re.compile(r"(?i)\b(mrn|med(?:ical)?\s*rec(?:ord)?|acct|account|chart)\b")
RE_NAME_LABEL = re.compile(
    r"(?i)\b(patient|name|pt|member|insured|guarantor|subscriber|responsible\s*party)\s*[:#\-]"
)

# Words that should never be treated as names (UI chrome, medical/scheduling
# vocab). Lowercase. Extend freely — over-including here only reduces
# false-positive blur, never PII leakage, because real names still hit the
# label heuristic and NER.
STOPWORDS = {
    "patient", "patients", "name", "date", "birth", "phone", "chart", "home",
    "search", "provider", "appointment", "appointments", "visit", "visits",
    "office", "note", "notes", "history", "medications", "medication",
    "allergies", "allergy", "insurance", "today", "new", "open", "save",
    "cancel", "print", "close", "edit", "view", "help", "file", "clinic",
    "schedule", "mohs", "consult", "biopsy", "pathology", "derm",
    "dermatology", "results", "follow", "followup", "exam", "skin", "lesion",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december", "morning",
    "afternoon", "refill", "request", "prior", "auth", "authorization",
    "pending", "review", "approved", "denied", "sent", "received", "inbox",
    "status", "active", "established", "est", "check", "checkout", "checkin",
    "room", "waiting", "billing", "claims", "settings", "admin", "user",
    "logout", "dashboard", "reports", "tasks", "messages", "fax", "faxes",
    "little", "rock", "clinton", "russellville", "west", "pinnacle",
    "suite", "street", "drive", "avenue", "road", "blvd",
    "am", "pm", "min", "mins", "hr", "hrs", "yes", "no",
}

HONORIFICS = {"mr", "mrs", "ms", "miss", "mx"}


# ----------------------------------------------------------------------------
# Line reconstruction (word boxes -> text lines with char->box mapping)
# ----------------------------------------------------------------------------

def group_lines(words):
    """Group OCR word boxes into lines. Returns list of dicts:
    {text, words: [(word, box, conf, char_start, char_end)]}"""
    if not words:
        return []
    # Sweep words left-to-right and chain each onto the line whose
    # RIGHTMOST member's y-center is within 0.7x line height. Comparing to
    # the local neighbour (not the line's average y) makes grouping follow
    # tilted text: on a 2.5deg-rotated page the two ends of one text row
    # differ by ~50px — far more than a line height — so an average-y band
    # seeded at one end rejected words at the other ('Marguerite' was
    # orphaned from 'Vandersloot' and the name went undetected on the
    # rotated benchmark), while adjacent words shear by only ~1px per 25px
    # of gap and always chain.
    items = sorted(words, key=lambda w: (w[1][0], (w[1][1] + w[1][3]) / 2))
    lines = []
    for w in items:
        yc = (w[1][1] + w[1][3]) / 2
        h = max(w[1][3] - w[1][1], 1)
        best = None
        best_gap = None
        for ln in lines:
            m = ln["raw"][-1]                       # rightmost so far
            myc = (m[1][1] + m[1][3]) / 2
            mh = max(m[1][3] - m[1][1], 1)
            if abs(yc - myc) < 0.7 * max(h, mh):
                gap = w[1][0] - m[1][2]
                if best is None or gap < best_gap:
                    best, best_gap = ln, gap
        if best is not None:
            best["raw"].append(w)
            best["h"] = max(best["h"], h)
        else:
            lines.append({"raw": [w], "yc": yc, "h": h})
    lines.sort(key=lambda ln: sum((m[1][1] + m[1][3]) / 2
                                  for m in ln["raw"]) / len(ln["raw"]))
    out = []
    for ln in lines:
        ln["raw"].sort(key=lambda w: w[1][0])
        # split at column-sized horizontal gaps: two-column layouts land on
        # the same y-band, and a merged line makes every line-level match
        # (address box, spaCy NER context) span BOTH columns — the blur then
        # swallows unrelated text a page-width away. A gap wider than 2.5x
        # the line height (same scale as the name-pair adjacency rule) is a
        # column boundary, not a word gap. PII values never span columns,
        # so splitting can only tighten boxes, never lose a match.
        segments = [[]]
        prev_x2 = None
        for w in ln["raw"]:
            if (prev_x2 is not None
                    and w[1][0] - prev_x2 > 2.5 * max(ln["h"], 10)):
                segments.append([])
            segments[-1].append(w)
            prev_x2 = w[1][2]
        for seg in segments:
            text = ""
            entries = []
            for w, box, conf in seg:
                if text:
                    text += " "
                start = len(text)
                text += w
                entries.append((w, box, conf, start, len(text)))
            out.append({"text": text, "words": entries})
    return out


# ----------------------------------------------------------------------------
# Name detection (no name list required)
# ----------------------------------------------------------------------------

class NameDetector:
    def __init__(self, allow_names=None, extra_names=None, use_ner=True,
                 heuristic="auto"):
        self.allow = set()
        if allow_names:
            with open(allow_names, encoding="utf-8") as f:
                for line in f:
                    for tok in line.strip().replace(",", " ").split():
                        t = tok.strip(".").lower()
                        if t:
                            self.allow.add(t)
        self.extra = set()
        if extra_names:
            with open(extra_names, encoding="utf-8") as f:
                for line in f:
                    for tok in line.strip().replace(",", " ").split():
                        t = tok.lower()
                        if len(t) >= 2:
                            self.extra.add(t)
        self.nlp = None
        if use_ner:
            try:
                import spacy
                try:
                    self.nlp = spacy.load("en_core_web_sm")
                except OSError:
                    print("  WARNING: spaCy installed but model missing.\n"
                          "  Run:  python -m spacy download en_core_web_sm\n"
                          "  Falling back to heuristic name detection.")
            except ImportError:
                print("  WARNING: spaCy not installed — heuristic name "
                      "detection only.\n  For better accuracy: pip install "
                      "spacy && python -m spacy download en_core_web_sm")
        # heuristic: "auto" = on when NER unavailable; "on"/"off" force it
        self.heuristic = (heuristic == "on") or (heuristic == "auto" and self.nlp is None)

    def _allowed(self, word):
        return word.strip(".,:;()[]").lower() in self.allow

    @staticmethod
    def _namey(word):
        """Looks like a name token: alpha (plus - ' .), capitalized."""
        w = word.strip(".,:;()[]")
        if len(w) < 2 or not w[0].isupper():
            return False
        core = w.replace("-", "").replace("'", "")
        if not core.isalpha():
            return False
        return w.lower() not in STOPWORDS

    def find(self, lines):
        """Yield (box, matched_text) for name hits across reconstructed lines."""
        hits = []

        for ln in lines:
            words = ln["words"]

            # --- 1. spaCy NER ---
            if self.nlp is not None:
                doc = self.nlp(ln["text"])
                for ent in doc.ents:
                    if ent.label_ != "PERSON":
                        continue
                    for w, box, conf, s, e in words:
                        if s < ent.end_char and e > ent.start_char:
                            if self._namey(w) and not self._allowed(w):
                                hits.append((box, w))

            # --- 2. label heuristic: "Patient: John Smith DOB: ..." ---
            m = RE_NAME_LABEL.search(ln["text"])
            if m:
                started = False
                count = 0
                for w, box, conf, s, e in words:
                    if s < m.end():
                        continue
                    bare = w.strip(".,:;()[]")
                    # stop at the next label-ish token ("DOB:", "MRN:")
                    if (w.endswith(":") and started) or bare.lower() in (
                            "dob", "mrn", "phone", "sex", "gender", "age"):
                        break
                    if self._namey(w) or (bare and bare[0].isupper()):
                        if not self._allowed(w):
                            hits.append((box, w))
                        started = True
                        count += 1
                        if count >= 4:
                            break
                    elif started:
                        break

            # --- 3. extra names list (exact/substring) ---
            if self.extra:
                for w, box, conf, s, e in words:
                    if w.strip(".,:;()[]").lower() in self.extra:
                        hits.append((box, w))

            # --- 4. capitalized-pair heuristic ---
            # UNION, not fallback: spaCy's small model is blind to
            # uncommon names with no sentence context — on a records
            # screen "Marguerite Vandersloot" returned NO entities at
            # all (a real benchmarked leak), so NER availability must
            # never disable this detector (same union principle as the
            # face models: an extra detector may only ADD coverage).
            # With NER present the pair test tightens to non-ALLCAPS
            # tokens so headers ("PATIENT RECORD") don't flood review;
            # without NER the historical broader behavior stands.
            if self.heuristic or self.nlp is not None:
                strict = self.nlp is not None and not self.heuristic
                for i in range(len(words) - 1):
                    w1, b1 = words[i][0], words[i][1]
                    w2, b2 = words[i + 1][0], words[i + 1][1]
                    if strict and (w1.strip(".,:;()[]").isupper()
                                   or w2.strip(".,:;()[]").isupper()):
                        continue
                    # a real "First Last" pair sits within a couple of
                    # character-heights; line reconstruction also glues
                    # COLUMNS together, and the resulting fake pairs
                    # ("Vandersloot | Ward", "Road | Priority") blurred
                    # benign text two columns away (benchmarked)
                    gap = b2[0] - b1[2]
                    if gap > 2.5 * max(b1[3] - b1[1], b2[3] - b2[1], 8):
                        continue
                    pair = False
                    if self._namey(w1) and self._namey(w2):
                        pair = True
                    # "Last, First"
                    elif w1.endswith(",") and self._namey(w1[:-1]) and self._namey(w2):
                        pair = True
                    # honorific + name: "Mrs. Henderson"
                    elif w1.strip(".").lower() in HONORIFICS and self._namey(w2):
                        if not self._allowed(w2):
                            hits.append((b2, w2))
                        continue
                    if pair:
                        if not self._allowed(w1):
                            hits.append((b1, w1))
                        if not self._allowed(w2):
                            hits.append((b2, w2))

        # dedupe by box
        seen = set()
        out = []
        for box, txt in hits:
            if box not in seen:
                seen.add(box)
                out.append((box, txt))
        return out


# ----------------------------------------------------------------------------
# PII detection on one OCR'd frame
# ----------------------------------------------------------------------------

@dataclass
class Detection:
    t_start: float
    t_end: float
    cbox: tuple          # box in CONTENT coordinates (x1,y1,x2,y2)
    category: str
    text: str
    confidence: float
    aoff: tuple = (0.0, 0.0)   # cumulative offset when detected (drift anchor)
    last_seen: float = 0.0     # time of last positive sighting (t_end incl. hold)
    dense: bool = False        # per-frame dense-face detection: never merged
                               # across positions (it tracks a moving face)
    track: int = -1            # dense detections of the same physical object
                               # share a track id, so review shows ONE item
                               # per face instead of hundreds of frames
    person: int = -1           # face tracks clustered by facial IDENTITY
                               # (SFace embeddings): one review decision per
                               # PERSON, applied to all their appearances
    poly: tuple = ()           # silhouette contour(s) from a segmentation
                               # model, points NORMALIZED to cbox (0..1) —
                               # render blurs ONLY inside them (person
                               # category); empty = plain box redaction
    card: int = -1             # person tracks that are one body seen again
                               # after a short absence share a review card
    group: str = ""            # review-only sorting of person cards:
                               # "small" (tiny, distant, brief) or "unsure"
                               # (a zoomed second look saw no person).
                               # NEVER changes what gets blurred


class PhiMemory:
    """Remembers every string ever confirmed as PII in this video. At each
    scan, all OCR'd words are checked against memory, so a name identified
    once gets blurred on every later appearance — anywhere on screen — even
    when NER/heuristics fail on that occurrence. Alpha strings match fuzzily
    (handles OCR misreads); numeric strings require same length with at most
    one differing digit (so benign numbers don't collide with MRNs)."""

    IMMEDIATE = {"dob", "phone", "ssn", "email", "mrn", "address",
                 "qrcode", "screen", "anytext", "phrase",
                 "apikey", "ipaddr", "card", "plate", "person"}

    def __init__(self, threshold=82, name_sightings=2):
        from rapidfuzz import fuzz
        self.fuzz = fuzz
        self.threshold = threshold
        self.name_sightings = name_sightings
        self.items = {}    # normalized text -> category
        self.counts = {}   # normalized text -> primary-detector sightings
        # Recall used to scan every remembered string for every OCR word.
        # Long recordings therefore got progressively slower as memory grew.
        # Length buckets (contributed by Tuomas Aho) keep each search local
        # to plausible candidates, and every bucket is matched in ONE
        # compiled rapidfuzz batch call instead of a Python loop — the
        # per-string fuzzy comparisons were the real cost. Matching rules
        # are unchanged: same scores, same thresholds, and the FIRST
        # remembered match still wins (lowest insertion serial).
        self._alpha = {}    # length -> ([text], [insertion serial])
        self._digits = {}   # length -> [text], insertion-ordered
        self._memory_serial = 0

    @staticmethod
    def norm(s):
        return s.strip(".,:;()[]").lower()

    def add(self, text, category, primary=True):
        if category in ("face", "manual"):
            return
        n = self.norm(text)
        if len(n) >= 3 and n not in STOPWORDS:
            if n not in self.items:
                self.items[n] = category
                if n.isdigit():
                    self._digits.setdefault(len(n), []).append(n)
                else:
                    keys, serials = self._alpha.setdefault(len(n), ([], []))
                    keys.append(n)
                    serials.append(self._memory_serial)
                self._memory_serial += 1
            if primary:
                self.counts[n] = self.counts.get(n, 0) + 1

    def _gated(self, key, cat):
        """Names must be seen by a primary detector on name_sightings
        separate scans before memory starts recalling them — one bad
        NER hit shouldn't multiply across the whole video. Regex
        categories are high-precision and recall immediately."""
        if cat in self.IMMEDIATE:
            return cat
        return cat if self.counts.get(key, 0) >= self.name_sightings else None

    def recall(self, word):
        n = self.norm(word)
        if len(n) < 3 or n in STOPWORDS:
            return None
        if n in self.items:
            return self._gated(n, self.items[n])
        from rapidfuzz import process
        from rapidfuzz.distance import Hamming
        if n.isdigit():
            # same length, at most one differing digit; first remembered wins
            keys = self._digits.get(len(n))
            if keys:
                hits = process.extract(n, keys, scorer=Hamming.distance,
                                       score_cutoff=1, limit=None,
                                       processor=None)
                if hits:
                    k = keys[min(h[2] for h in hits)]
                    return self._gated(k, self.items[k])
            return None
        if len(n) >= 4:
            best = None                     # (insertion serial, text)
            for size in range(max(3, len(n) - 2), len(n) + 3):
                bucket = self._alpha.get(size)
                if not bucket:
                    continue
                keys, serials = bucket
                for _, _, i in process.extract(
                        n, keys, scorer=self.fuzz.ratio,
                        score_cutoff=self.threshold, limit=None,
                        processor=None):
                    if best is None or serials[i] < best[0]:
                        best = (serials[i], keys[i])
            if best is not None:
                return self._gated(best[1], self.items[best[1]])
        return None


# ----------------------------------------------------------------------------
# "Specific text" category (id "phrase"): blur exactly the text the user
# typed — no regex knowledge needed. Matching is deliberately forgiving of
# how OCR actually reads a frame, because a missed match is a leak:
#   * case, spacing and punctuation are ignored ("ACME, Corp." = "acme corp")
#   * a phrase may span several OCR words, and OCR may split one word or
#     weld two together ("Ac me" / "AcmeCorp") — words are compared as one
#     joined run of letters and digits
#   * the classic OCR confusions 0/o and 1/l/i/| are treated as equal
#   * text of 4+ characters is also found INSIDE longer words ("Acme" in
#     "AcmeCorp's") — over-blur beats under-blur; shorter text must be a
#     whole word so "Al" doesn't blur every "also"
# Matching works per OCR line; text that wraps onto a second line needs
# each part entered separately.
# ----------------------------------------------------------------------------
_PHRASE_FOLD = str.maketrans({"0": "o", "1": "l", "i": "l", "|": "l"})
PHRASE_PARTIAL_MIN = 4


_POSSESSIVE = re.compile(r"['\u2019]s\W*$", re.I)


def _phrase_norm(s):
    s = _POSSESSIVE.sub("", s.casefold())      # "Al's" counts as "Al"
    return "".join(ch for ch in s if ch.isalnum() or ch == "|"
                   ).translate(_PHRASE_FOLD)


def load_phrases(terms=(), path=None):
    """Specific-text terms from --phrase values and a --phrases file (one
    per line). Returns [(display text, match key)], de-duplicated; terms
    with no letters or digits can never match and are dropped."""
    raw = list(terms or [])
    if path:
        with open(path, encoding="utf-8") as f:
            raw += f.read().splitlines()
    out, seen = [], set()
    for t in raw:
        t = " ".join(str(t).split())
        key = _phrase_norm(t)
        if key and key not in seen:
            seen.add(key)
            out.append((t, key))
    return out


def phrase_spans(tokens, phrases):
    """Pure (unit-tested): word strings in reading order + load_phrases()
    output -> sorted [(first word index, last word index)] of matches."""
    joined, starts, ends, owner = "", [], [], []
    for i, tok in enumerate(tokens):
        n = _phrase_norm(tok)
        starts.append(len(joined))
        joined += n
        ends.append(len(joined))
        owner.extend([i] * len(n))
    spans = set()
    for _, key in phrases:
        partial = len(key) >= PHRASE_PARTIAL_MIN
        pos = joined.find(key)
        while pos != -1:
            a, b = pos, pos + len(key)
            wi, wj = owner[a], owner[b - 1]
            if partial or (starts[wi] == a and ends[wj] == b):
                spans.add((wi, wj))
            pos = joined.find(key, pos + 1)
    return sorted(spans)


def detect_phi(words, lines, t, offset, namer, mrn_re, custom_res=(),
               phrases=()):
    """offset = cumulative scroll (dx, dy) at this frame; boxes are converted
    to content coordinates by subtracting it. custom_res: sequence of
    (category_id, compiled_regex) for user-defined categories — each is
    checked independently of the built-in category chain. phrases:
    load_phrases() output for the "phrase" (specific text) category."""
    dets = []
    ox, oy = offset

    def add(box, cat, txt, conf):
        cbox = (int(box[0] - ox), int(box[1] - oy), int(box[2] - ox), int(box[3] - oy))
        dets.append(Detection(t, t, cbox, cat, txt, round(float(conf), 3), (ox, oy)))

    if phrases:
        for ln in lines:
            ents = ln["words"]
            for wi, wj in phrase_spans([e[0] for e in ents], phrases):
                grp = ents[wi:wj + 1]
                add((min(e[1][0] for e in grp), min(e[1][1] for e in grp),
                     max(e[1][2] for e in grp), max(e[1][3] for e in grp)),
                    "phrase", " ".join(e[0] for e in grp),
                    min(e[2] for e in grp))

    # Custom regex categories. Each OCR WORD is tested on its own (the
    # original behaviour — patterns anchored to a single token keep
    # working), and each OCR LINE as a whole, so a pattern that spans
    # words ("Acme\s+Corp", "Case No\. \d+") can match. Before v1.0.91
    # only the per-word pass existed, so any regex containing a space
    # silently never fired. A line match blurs the union of the words it
    # touches; one already caught by the per-word pass isn't added twice.
    seen_word = set()
    for txt, box, conf in words:
        for cid, cre in custom_res:
            if cre.search(txt):
                add(box, cid, txt, conf)
                seen_word.add((cid, tuple(box)))
    if custom_res:
        for ln in lines:
            ents = ln["words"]
            for cid, cre in custom_res:
                for m in cre.finditer(ln["text"]):
                    s, e = m.span()
                    if e <= s:
                        continue            # empty match: nothing to cover
                    grp = [en for en in ents if en[3] < e and en[4] > s]
                    if not grp or (len(grp) == 1 and (cid, tuple(grp[0][1]))
                                   in seen_word):
                        continue
                    add((min(en[1][0] for en in grp),
                         min(en[1][1] for en in grp),
                         max(en[1][2] for en in grp),
                         max(en[1][3] for en in grp)),
                        cid, " ".join(en[0] for en in grp),
                        min(en[2] for en in grp))

    for i, (txt, box, conf) in enumerate(words):
        m_card = RE_CARD.search(txt)
        if m_card and _luhn_ok(re.sub(r"\D", "", m_card.group())):
            add(box, "card", txt, conf)
        elif (m_ib := RE_IBAN.search(txt)) and _iban_ok(m_ib.group()):
            add(box, "bank", txt, conf)
        elif (m_rt := RE_ROUTING.fullmatch(txt.strip(".,:;()")) or
              RE_ROUTING.search(txt)) and _aba_ok(m_rt.group()) \
                and not RE_SSN.search(txt):
            add(box, "bank", txt, conf)
        elif (m_sw := RE_SWIFT.fullmatch(txt.strip(".,:;()"))) \
                and m_sw.group()[4:6] in _ISO_CC \
                and any(ch.isdigit() for ch in m_sw.group()[6:]):
            add(box, "bank", txt, conf)
        elif RE_ETH.search(txt) or RE_BECH32.search(txt) \
                or ((m_bt := RE_BTC.search(txt))
                    and _btc_ok(m_bt.group())) \
                or ((m_nn := RE_NANO.search(txt))
                    and _nano_ok(m_nn.group())):
            add(box, "crypto", txt, conf)
        elif (m_mz := RE_MRZ.search(txt)) and _mrz_ok(m_mz.group()):
            add(box, "passport", txt, conf)
        elif RE_APIKEY.search(txt) or RE_APIKEY_GENERIC.search(txt):
            add(box, "apikey", txt, conf)
        elif RE_IP.search(txt):
            add(box, "ipaddr", txt, conf)
        elif RE_SSN.search(txt):
            add(box, "ssn", txt, conf)
        elif RE_EMAIL.search(txt):
            add(box, "email", txt, conf)
        elif RE_DATE.search(txt):
            add(box, "dob", txt, conf)
        elif RE_PHONE.search(txt):
            add(box, "phone", txt, conf)
        elif mrn_re is not None and (mrn_re.search(txt)
                                     or mrn_re.search(txt.strip(".,:;()[]"))):
            digits = re.sub(r"\D", "", txt)
            near_label = any(
                RE_MRN_LABEL.search(w2)
                and abs((b2[1] + b2[3]) / 2 - (box[1] + box[3]) / 2) < (box[3] - box[1]) * 1.5
                for w2, b2, _ in words
            )
            if near_label or len(digits) >= 7:
                add(box, "mrn", txt, conf)

    # split-across-words card: "4111" "1111" "1111" "1111" (or 3 groups + amex)
    for i in range(len(words) - 2):
        for span in (4, 3):
            if i + span > len(words):
                continue
            grp = words[i:i + span]
            joined = "".join(re.sub(r"\D", "", g[0]) for g in grp)
            if (all(re.fullmatch(r"\d{3,6}", re.sub(r"\D", "", g[0])) for g in grp)
                    and RE_CARD.search(" ".join(g[0] for g in grp))
                    and _luhn_ok(joined)):
                bx = [g[1] for g in grp]
                add((min(b[0] for b in bx), min(b[1] for b in bx),
                     max(b[2] for b in bx), max(b[3] for b in bx)),
                    "card", joined, min(g[2] for g in grp))
                break

    # shredded card: OCR can fragment a spaced PAN into arbitrary digit
    # chunks ("41 11 11 11 1 1 11 11 11" — a real read of a highlighted
    # card row under video compression), which the fixed 3/4-group join
    # above cannot see. Join maximal runs of consecutive same-row digit
    # tokens; any 13-16 digit concatenation that carries a card-brand
    # prefix AND passes Luhn is a card. Luhn is the false-positive
    # gate — an arbitrary digit run fails it 9 times out of 10.
    digit_run = []
    for w in words + [("", (0, 0, 0, 0), 0.0)]:      # sentinel flushes
        tok = re.sub(r"\D", "", w[0])
        # digits with incidental punctuation still count: motion blur
        # turned one group into "1111." and the stray period broke every
        # join (a real scrolling-card leak), and dark/noisy footage welds
        # neighbouring groups into "1111.1111" (8 digits, 9 chars) — the
        # old {1,8}/6-digit caps split the run right there and leaked the
        # card. Any punctuated token up to a full welded PAN (16 digits)
        # may join; Luhn + brand prefix stay the false-positive gate.
        digity = (bool(tok) and len(tok) <= 16
                  and bool(re.fullmatch(r"[\d.,:;\-]{1,19}", w[0])))
        same_row = (digit_run
                    and abs((w[1][1] + w[1][3]) - (digit_run[-1][1][1]
                            + digit_run[-1][1][3])) / 2
                    < max(8, digit_run[-1][1][3] - digit_run[-1][1][1]))
        if digity and (not digit_run or same_row):
            digit_run.append(w)
            continue
        if digit_run:
            for a in range(len(digit_run)):
                digits = ""
                for z in range(a, len(digit_run)):
                    digits += re.sub(r"\D", "", digit_run[z][0])
                    if len(digits) > 16:
                        break
                    if len(digits) >= 13:
                        grouped = " ".join(digits[k:k + 4]
                                           for k in range(0, len(digits), 4))
                        if RE_CARD.search(grouped) and _luhn_ok(digits):
                            bx = [q[1] for q in digit_run[a:z + 1]]
                            add((min(b[0] for b in bx),
                                 min(b[1] for b in bx),
                                 max(b[2] for b in bx),
                                 max(b[3] for b in bx)), "card", digits,
                                min(q[2] for q in digit_run[a:z + 1]))
                            a = None
                            break
                if a is None:
                    break
        digit_run = [w] if digity else []

    # split-across-words phone: "(501)" "555-0142"
    for i in range(len(words) - 1):
        joined = words[i][0] + " " + words[i + 1][0]
        if RE_PHONE.search(joined) and not RE_PHONE.search(words[i][0]):
            b1, b2 = words[i][1], words[i + 1][1]
            add((min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])),
                "phone", joined, min(words[i][2], words[i + 1][2]))

    # split-across-words email: "jane_doe@" "example.com" — some fonts make
    # the recognizer put a real space next to the "@" or a dot (issue #29).
    # Only tightly set neighbours join (a word gap is ~0.3 of the line box
    # height, these splits are far narrower or carry the "@" at the break).
    for i in range(len(words) - 1):
        for span in (2, 3):
            grp = words[i:i + span]
            if len(grp) < span or any(RE_EMAIL.search(g[0]) for g in grp):
                break
            joined = "".join(g[0] for g in grp)
            if "@" not in joined or not RE_EMAIL.search(joined):
                continue
            tight = all(
                abs((p[1][1] + p[1][3]) - (q[1][1] + q[1][3])) / 2
                < 0.5 * max(1, p[1][3] - p[1][1])
                and -(p[1][3] - p[1][1]) <= q[1][0] - p[1][2]
                < (0.8 if p[0].endswith(("@", ".")) or
                   q[0].startswith(("@", ".")) else 0.25)
                * max(1, p[1][3] - p[1][1])
                for p, q in zip(grp, grp[1:]))
            if tight:
                bx = [g[1] for g in grp]
                add((min(b[0] for b in bx), min(b[1] for b in bx),
                     max(b[2] for b in bx), max(b[3] for b in bx)),
                    "email", joined, min(g[2] for g in grp))
                break

    # split-across-words date: "Mar" "15," "1978"
    for i in range(len(words) - 2):
        trio = words[i:i + 3]
        joined = " ".join(w[0] for w in trio)
        if RE_DATE.search(joined) and not any(RE_DATE.search(w[0]) for w in trio):
            boxes = [w[1] for w in trio]
            add((min(b[0] for b in boxes), min(b[1] for b in boxes),
                 max(b[2] for b in boxes), max(b[3] for b in boxes)),
                "dob", joined, min(w[2] for w in trio))

    if namer is not None:      # None when the name category isn't selected
        for box, txt in namer.find(lines):
            add(box, "name", txt, 1.0)

    # Addresses span one to several stacked lines:
    #     111 Main St
    #     Apt 4B                (optional continuation)
    #     Little Rock, AR 72211
    # Detect the street line, then absorb the next 1-2 lines that look like
    # address continuations into ONE region, so a wrapped city/state/ZIP or a
    # unit line is covered as part of the same address. A city/state/ZIP line
    # standing alone (no street line above it) is still caught on its own.
    def _line_box(ln):
        bs = [e[1] for e in ln["words"]]
        if not bs:
            return None
        return (min(b[0] for b in bs), min(b[1] for b in bs),
                max(b[2] for b in bs), max(b[3] for b in bs))

    def _vgap_ok(a, b):
        # b is a plausible next line directly below a (allows ~1.8 line heights)
        if not a or not b:
            return False
        ah = a[3] - a[1]
        return 0 <= (b[1] - a[3]) <= 1.8 * max(ah, 1) and abs(b[0] - a[0]) < 6 * ah

    used = set()
    n = len(lines)
    for i, ln in enumerate(lines):
        if i in used:
            continue
        text = ln["text"]
        is_street = bool(RE_STREET.search(text))
        is_csz = bool(RE_CITYSTATEZIP.search(text))
        if not (is_street or is_csz):
            continue
        box = _line_box(ln)
        if box is None:
            continue
        parts_text = [text]
        used.add(i)
        if is_street:
            # absorb up to two following continuation lines
            j = i + 1
            absorbed = 0
            while j < n and absorbed < 2:
                nb = _line_box(lines[j])
                nt = lines[j]["text"]
                cont = (RE_UNIT_LINE.search(nt) or RE_ZIP_LINE.search(nt)
                        or RE_CITYSTATEZIP.search(nt)
                        or RE_CITYSTATE_NOZIP.search(nt))
                if cont and _vgap_ok(box, nb):
                    box = (min(box[0], nb[0]), min(box[1], nb[1]),
                           max(box[2], nb[2]), max(box[3], nb[3]))
                    parts_text.append(nt)
                    used.add(j)
                    absorbed += 1
                    # stop after we reach a city/state/ZIP (address is complete)
                    if RE_CITYSTATEZIP.search(nt):
                        break
                    j += 1
                else:
                    break
        add(box, "address", " / ".join(parts_text), 0.9)

    return dets


# Structured recognizers that run BEFORE the generic API-key patterns in
# detect_phi's word loop and so take their strings away from "apikey".
_APIKEY_SHAPED = ("crypto", "bank", "passport")


def keep_selected(found, cats):
    """Keep only detections in the job's categories — WITHOUT un-blurring
    what "apikey" alone used to catch. crypto/bank/passport are checked
    first so a wallet address or IBAN gets its precise label, but they are
    NOT default categories: a job with API keys selected and crypto not
    (the CLI default) dropped a valid ETH/BTC address that the API-key
    pattern matched and blurred before those recognizers existed. Such a
    detection is kept and labelled "apikey" — fail closed."""
    out = []
    for d in found:
        if d.category in cats:
            out.append(d)
        elif (d.category in _APIKEY_SHAPED and "apikey" in cats
              and (RE_APIKEY.search(d.text)
                   or RE_APIKEY_GENERIC.search(d.text))):
            out.append(dataclasses.replace(d, category="apikey"))
    return out


def add_reading(found, extra, slack=6):
    """Union the detections of an alternative OCR reading into `found` (in
    place). The same value seen in both readings stays ONE detection whose
    box is the union and whose text is the wider read ("jane_doe@…" over
    "doe@…"); anything else is appended. Never removes or shrinks a box."""
    def inside(a, b):
        return (a[0] >= b[0] - slack and a[1] >= b[1] - slack
                and a[2] <= b[2] + slack and a[3] <= b[3] + slack)

    for d in extra:
        same = [f for f in found if f.category == d.category
                and (inside(d.cbox, f.cbox) or inside(f.cbox, d.cbox))]
        cover = next((f for f in same if inside(d.cbox, f.cbox)), None)
        f = cover or (same[0] if len(same) == 1 else None)
        if f is None:
            found.append(d)
            continue
        if cover is None:
            f.text, f.confidence = d.text, d.confidence
        f.cbox = (min(f.cbox[0], d.cbox[0]), min(f.cbox[1], d.cbox[1]),
                  max(f.cbox[2], d.cbox[2]), max(f.cbox[3], d.cbox[3]))
    return found


# ----------------------------------------------------------------------------
# Scroll tracking
# ----------------------------------------------------------------------------

def probe_camera_motion(path, sample_windows=14, pairs_per_window=4):
    """Screen recording or camera footage? Screen content moves along one
    axis at a time (scrolling) with long static stretches; handheld camera
    video drifts continuously on BOTH axes. Scroll tracking, content
    anchoring, and safety bands are built for the former and misfire badly
    on the latter (giant fake offsets -> edge bands and displaced boxes).

    Samples short windows spread across the WHOLE duration (not just the
    start), so tripod-then-pan footage is still recognized as camera.
    Returns (is_camera, moving_fraction, mixed_axis_fraction)."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    moving = mixed = pairs = 0
    win = None
    positions = ([int(total * i / sample_windows) for i in range(sample_windows)]
                 if total > sample_windows * (pairs_per_window + 1) else [0])
    fps_p = cap.get(cv2.CAP_PROP_FPS) or 30.0
    for pos in positions:
        # verified positioning; positions ascend, so _grab_frame's
        # forward-roll memory turns this into one sequential pass on
        # files where seeking is slow (single-keyframe exports decode
        # from frame zero on EVERY raw seek)
        first = _grab_frame(cap, pos / fps_p, fps_p)
        if first is None:
            continue
        prev = None
        frame = first
        for i in range(pairs_per_window + 1):
            if i > 0:
                ok, frame = cap.read()
                if not ok:
                    break
            g = cv2.cvtColor(cv2.resize(frame, (320, max(2, int(
                frame.shape[0] * 320 / frame.shape[1])))),
                cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None and prev.shape == g.shape:
                if win is None or win.shape != g.shape:
                    win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
                (dx, dy), resp = cv2.phaseCorrelate(prev, g, win)
                if resp >= 0.08:
                    pairs += 1
                    if abs(dx) >= 0.4 or abs(dy) >= 0.4:
                        moving += 1
                        if abs(dx) >= 0.4 and abs(dy) >= 0.4:
                            mixed += 1
            prev = g
    cap.release()
    if pairs == 0:
        return False, 0.0, 0.0
    mov_f = moving / pairs
    mix_f = (mixed / moving) if moving else 0.0
    # camera = a solid share of sampled pairs move, and that motion is
    # 2-axis. A perfectly static camera scores like a static screen —
    # which is fine: zero motion means zero offsets and zero bands, so
    # screen mode is harmless there.
    return (mov_f > 0.35 and mix_f > 0.5), mov_f, mix_f


class ScrollTracker:
    """Estimates cumulative global (dx, dy) content motion via phase
    correlation against a KEYFRAME (the frame at the last OCR scan), not
    frame-to-frame. This bounds drift to a single sub-pixel measurement per
    scan epoch instead of accumulating error every frame. Sign convention
    verified: content moving UP on screen => dy negative.

    Call step(frame) every frame (returns cumulative offset); call anchor()
    right after each OCR scan to re-key."""

    def __init__(self, width=640):
        self.width = width
        self.key = None          # keyframe gray
        self.key_cum = (0.0, 0.0)
        self.prev = None
        self.cum = (0.0, 0.0)
        self.win = None
        self.inv_scale = 1.0

    def _prep(self, frame):
        h, w = frame.shape[:2]
        scale = self.width / w
        small = cv2.resize(frame, (self.width, max(2, int(h * scale))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self.win is None or self.win.shape != gray.shape:
            self.win = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
        self.inv_scale = 1.0 / scale
        return gray

    def step(self, frame):
        gray = self._prep(frame)
        if self.key is None:
            self.key = gray
            self.prev = gray
            return self.cum

        h, w = gray.shape
        MAX_STEP = 250.0   # px/frame: above any smooth scroll. Bigger implied
                           # jumps are treated as content REPLACEMENT (dialog,
                           # page load) — blur boxes must NOT move for those.
        last = self.cum
        (dx, dy), resp = cv2.phaseCorrelate(self.key, gray, self.win)
        if resp >= 0.12 and abs(dy) < 0.35 * h and abs(dx) < 0.35 * w:
            ox = self.key_cum[0] + dx * self.inv_scale
            oy = self.key_cum[1] + dy * self.inv_scale
            if abs(ox - self.key_cum[0]) < 1.0:
                ox = self.key_cum[0]
            if abs(oy - self.key_cum[1]) < 1.0:
                oy = self.key_cum[1]
            if (abs(ox - last[0]) > MAX_STEP
                    or abs(oy - last[1]) > MAX_STEP):
                # implausible single-frame jump: scene change, not scroll —
                # hold the offset and re-key
                self.key = gray
                self.key_cum = self.cum
            else:
                self.cum = (ox, oy)
                # if we've moved far from the key, re-anchor so correlation
                # overlap stays healthy on long continuous scrolls
                if abs(dy) > 0.28 * h or abs(dx) > 0.28 * w:
                    self.key = gray
                    self.key_cum = self.cum
        else:
            # keyframe correlation failed (scene cut / popup). An incremental
            # frame-to-frame measurement across a visual discontinuity is
            # untrustworthy: demand HIGH confidence and a plausible motion
            # magnitude, otherwise treat as content replacement and hold the
            # offset — spurious jumps here slide every blur box off its text.
            (dx, dy), resp2 = cv2.phaseCorrelate(self.prev, gray, self.win)
            mx = dx * self.inv_scale
            my = dy * self.inv_scale
            if (resp2 >= 0.30 and abs(mx) <= MAX_STEP
                    and abs(my) <= MAX_STEP):
                if abs(mx) < 1.0:
                    mx = 0.0
                if abs(my) < 1.0:
                    my = 0.0
                self.cum = (self.cum[0] + mx, self.cum[1] + my)
            self.key = gray
            self.key_cum = self.cum
        self.prev = gray
        return self.cum

    def anchor(self):
        """Re-key on the current frame (call right after an OCR scan)."""
        if self.prev is not None:
            self.key = self.prev
            self.key_cum = self.cum


# ----------------------------------------------------------------------------
# Temporal merge (in content coordinates)
# ----------------------------------------------------------------------------

def boxes_overlap(a, b, slack=12):
    return not (a[2] + slack < b[0] or b[2] + slack < a[0]
                or a[3] + slack < b[1] or b[3] + slack < a[1])


def _box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def assign_dense_tracks(dets, max_gap=0.6, reach=1.6):
    """Group dense per-frame detections into tracks: consecutive samples of
    the same physical object (a face crossing the frame) get one track id.
    Purely additive metadata — rendering still uses each per-frame box; the
    review UI collapses a track into a single keep/blur decision.

    Two association defenses (the same hardening face identity-grouping
    needed on crowd footage):
    - TEMPORAL CANNOT-LINK: a track can absorb at most one sample per
      timestamp — two detections in the SAME frame are different physical
      objects by definition. Without this, three people on a boat merged
      into one review card, and enabling it blurred all of them.
    - Category-scaled reach: 1.6x box size is calibrated for FACES.
      A full-body person box is most of the frame tall, so 1.6x its size
      let different people chain together; person tracks associate within
      0.5x instead (still generous across detector-flicker gaps —
      smooth_dense_tracks bridges those explicitly)."""
    tracks = []          # [id, category, last_t, last_box]
    bodies = [x for x in dets if getattr(x, "dense", False)
              and x.category == "person" and x.poly]
    next_id = _assign_body_tracks(bodies, max_gap)
    done = {id(x) for x in bodies}
    for d in sorted((x for x in dets if getattr(x, "dense", False)
                     and id(x) not in done),
                    key=lambda x: x.t_start):
        bx = d.cbox
        cx0 = (bx[0] + bx[2]) / 2
        cy0 = (bx[1] + bx[3]) / 2
        size = max(bx[2] - bx[0], bx[3] - bx[1], 1)
        r = 0.5 if d.category == "person" else reach
        best = None
        for tr in tracks:
            if tr[1] != d.category or d.t_start - tr[2] > max_gap:
                continue
            if d.t_start - tr[2] < 1e-6:
                continue         # co-temporal: already holds a sample here
            lb = tr[3]
            lcx = (lb[0] + lb[2]) / 2
            lcy = (lb[1] + lb[3]) / 2
            dist = ((cx0 - lcx) ** 2 + (cy0 - lcy) ** 2) ** 0.5
            if dist <= r * size and (best is None or dist < best[0]):
                best = (dist, tr)
        if best is None:
            tracks.append([next_id, d.category, d.t_start, bx])
            d.track = next_id
            next_id += 1
        else:
            tr = best[1]
            tr[2], tr[3] = d.t_start, bx
            d.track = tr[0]
    return next_id


BODY_SAME = 0.55         # clothing-histogram correlation below which two
#                          sightings are different people (same scale as the
#                          tracked-object veto)


def _shape_mask(box, polys, s, dx=0.0, dy=0.0):
    """Silhouette (or the whole box without one) rasterized at 1/s scale in
    its own small window -> (mask, x, y). Contours are filled one at a time:
    a single fillPoly call over overlapping contours leaves HOLES."""
    x1, y1, x2, y2 = (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)
    ox, oy = int(np.floor(x1 / s)), int(np.floor(y1 / s))
    m = np.zeros((max(1, int(np.ceil(y2 / s)) - oy + 1),
                  max(1, int(np.ceil(x2 / s)) - ox + 1)), np.uint8)
    bw, bh = x2 - x1, y2 - y1
    for p in polys or ():
        if len(p) >= 3:
            a = np.asarray(p, np.float64) * (bw, bh) + (x1, y1)
            cv2.fillPoly(m, [np.round(a / s - (ox, oy)).astype(np.int32)], 1)
    if not m.any():
        m[:] = 1
    return m, ox, oy


def _mask_and(a, b, rect=None):
    """(shared, a, b) pixel counts of two _shape_mask results, optionally
    looking only inside rect (same 1/s units)."""
    (ma, ax, ay), (mb, bx, by) = a, b
    if rect is not None:
        def cut(m, ox, oy):
            x1, y1 = max(ox, rect[0]), max(oy, rect[1])
            x2 = min(ox + m.shape[1], rect[2])
            y2 = min(oy + m.shape[0], rect[3])
            if x2 <= x1 or y2 <= y1:
                return np.zeros((1, 1), np.uint8), x1, y1
            return m[y1 - oy:y2 - oy, x1 - ox:x2 - ox], x1, y1
        ma, ax, ay = cut(ma, ax, ay)
        mb, bx, by = cut(mb, bx, by)
    x1, y1 = max(ax, bx), max(ay, by)
    x2 = min(ax + ma.shape[1], bx + mb.shape[1])
    y2 = min(ay + ma.shape[0], by + mb.shape[0])
    inter = 0
    if x2 > x1 and y2 > y1:
        inter = int(cv2.countNonZero(ma[y1 - ay:y2 - ay, x1 - ax:x2 - ax]
                                     & mb[y1 - by:y2 - by, x1 - bx:x2 - bx]))
    return inter, int(cv2.countNonZero(ma)), int(cv2.countNonZero(mb))


def _hist_like(a, b):
    """Clothing similarity of two _crop_hist results; None when unknown."""
    if a is None or b is None:
        return None
    return float(cv2.compareHist(np.asarray(a, np.float32),
                                 np.asarray(b, np.float32),
                                 cv2.HISTCMP_CORREL))


def _assign_body_tracks(dets, max_gap=0.6):
    """Track ids for person silhouettes. Box distance alone mixed people who
    overlap or walk side by side into one review card (one Keep would then
    uncover both), so a sample must continue a track in OUTLINE at the
    track's predicted position, and its clothing (`_look`, taken from the
    frame at scan time) may not contradict it. Doubt starts a new track:
    a split card is a nuisance, a mixed one exposes somebody.
    Returns the number of tracks."""
    if not dets:
        return 0
    s = max(1.0, max(max(d.cbox[2] - d.cbox[0], d.cbox[3] - d.cbox[1])
                     for d in dets) / 270.0)
    by_t = {}
    for d in dets:
        by_t.setdefault(d.t_start, []).append(d)
    n, live = 0, []
    for t in sorted(by_t):
        live = [k for k in live if t - k["t"] <= max_gap]
        now = by_t[t]
        shapes = [_shape_mask(d.cbox, d.poly, s) for d in now]
        pairs = []
        for a, k in enumerate(live):
            dt = t - k["t"]
            mx, my = k["v"][0] * dt, k["v"][1] * dt
            p = (k["b"][0] + mx, k["b"][1] + my, k["b"][2] + mx,
                 k["b"][3] + my)
            shifted = None
            for b, d in enumerate(now):
                c = d.cbox
                hgt = max(1, c[3] - c[1])
                iou = _iou(p, c)
                if iou > 0.05:
                    if shifted is None:
                        shifted = _shape_mask(k["b"], k["poly"], s, mx, my)
                    i, ma, mb = _mask_and(shifted, shapes[b])
                    score = 0.5 * iou + 0.5 * i / max(1, ma + mb - i)
                else:
                    sz = max(c[2] - c[0], hgt, 1)
                    pz = max(p[2] - p[0], p[3] - p[1], 1)
                    dist = (((p[0] + p[2] - c[0] - c[2]) / 2) ** 2
                            + ((p[1] + p[3] - c[1] - c[3]) / 2) ** 2) ** 0.5
                    if dist > 0.5 * max(sz, pz) or not 0.5 <= sz / pz <= 2:
                        continue
                    score = 0.01
                like = _hist_like(k["look"], getattr(d, "_look", None))
                if like is not None and like < BODY_SAME:
                    continue
                # weak overlap needs matching clothes; figures too small to
                # show any get the benefit of the doubt
                if score < 0.3 and (like < 0.7 if like is not None
                                    else hgt >= LOOK_MIN_H):
                    continue
                pairs.append((score + (0.3 * like if like is not None
                                       else 0.1), a, b))
        used_a, used_b = set(), set()
        for _, a, b in sorted(pairs, reverse=True):
            if a in used_a or b in used_b:
                continue
            used_a.add(a)
            used_b.add(b)
            k, d = live[a], now[b]
            c, dt = d.cbox, max(1e-6, t - k["t"])
            for q in (0, 1):
                step = (c[q] + c[q + 2] - k["b"][q] - k["b"][q + 2]) / 2 / dt
                k["v"][q] = 0.7 * k["v"][q] + 0.3 * step
            k["t"], k["b"], k["poly"] = t, c, d.poly
            look = getattr(d, "_look", None)
            if look is not None:
                look = np.asarray(look, np.float32)
                k["look"] = (look if k["look"] is None
                             else 0.8 * k["look"] + 0.2 * look)
            d.track = k["id"]
        for b, d in enumerate(now):
            if b in used_b:
                continue
            look = getattr(d, "_look", None)
            live.append({"id": n, "t": t, "b": d.cbox, "poly": d.poly,
                         "v": [0.0, 0.0],
                         "look": (None if look is None
                                  else np.asarray(look, np.float32))})
            d.track = n
            n += 1
    return n


LOOK_MIN_H = 48          # px: shorter figures show too little clothing


def person_cards(dets, frame_wh, second_look=None, max_away=2.5):
    """Sort person tracks into review cards. NOTHING here changes what is
    blurred: it only decides how many decisions the reviewer is asked for.

    1. Tracks that never coexist, continue at the predicted place and wear
       matching clothes are one body seen again -> same `card`.
    2. A card of its own needs a figure that is big enough to look at, was
       seen for more than a moment and was clearly recognized at least once.
       Everything else goes into one of two shared groups (`group`):
       "small", or "unsure" when `second_look(det)` — a zoomed re-check —
       finds no person there.
    Must run on the detector's own samples, before smoothing adds more.
    Returns ({track: (card, group)}, {"cards", "small", "unsure"})."""
    tr = {}
    for d in dets:
        if d.dense and d.category == "person" and d.track >= 0:
            tr.setdefault(d.track, []).append(d)
    info = {}
    for tid, ds in tr.items():
        ds.sort(key=lambda d: d.t_start)
        looks = [np.asarray(d._look, np.float32) for d in ds
                 if getattr(d, "_look", None) is not None]
        a, b = ds[-min(7, len(ds))], ds[-1]
        dt = b.t_start - a.t_start
        v = ([(b.cbox[q] + b.cbox[q + 2] - a.cbox[q] - a.cbox[q + 2]) / 2 / dt
              for q in (0, 1)] if len(ds) >= 4 and dt > 0 else [0.0, 0.0])
        info[tid] = {"v": v, "first": ds[0], "last": b,
                     "in": np.mean(looks[:5], 0) if looks else None,
                     "out": np.mean(looks[-5:], 0) if looks else None}
    order = sorted(tr, key=lambda k: info[k]["first"].t_start)
    links, lo = [], 0
    for x in order:
        A = info[x]
        end, box = A["last"].t_start, A["last"].cbox
        for y in order:
            B = info[y]["first"]
            gap = B.t_start - end
            if gap <= 0:
                continue
            if gap > max_away:
                break
            k = min(gap, 0.5)
            p = [box[q] + A["v"][q % 2] * k for q in range(4)]
            c = B.cbox
            r = (p[3] - p[1]) / max(1.0, c[3] - c[1])
            iou = max(_iou(p, c), _iou(box, c))
            if iou < 0.3 or not 0.5 <= r <= 2:
                continue
            like = _hist_like(A["out"], info[y]["in"])
            if (like < BODY_SAME if like is not None
                    else c[3] - c[1] >= LOOK_MIN_H):
                continue
            links.append((iou + (like or 0.0) - 0.06 * gap, x, y))
    card = {k: k for k in tr}
    members = {k: [k] for k in tr}
    times = {k: {d.t_start for d in ds} for k, ds in tr.items()}
    for _, x, y in sorted(links, reverse=True):
        a, b = card[x], card[y]
        if a == b or times[a] & times[b]:
            continue             # both on screen at once: two people
        times[a] |= times.pop(b)
        for k in members[b]:
            card[k] = a
        members[a] += members.pop(b)

    hmin = 0.06 * min(frame_wh)
    out, count = {}, {"cards": 0, "small": 0, "unsure": 0}
    for cid, ks in members.items():
        ds = sorted((d for k in ks for d in tr[k]), key=lambda d: d.t_start)
        best = max(ds, key=lambda d: d.confidence)
        hgt = float(np.median([d.cbox[3] - d.cbox[1] for d in ds]))
        lived = ds[-1].t_start - ds[0].t_start
        group = ""
        if hgt < hmin or lived < 0.12 or len(ds) < 2:
            group = "small"
        elif best.confidence < 0.5:
            seen = second_look(best) if second_look is not None else None
            group = ("unsure" if seen is False
                     else "" if seen and lived >= 0.5 else "small")
        count[group or "cards"] += 1
        for k in ks:
            out[k] = (cid, group)
    return out, count


def smooth_dense_tracks(dets, fps, video, cum=None, win_start=0.0, cb=None):
    """Make each dense track leak-free from true first appearance to exit.

    Dense samples are instantaneous per-frame boxes; three gaps remain
    between them and continuous cover of a moving object:
      1. detector flicker — frames mid-track where the detector missed the
         object. The box is INTERPOLATED between the surrounding samples, so
         the blur moves with the object instead of vanishing (or hanging at
         a stale position).
      2. onset — the detector needs a few clear frames before its first hit,
         exposing the object as it enters. The first sample's pixels are
         template-matched BACKWARD through the file (the same visual match
         deep backtrack uses) and synthetic samples are added down to the
         earliest frame that still matches, plus a short unconditional
         grace pad below detection threshold.
      3. exit — mirror grace pad after the last sample.
    Every addition is a dense sample on the same track id, so review still
    shows one card per physical object. Fail closed: only ever adds cover.
    Returns (interpolated_gaps, leadin_samples, leadin_seconds)."""
    GRACE = 0.25        # s of unconditional pad at track onset/exit
    CHAIN_MAX = 0.75    # s: longest flicker gap interpolated (matches the
    #                     assign_dense_tracks max_gap, with slack)
    LEAD_MAX = 4.0      # s: farthest the onset walk seeks back
    SCALE = 0.5         # match deep backtrack's working resolution
    THR = 0.58          # TM_CCOEFF_NORMED bar (same as face backtrack)
    frame_period = 1.0 / max(fps, 1.0)

    tracks = {}
    for d in dets:
        if getattr(d, "dense", False) and getattr(d, "track", -1) >= 0:
            tracks.setdefault(d.track, []).append(d)
    if not tracks:
        return (0, 0, 0.0)

    def _off(t):
        if not cum:
            return (0.0, 0.0)
        return cum[min(int(t * fps), len(cum) - 1)]

    def _screen(d):
        return (d.cbox[0] + d.aoff[0], d.cbox[1] + d.aoff[1],
                d.cbox[2] + d.aoff[0], d.cbox[3] + d.aoff[1])

    def _mk(t0, t1, sbox, ref, tid):
        o = _off(t0)
        return Detection(t0, t1,
                         (int(sbox[0] - o[0]), int(sbox[1] - o[1]),
                          int(sbox[2] - o[0]), int(sbox[3] - o[1])),
                         ref.category, ref.text, ref.confidence, o,
                         last_seen=t0, dense=True, track=tid, poly=ref.poly)

    cap = cv2.VideoCapture(video) if video else None
    if cap is not None and not cap.isOpened():
        cap = None

    _fps_g = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if cap is not None else 30.0

    # The onset walks probe BACKWARD from each track's first sample, one
    # POS_MSEC seek per probe. On a normal file each seek decodes from a
    # nearby keyframe; a real 4K export with ONE keyframe (common from
    # screen recorders and render pipelines) decoded the file from frame
    # ZERO on every probe — ~37 probes x 75 tracks made a 10-second clip
    # take hours. Every track's onset is known BEFORE the walks start, so
    # decode the video ONCE, sequentially (the renderer's access pattern,
    # correct and fast on any file), caching half-scale grays only for
    # frames inside some track's walk span and evicting behind the
    # onset-sorted processing order. Memory stays bounded by one span
    # (~LEAD_MAX seconds of half-scale grays), not the file.
    gray_cache = {}
    _seq = {"pos": 0}
    _span_lo = {}                # frame index -> lowest span start needing it
    if cap is not None and tracks:
        for samples in tracks.values():
            t0 = min(d.t_start for d in samples)
            lo_t = max(0.0, t0 - LEAD_MAX - 0.2, win_start - 0.01)
            lo = max(0, int(lo_t * _fps_g) - 2)
            hi = int(round(t0 * _fps_g)) + 2
            for k in range(lo, hi + 1):
                _span_lo[k] = min(_span_lo.get(k, lo), lo)

    def _fill_to(k_end):
        # sequential read, caching grays for needed frames; never seeks
        while _seq["pos"] <= k_end:
            if _seq["pos"] % 90 == 0 and cb.cancelled():
                raise PipelineCancelled()
            ok, fr = cap.read()
            if not ok:
                _seq["pos"] = 10 ** 9    # EOF: stop trying
                return
            idx = _seq["pos"]
            _seq["pos"] += 1
            if idx in _span_lo:
                g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), None,
                               fx=SCALE, fy=SCALE)
                gray_cache[idx] = cv2.GaussianBlur(g, (3, 3), 0)

    def _gray(t):
        if cap is None:
            return None
        k = int(round(t * _fps_g))
        if k not in gray_cache and k >= _seq["pos"] - 1:
            _fill_to(k)
        # light smoothing happened at cache time: sub-pixel motion at this
        # scale decorrelates fine texture (measured 1.0 -> 0.48 on a
        # half-pixel offset); a smoothed match stays >0.8 present, ~0 absent
        for kk in (k, k - 1, k + 1):     # PTS rounding tolerance
            if kk in gray_cache:
                return gray_cache[kk]
        return None

    def _evict_below(k):
        for kk in [kk for kk in gray_cache if kk < k]:
            del gray_cache[kk]

    # This is the longest silent stretch of a dense scan (the onset walk-back
    # re-reads the video per track), so report progress: the bar moves via
    # the "post" stage and the log shows a time-gated track counter.
    cb = cb or Callbacks()
    n_total = len(tracks)
    _last_log = time.time()
    n_gaps, n_lead, lead_s = 0, 0, 0.0
    added = []
    # onset order makes the sequential cache a single forward pass: every
    # later track's span starts at or after this one's, so frames behind
    # the current span are never needed again
    _order = sorted(tracks.items(),
                    key=lambda kv: min(d.t_start for d in kv[1]))
    for n_done, (tid, samples) in enumerate(_order):
        if cb.cancelled():
            raise PipelineCancelled()
        _evict_below(max(0, int((min(d.t_start for d in samples)
                                 - LEAD_MAX - 0.3) * _fps_g)))
        cb.progress("post", n_done, n_total)
        if time.time() - _last_log >= 3.0:
            _last_log = time.time()
            cb.log("        …track %d/%d (matching each track's onset "
                   "backward through the video)" % (n_done + 1, n_total))
        samples.sort(key=lambda d: d.t_start)

        # 1. flicker gaps: chain, and interpolate the box across the gap
        for a, b in zip(samples, samples[1:]):
            gap = b.t_start - a.t_start
            if gap <= frame_period * 1.5:
                a.t_end = max(a.t_end, b.t_start)
                continue
            if gap > CHAIN_MAX:
                continue        # sustained absence: never bridge blind
            A, B = _screen(a), _screen(b)
            # >= 2 sub-steps, and step 0 is interpolated too. The old code
            # used ONE step for a 2-frame gap and stretched the earlier
            # sample's OWN box over the in-between frame (and did the same
            # over step 0 of every longer gap), so a moving face's blur
            # lagged a frame behind it. With --dense-face-stride 2 that is
            # EVERY other frame: measured on a synthetic moving-face clip,
            # stride 2 under-covered ~40% of moving-face frames (medium
            # face 98% -> 60%). Every in-between frame is now covered by
            # the union of the interpolated positions bracketing it; the
            # sample's own frame keeps its tight detector box.
            steps = min(12, max(2, int(round(gap / (2 * frame_period)))))
            ts = [a.t_start + gap * i / steps for i in range(steps + 1)]
            pos = [tuple(A[k] + (B[k] - A[k]) * i / steps for k in range(4))
                   for i in range(steps + 1)]
            a.t_end = max(a.t_end, a.t_start + 0.5 * frame_period)
            for i in range(steps):
                # union with the next step's box so movement WITHIN the
                # step stays covered
                u = tuple(min(pos[i][k], pos[i + 1][k]) if k < 2 else
                          max(pos[i][k], pos[i + 1][k]) for k in range(4))
                t0 = ts[i] if i else a.t_start + 0.5 * frame_period
                added.append(_mk(t0, ts[i + 1], u, a, tid))
            n_gaps += 1

        # 2. onset: template-match the first sample backwards to the
        # object's true first visible frame
        first = samples[0]
        g0 = _gray(first.t_start)
        walked = first
        if g0 is not None:
            sb = _screen(first)
            x1, y1 = int(sb[0] * SCALE), int(sb[1] * SCALE)
            x2, y2 = int(sb[2] * SCALE), int(sb[3] * SCALE)
            gh, gw = g0.shape[:2]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(gw, x2), min(gh, y2)
            tmpl = g0[y1:y2, x1:x2] if (x2 - x1 >= 8 and y2 - y1 >= 8) else None
            if tmpl is not None and float(tmpl.std()) > 4:
                th_, tw_ = tmpl.shape
                box = list(sb)
                t = first.t_start
                step = 2 * frame_period
                while (first.t_start - t < LEAD_MAX
                       and t - step >= max(0.0, win_start - 0.01)):
                    t -= step
                    g = _gray(t)
                    if g is None:
                        break
                    m = int(max(10, 0.6 * max(tw_, th_)))
                    rx1 = max(0, int(box[0] * SCALE) - m)
                    ry1 = max(0, int(box[1] * SCALE) - m)
                    rx2 = min(g.shape[1], int(box[2] * SCALE) + m)
                    ry2 = min(g.shape[0], int(box[3] * SCALE) + m)
                    if rx2 - rx1 < tw_ or ry2 - ry1 < th_:
                        break   # clipped at the frame edge: object entering
                    res = cv2.matchTemplate(g[ry1:ry2, rx1:rx2], tmpl,
                                            cv2.TM_CCOEFF_NORMED)
                    _, mx, _, loc = cv2.minMaxLoc(res)
                    if mx < THR:
                        break   # genuinely not there yet
                    nx = (rx1 + loc[0]) / SCALE
                    ny = (ry1 + loc[1]) / SCALE
                    box = [nx, ny, nx + (sb[2] - sb[0]), ny + (sb[3] - sb[1])]
                    walked = _mk(t, t + step, tuple(box), first, tid)
                    added.append(walked)
                    n_lead += 1
                    lead_s += step

        # 3. grace pads: cover the sub-threshold sliver at both ends
        pre = walked.t_start
        walked.t_start = max(0.0, win_start, walked.t_start - GRACE)
        lead_s += pre - walked.t_start
        samples[-1].t_end += GRACE

    if cap is not None:
        cap.release()
    cb.progress("post", n_total, n_total)
    dets.extend(added)
    return (n_gaps, n_lead, lead_s)


VITTRACK_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
                "main/models/object_tracking_vittrack/"
                "object_tracking_vittrack_2023sep.onnx")
VITTRACK_SHA256 = ("2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2"
                   "725c10478e91d")


def _vittrack_factory(log):
    """cv2.TrackerVit (OpenCV >= 4.9) + the opencv_zoo vittrack model:
    Apache-2.0, ~0.7 MB, auto-downloaded once and sha256-pinned exactly
    like YuNet. Returns a tracker factory, or None -> template fallback
    (older OpenCV builds, offline installs with no cached model)."""
    if not hasattr(cv2, "TrackerVit_create"):
        return None
    model = os.path.join(_model_dir(),
                         "object_tracking_vittrack_2023sep.onnx")
    if not os.path.exists(model) or os.path.getsize(model) < 10000:
        try:
            log("      downloading VitTrack model (~0.7 MB, one time)…")
            _fetch_model(VITTRACK_URL, model, sha256=VITTRACK_SHA256,
                         log_fn=log)
        except Exception as e:
            log("      VitTrack download failed (%s) — using template "
                "tracker" % e)
            return None

    def make():
        p = cv2.TrackerVit_Params()
        p.net = model
        return cv2.TrackerVit_create(p)
    try:
        make()          # a broken model/build must fail loudly HERE,
    except Exception as e:  # not silently mid-scan
        log("      VitTrack unavailable (%s) — using template tracker" % e)
        return None
    return make


_grab_state = {}     # id(cap) -> {"pos": next-frame idx or None, "slow": bool}


class _RevReader:
    """Chunked frame provider for BACKWARD iteration. Stepping backward
    with one seek per frame decodes keyframe-to-target EVERY step — and a
    real single-keyframe 4K export decodes from frame ZERO every step, so
    a 10-second backward track cost hundreds of full-file decodes. This
    reads the file in forward CHUNKS (one verified position + sequential
    reads), serves frames from the chunk cache, and reloads the previous
    chunk when iteration walks below it. Memory is bounded by `budget`;
    chunk loads total at most a handful of file passes on the worst file
    and exactly one seek per chunk on a healthy one."""

    def __init__(self, cap, fps, budget_bytes=300 * 1024 * 1024):
        self.cap, self.fps = cap, fps or 30.0
        self.cache = {}
        self.budget = budget_bytes
        self.n = None

    def get(self, t):
        k = int(round(max(t, 0.0) * self.fps))
        fr = self.cache.get(k)
        if fr is not None:
            return fr
        lo = max(0, k - (self.n - 1 if self.n else 0))
        f0 = _grab_frame(self.cap, lo / self.fps, self.fps)
        if f0 is None:
            return None
        if self.n is None:
            self.n = max(8, int(self.budget // max(1, f0.nbytes)))
            lo = max(0, k - self.n + 1)
            if lo != k:                  # re-position with the real chunk
                f0 = _grab_frame(self.cap, lo / self.fps, self.fps)
                if f0 is None:
                    return None
        self.cache = {lo: f0}
        idx = lo
        while idx < k:
            ok, f = self.cap.read()
            if not ok:
                break
            idx += 1
            self.cache[idx] = f
        return self.cache.get(k)


def _grab_frame(cap, t, fps):
    """Fetch the frame at time t from an open VideoCapture, ROBUSTLY.

    Seeks are NEVER trusted. `cap.set(POS_MSEC/POS_FRAMES)` lies on some
    codec/build combos: one build FAILS the read outright (h264_nvenc
    HDR copies in the CUDA image — every deep seek returned nothing, a
    tracking window silently failed to seed), another SUCCEEDS but lands
    many seconds early (a real box landed a 20.3s seek at ~4s; the
    tracker then followed the wrong moment of the video with perfect
    confidence and the blur 'flew away' off the subject). After every
    positioning, the decoded packet's own PTS (CAP_PROP_POS_MSEC after
    read — it comes from the bitstream and cannot lie) is compared to
    the request; an early landing is repaired by decoding forward, a
    late one by seeking earlier, ultimately from frame 0 — the
    renderer's sequential access pattern, correct on any decodable
    file. Returns the frame or None."""
    fps = fps or 30.0
    target = int(round(max(t, 0.0) * fps))
    st = _grab_state.setdefault(id(cap), {"pos": None, "slow": False})

    def _done(fr):
        st["pos"] = target + 1          # cap will read target+1 next
        return fr

    def _pts_frame():
        # index of the frame just decoded, from the reported packet PTS;
        # -1 when the build reports nothing usable (then we trust frame
        # arithmetic instead). POS_MSEC after read() is the NEXT frame's
        # time on most builds, the just-read frame's on others — the ±1
        # tolerance at the call sites absorbs the difference.
        try:
            ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
        except Exception:
            return -1
        if ms <= 0:
            return -1
        return int(round(ms * fps / 1000.0)) - 1

    def _roll_to(fr, got):
        # decode forward from a verified position to the target
        while got < target:
            ok, f = cap.read()
            if not ok:
                return None
            fr, got = f, got + 1
        return fr

    # FORWARD ROLL, no seek: when the capture's position is known (from a
    # prior verified grab) and the target is at/ahead of it, reading
    # forward is always correct and never worse than seeking. On a real
    # single-keyframe 4K export every seek decoded from frame ZERO — the
    # demuxer has no closer keyframe to land on — so ascending access
    # patterns (walk-backs' spans, embedding grabs, probes) went
    # quadratic. Once a seek MEASURES slow (>2s) the file is marked and
    # any forward-reachable target rolls instead.
    if st["pos"] is not None and 0 <= target - st["pos"] + 1 <= (
            10 ** 9 if st["slow"] else 300):
        got = st["pos"] - 1
        fr = _roll_to(None, got)
        # the stored position can be STALE (callers may raw-read the same
        # cap between grabs; id() can be recycled after release) — accept
        # the roll only when the landed frame's own PTS confirms it, and
        # fall through to the seek path otherwise
        if fr is not None and abs(_pts_frame() - target) <= 1:
            return _done(fr)
        st["pos"] = None                # stale/EOF: state unknown

    _t0 = time.time()
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0.0) * 1000)
    ok, fr = cap.read()
    if time.time() - _t0 > 2.0:
        st["slow"] = True
    if ok and fr is not None:
        got = _pts_frame()
        if got < 0 or abs(got - target) <= 1:
            return _done(fr)            # verified (or unverifiable) hit
        if got < target:
            fr = _roll_to(fr, got)      # landed early: walk the gap
            if fr is not None:
                return _done(fr)
        # landed past the target (or the walk hit EOF): try from earlier
    for back in (int(fps), int(4 * fps), int(12 * fps), target):
        start = max(0, target - back)
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, float(start)):
            continue
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        got = _pts_frame()
        if got < 0:
            got = start                 # no PTS: trust frame arithmetic
        if got > target:
            continue                    # snapped past: seek earlier
        fr = _roll_to(fr, got)
        if fr is not None:
            return _done(fr)
    st["pos"] = None
    return None


def _second_look(det, video, fps, cb=None):
    """-> look(d): True / False / None (couldn't tell). Zooms in on a
    doubtful person detection and asks the same model again, normal and
    mirrored: at another size and position a real person is found again, a
    lamp or a shelf that happened to fit usually isn't. The first
    confidence can't tell the two apart (see CLAUDE.md)."""
    cap = {"c": None}

    def look(d):
        if cb is not None and cb.cancelled():
            raise PipelineCancelled()
        if cap["c"] is None:
            cap["c"] = cv2.VideoCapture(video)
        frame = _grab_frame(cap["c"], d.t_start, fps)
        if frame is None:
            return None
        h, w = frame.shape[:2]
        b = (d.cbox[0] + d.aoff[0], d.cbox[1] + d.aoff[1],
             d.cbox[2] + d.aoff[0], d.cbox[3] + d.aoff[1])
        half = 0.7 * max(b[2] - b[0], b[3] - b[1], 24)
        mx, my = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x1, y1 = int(max(0, mx - half)), int(max(0, my - half))
        x2, y2 = int(min(w, mx + half)), int(min(h, my + half))
        crop = frame[y1:y2, x1:x2]
        if crop.shape[0] < 8 or crop.shape[1] < 8:
            return None
        keep = det.thresh
        det.thresh = LOOK_AGAIN
        try:
            for flip in (False, True):
                view = crop[:, ::-1].copy() if flip else crop
                for r in det.find(view):
                    rx1, rx2 = ((view.shape[1] - r[2], view.shape[1] - r[0])
                                if flip else (r[0], r[2]))
                    if _iou((rx1 + x1, r[1] + y1, rx2 + x1, r[3] + y1),
                            b) >= 0.35:
                        return True
        finally:
            det.thresh = keep
        return False
    return look


LOOK_AGAIN = 0.15        # score that counts as "found again" when zoomed in


def _weld_views(rows, views, frame_wh, agree=0.4, inside=0.6):
    """One row per BODY from detections made in several overlapping views
    (the full frame and its tiles). A body cut by a tile edge comes back as
    a top half and a bottom half, which box-IoU suppression can't match, so
    each half used to become its own review card.

    Two rows from different views are the same body when their outlines
    AGREE over the area both views could see, or when one outline lies
    mostly inside the other. Two rows the model separated within ONE view
    are different bodies and never end up together, not even through a
    third row. The result carries every member's outline, so exactly the
    same pixels are covered — welding can't uncover anything."""
    n = len(rows)
    if n < 2:
        return rows
    s = max(1.0, max(frame_wh) / 480.0)
    order = sorted(range(n), key=lambda i: -float(rows[i][4]))
    shape = [_shape_mask(r[:4], r[5], s) for r in rows]
    pairs, apart = [], set()
    for i in range(n):
        for j in range(i + 1, n):
            a, b = rows[i], rows[j]
            same = views[i] == views[j]
            ov = 0
            if min(a[2], b[2]) > max(a[0], b[0]) \
                    and min(a[3], b[3]) > max(a[1], b[1]):
                ov, na, nb = _mask_and(shape[i], shape[j])
            if not ov:
                if same:
                    apart.add((i, j))
                continue
            part = ov / max(1, min(na, nb))
            if same:
                if part >= inside:
                    pairs.append((part, i, j))
                else:
                    apart.add((i, j))
                continue
            u, v = views[i], views[j]
            rect = (int(max(u[0], v[0]) / s), int(max(u[1], v[1]) / s),
                    int(np.ceil(min(u[2], v[2]) / s)),
                    int(np.ceil(min(u[3], v[3]) / s)))
            k, ka, kb = _mask_and(shape[i], shape[j], rect)
            match = k / max(1, ka + kb - k)
            if min(ka, kb) < 0.08 * min(na, nb):
                match = 0.0      # barely reaches the shared area: no proof
            if match >= agree or part >= inside:
                pairs.append((max(match, part), i, j))
    body = {i: [i] for i in range(n)}
    for _, i, j in sorted(pairs, reverse=True):
        a, b = body[i], body[j]
        if a is b or any((min(p, q), max(p, q)) in apart
                         for p in a for q in b):
            continue
        a += b
        for k in b:
            body[k] = a
    out, seen = [], set()
    for i in order:
        g = body[i]
        if id(g) in seen:
            continue
        seen.add(id(g))
        lead = rows[i]           # highest score: its confidence and class
        if len(g) == 1:
            out.append(lead)
            continue
        x1, y1 = min(rows[k][0] for k in g), min(rows[k][1] for k in g)
        x2, y2 = max(rows[k][2] for k in g), max(rows[k][3] for k in g)
        bw, bh = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
        polys = []
        for k in g:
            r = rows[k]
            rw, rh = r[2] - r[0], r[3] - r[1]
            for p in r[5] or (((0, 0), (1, 0), (1, 1), (0, 1)),):
                polys.append(tuple(
                    (round((px * rw + r[0] - x1) / bw, 5),
                     round((py * rh + r[1] - y1) / bh, 5)) for px, py in p))
        out.append((x1, y1, x2, y2, lead[4], tuple(polys)) + tuple(lead[6:]))
    return out


def _maybe_tiled(find_fn, frame, input_size, mode, weld=False):
    """SAHI-style slicing for small objects. A 640-input model squeezes
    a 4K frame down 6x, so a 40px face/plate becomes a 7px smudge it
    cannot see. When the frame's long side is >=2.6x the model input
    (mode "auto"; "on" forces, "off" disables), run the detector on an
    overlapping tile grid IN ADDITION to the full frame, offset the
    boxes back, and NMS-merge preserving row tails (poly/cls — polys
    are box-normalized so they survive the offset untouched). The
    full-frame pass always runs first: tiling can only ADD detections,
    never lose one. weld=True (person, screens) joins the views of one body
    by outline instead of suppressing boxes; without outlines it changes
    nothing."""
    h, w = frame.shape[:2]
    ratio = max(w, h) / max(1, input_size)
    rows = [tuple(r) for r in find_fn(frame)]
    views = [(0, 0, w, h)] * len(rows)
    if mode == "off" or (mode == "auto" and ratio < 2.6) or ratio < 1.2:
        if weld and any(len(r) > 5 and r[5] for r in rows):
            return _weld_views(rows, views, (w, h))
        return rows
    n = 3 if ratio >= 5.2 else 2
    th, tw = h // n, w // n
    oy, ox = int(th * 0.15), int(tw * 0.15)
    for gy in range(n):
        for gx in range(n):
            x1, y1 = max(0, gx * tw - ox), max(0, gy * th - oy)
            x2 = min(w, (gx + 1) * tw + ox)
            y2 = min(h, (gy + 1) * th + oy)
            for r in find_fn(frame[y1:y2, x1:x2]):
                rows.append((r[0] + x1, r[1] + y1,
                             r[2] + x1, r[3] + y1) + tuple(r[4:]))
                views.append((x1, y1, x2, y2))
    if weld and any(len(r) > 5 and r[5] for r in rows):
        return _weld_views(rows, views, (w, h))
    rows.sort(key=lambda r: -float(r[4]))
    keep = []
    for r in rows:
        if all(_iou(r[:4], k[:4]) < 0.55 for k in keep):
            keep.append(r)
    return keep


def _head_box(row):
    """Head region from a person detection: with a silhouette, the bbox
    of the contour's top 32% (works across poses); else the top-centre
    slice of the box (upright assumption). Face detectors cannot see
    the BACK of a turned head — hair, ears and head shape identify
    people anyway — so the head category unions this in with faces.
    Returns (x1, y1, x2, y2) or None for degenerate inputs."""
    x1, y1, x2, y2 = [float(v) for v in row[:4]]
    w, h = x2 - x1, y2 - y1
    if w < 12 or h < 24:
        return None
    polys = row[5] if len(row) > 5 else ()
    if polys:
        pts = [(qx, qy) for pp in polys for qx, qy in pp if qy <= 0.32]
        if len(pts) >= 3:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            hx1, hx2 = x1 + min(xs) * w, x1 + max(xs) * w
            hy1, hy2 = y1 + min(ys) * h, y1 + max(ys) * h
            if hx2 - hx1 >= 8 and hy2 - hy1 >= 8:
                return (hx1, hy1, hx2, min(y2, hy2 + 0.06 * h))
    return (x1 + 0.22 * w, y1, x2 - 0.22 * w, y1 + 0.24 * h)


def _crop_hist(frame, b, polys=()):
    """Appearance fingerprint for tracking identity: HSV histogram of
    the TORSO BAND (silhouette mask ∩ 15-55% height — the clothing
    zone), or None for degenerate crops. Full-box and even full-
    silhouette histograms fail on skin-dominated subjects (two children
    in swimwear measured 0.66-0.87 correlation ACROSS people); the
    torso band separates them (same person 0.88+, different people
    0.46-0.62 on the real footage that caught a live identity swap)."""
    x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
    x2 = min(frame.shape[1], int(b[2]))
    y2 = min(frame.shape[0], int(b[3]))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    roi = frame[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    mask = np.zeros((rh, rw), np.uint8)
    for pts in polys or ():
        arr = np.array([[int(qx * rw), int(qy * rh)] for qx, qy in pts],
                       np.int32)
        if len(arr) >= 3:
            cv2.fillPoly(mask, [arr], 255)
    if not mask.any():
        mask[:] = 255
    tm = mask.copy()
    tm[:int(rh * 0.15)] = 0
    tm[int(rh * 0.55):] = 0
    if int(tm.sum()) < 255 * 64:      # band degenerate: whole mask
        tm = mask
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], tm, [16, 8], [0, 180, 0, 256])
    cv2.normalize(h, h)
    return h


def _seek_cap(cap, frame_idx, fps):
    """Position cap so the NEXT read() returns frame_idx — VERIFIED via
    _grab_frame's PTS check (a bare cap.set can land seconds early on
    some builds and every frame decoded after it is then mislabeled).
    Returns False when the position cannot be reached."""
    frame_idx = max(0, int(frame_idx))
    if frame_idx == 0:
        return bool(cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0))
    fps = fps or 30.0
    return _grab_frame(cap, (frame_idx - 1) / fps, fps) is not None


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-9)


def _track_person_dense(video, box, t_ref, t0, t1, det, log,
                        step_frames=2, cancelled=None):
    """Follow the PERSON inside a user-drawn box using the person
    detector itself: per-frame detections give body-tight boxes (and
    silhouette polygons from -seg models), so the blur hugs the body
    instead of a drifting rectangle — no scale problems, no appearance
    drift, ever. Association keeps the lock on the SEEDED person even
    with others in frame (see the guards in the loop). Misses FAIL
    CLOSED: the box freezes (full-box blur, no stale silhouette) for a
    0.8s grace, then the track goes DORMANT — no samples (nothing
    visible to blur) but the window keeps being scanned, and the SAME
    subject is re-acquired when it reappears (size band + appearance
    fingerprint + bystander cannot-link). A frame exit is treated the
    same way: the frame edge is just another occluder, and a subject
    who walks out and back in is re-covered automatically. Tracks end
    only at the window edges.

    Returns [(t, box, score, poly)] — or [] when no person overlaps the
    drawn box at t_ref (caller falls back to the generic tracker)."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(step_frames)) / fps
    t_ref = min(max(t_ref, t0), t1)
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0

    def _frame(t):
        return _grab_frame(cap, t, fps)

    def _poly(d):
        return tuple(d[5]) if len(d) > 5 and d[5] else ()

    def _cls(d):
        return int(d[6]) if len(d) > 6 else 0

    # tracking mode: decode EVERY COCO class — the drawn box may hold a
    # person, a bird, a ball, a laptop… whatever it is, follow THAT
    prev_any = getattr(det, "want_any", False)
    det.want_any = True
    try:
        dbox = tuple(float(v) for v in box)
        darea = max((dbox[2] - dbox[0]) * (dbox[3] - dbox[1]), 1e-9)
        # the user pointed at something REAL: one unreadable or
        # motion-blurred frame at exactly t_ref must not kill the track
        # (a real scan lost a whole window this way). Try t_ref first,
        # then nearby frames inside the window.
        best, bsc, seed_t = None, 0.0, t_ref
        read_fail = 0
        for dt in (0.0, 0.33, -0.33, 0.66, -0.66, 1.0, -1.0):
            ts = t_ref + dt
            if ts < t0 - 1e-6 or ts > t1 + 1e-6:
                continue
            fr0 = _frame(ts)
            if fr0 is None:
                read_fail += 1
                continue
            for d in det.find(fr0):
                db = tuple(float(v) for v in d[:4])
                ovx = max(0.0, min(dbox[2], db[2]) - max(dbox[0], db[0]))
                ovy = max(0.0, min(dbox[3], db[3]) - max(dbox[1], db[1]))
                # IoU plus how much of the DRAWN box the object covers —
                # a tight torso-only box around a full body seeds cleanly
                sc = _iou(dbox, db) + 0.5 * (ovx * ovy) / darea
                if sc > bsc:
                    best, bsc = d, sc
            if best is not None and bsc >= 0.15:
                seed_t = ts
                seed_frame = fr0
                if dt:
                    log("      track: seeded %.2fs away from the marked "
                        "frame (the marked frame had no clear detection)"
                        % abs(dt))
                break
        if read_fail:
            log("      track: NOTE — %d frame read(s) failed near t=%.1fs"
                % (read_fail, t_ref))
        if best is None or bsc < 0.15:
            return []
        t_ref = seed_t
        tcls = _cls(best)
        # The torso-band clothing histogram is a stable identity cue for
        # PEOPLE (same person measures 0.88+ across seconds, a different
        # child 0.46-0.62 — it caught a live child-to-child track theft).
        # It is NOT stable for animals/objects: a dog has no "torso
        # clothing", so its band is just fur that shifts with pose and
        # scale and dips below the veto threshold on a legitimate partial
        # occlusion or a walk up to the lens — the appearance veto then
        # wrongly froze the SAME dog's recovery. So appearance identity
        # is PERSON-ONLY (COCO class 0); animals/objects fall back to the
        # geometry + bystander cannot-link guards that were validated.
        appid = (tcls == 0)
        tname = (COCO_NAMES[tcls] if 0 <= tcls < len(COCO_NAMES)
                 else "object")
        log("      track: %s detected under the drawn box — following "
            "THAT %s with detector-tight masks" % (tname, tname))
        seed = tuple(float(v) for v in best[:4])
        samples = [(t_ref, seed, float(best[4]), _poly(best), tcls)]
        _last_log = time.time()
        # PROPAGATION ANCHOR (the MaskAnyone principle, sized to our
        # stack): identity is carried by a propagation tracker following
        # THE object's pixels frame to frame — like their SAM2
        # propagate_in_video — while per-frame detections only REFINE the
        # position with tight silhouettes. Detections never establish
        # identity, so a same-class look-alike elsewhere in the frame can
        # never be grabbed, and a detector blink leaves a LIVE moving box
        # (the anchor) instead of a frozen one.
        vit = _vittrack_factory(log)
        sc2 = 0.5               # anchor runs at half-scale like the
                                # generic path

        def _anchor_init(frame, b):
            if vit is None:
                return None
            try:
                tk = vit()
                sm = cv2.resize(frame, None, fx=sc2, fy=sc2)
                tk.init(sm, (int(b[0] * sc2), int(b[1] * sc2),
                             max(8, int((b[2] - b[0]) * sc2)),
                             max(8, int((b[3] - b[1]) * sc2))))
                return tk
            except Exception:
                return None
        for direction in (1, -1):
            cur = list(seed)
            held = False
            hold_t = 0.0        # seconds spent frozen (grace timer)
            det_gap = 0.0       # seconds since the last DETECTOR hit
            last_poly = _poly(best)     # most recent live silhouette
            watching = False    # dormant: subject hidden, no blur, but
                                # keep scanning for its re-emergence
            bystanders = []     # same-class objects VISIBLE while ours
                                # was hidden — by the cannot-link
                                # principle they can never BE it
            ref_hist = _crop_hist(seed_frame, seed, _poly(best)) \
                if appid else None
            trk = _anchor_init(seed_frame, seed)
            # reference size for the size-flip guard: grows fast, shrinks
            # SLOWLY — an occlusion sliver must not drag it down, or the
            # full-size re-appearance gets rejected as a "different"
            # object (ended a real track mid-window)
            ref_a = max((seed[2] - seed[0]) * (seed[3] - seed[1]), 1e-9)
            t = t_ref
            if direction == 1:  # forward: sequential reads, no re-seeking
                # robust prime: positions the decoder just past t_ref's
                # frame even when random POS_MSEC seek fails on this file
                _grab_frame(cap, t_ref, fps)
                rev = None
            else:
                # backward: chunked forward reads served in reverse — a
                # per-step backward seek decodes keyframe-to-target every
                # step (from frame ZERO on a single-keyframe export)
                rev = _RevReader(cap, fps)
            while True:
                if cancelled is not None and cancelled():
                    raise PipelineCancelled()
                t2 = t + direction * step
                if t2 < t0 - 1e-6 or t2 > t1 + 1e-6:
                    break
                if direction == 1:
                    fr = None
                    for _ in range(max(1, int(step_frames))):
                        ok0, f0 = cap.read()
                        if not ok0:
                            fr = None
                            break
                        fr = f0
                else:
                    fr = rev.get(t2)
                if fr is None:
                    break
                # 1. PROPAGATE the pixel anchor (MaskAnyone principle:
                # a propagation tracker carries the object between
                # detector hits). VitTrack is weaker than their SAM2 — it
                # can drift onto an occluder — so it NEVER decides
                # identity; it only bridges detector blinks below, and
                # only while it still AGREES with the last detection.
                vbox, vscore = None, 0.0
                if trk is not None and not watching:
                    try:
                        sm = cv2.resize(fr, None, fx=sc2, fy=sc2)
                        okv, bb = trk.update(sm)
                        vscore = float(trk.getTrackingScore())
                        if okv and vscore >= 0.20:
                            vbox = [bb[0] / sc2, bb[1] / sc2,
                                    (bb[0] + bb[2]) / sc2,
                                    (bb[1] + bb[3]) / sc2]
                    except Exception:
                        vbox = None
                if vbox is not None:
                    # an anchor box that ballooned (or collapsed) past the
                    # detection size band has DRIFTED off the object — on
                    # real footage it exploded to a near-frame box over a
                    # look-alike after the subject left, then "confirmed"
                    # the wrong handoff. A drifted anchor is no anchor.
                    va = (vbox[2] - vbox[0]) * (vbox[3] - vbox[1])
                    if not 0.33 <= va / ref_a <= 3.0:
                        vbox = None
                # 2. IDENTITY: chain to the LAST CONFIDENT position.
                # Same-class detections must overlap it (per-frame steps
                # mean genuine motion always overlaps) and must not be a
                # sudden size flip (>3x either way = a different animal —
                # a look-alike's close-up head box, on real footage).
                # No nearest-distance fallback, ever.
                dets = [d for d in det.find(fr) if _cls(d) == tcls]
                if watching:
                    # DORMANT: the subject is hidden — paint nothing
                    # (nothing visible can leak), but keep watching for
                    # its re-emergence until the window edge. First keep
                    # following the bystanders: objects that stayed
                    # visible while ours was hidden can never BE ours.
                    for j, bb in enumerate(bystanders):
                        bm, bi2 = None, 0.2
                        for d in dets:
                            db = [float(v) for v in d[:4]]
                            i2 = _iou(bb, db)
                            if i2 > bi2:
                                bm, bi2 = db, i2
                        if bm is not None:
                            bystanders[j] = bm
                    cand = None
                    for d in dets:
                        db = [float(v) for v in d[:4]]
                        ar = (db[2] - db[0]) * (db[3] - db[1]) / ref_a
                        if not 0.33 <= ar <= 3.0:
                            continue
                        if any(_iou(db, bb) >= 0.30 for bb in bystanders):
                            continue
                        if ref_hist is not None:
                            ch = _crop_hist(fr, db, _poly(d))
                            # a much larger candidate (par > 1.8) demands a
                            # same-PERSON-grade match (0.80), not the base
                            # 0.55 — else a larger foreground look-alike
                            # re-acquires a dormant track (the pink-suit
                            # child scored 0.71, over 0.55 but under 0.80)
                            thr = 0.80 if ar > 1.8 else 0.55
                            if ch is not None and cv2.compareHist(
                                    ref_hist, ch,
                                    cv2.HISTCMP_CORREL) < thr:
                                continue
                        cand = d
                        break
                    if cand is not None:
                        watching = False
                        held = False
                        hold_t = 0.0
                        det_gap = 0.0
                        cur = [float(v) for v in cand[:4]]
                        na = (cur[2] - cur[0]) * (cur[3] - cur[1])
                        ref_a += ((0.5 if na > ref_a else 0.05)
                                  * (na - ref_a))
                        last_poly = _poly(cand)
                        if appid:
                            nh = _crop_hist(fr, cur, last_poly)
                            if nh is not None:
                                ref_hist = nh
                        samples.append((t2, tuple(cur), float(cand[4]),
                                        last_poly, tcls))
                        trk = _anchor_init(fr, cur) or trk
                        log("      track: %s re-acquired at t=%.1fs — "
                            "it was hidden, coverage resumes" % (tname, t2))
                    t = t2
                    continue
                pick, bi = None, 0.0
                frag, fcov = None, 0.0
                n_rivals = 0
                for d in dets:
                    db = [float(v) for v in d[:4]]
                    ar = (db[2] - db[0]) * (db[3] - db[1]) / ref_a
                    if not 0.33 <= ar <= 3.0:
                        if ar < 0.33:
                            # a small same-class piece mostly inside the
                            # held box: the object PEEKING past an
                            # occluder — remember it for masking below
                            ovx = (min(cur[2], db[2])
                                   - max(cur[0], db[0]))
                            ovy = (min(cur[3], db[3])
                                   - max(cur[1], db[1]))
                            da = max((db[2] - db[0])
                                     * (db[3] - db[1]), 1e-9)
                            fc = max(0.0, ovx) * max(0.0, ovy) / da
                            if fc > fcov:
                                frag, fcov = d, fc
                        continue
                    i2 = _iou(cur, db)
                    if i2 >= 0.10:
                        n_rivals += 1
                    if i2 > bi:
                        pick, bi = d, i2
                if bi < 0.10:
                    pick = None
                if pick is not None:
                    # SUSPICIOUS SIZE HANDOFF: a same-class detection much
                    # larger than our tracked object (par > 1.8) is either
                    # a look-alike sliding past at weak overlap OR a larger
                    # FOREGROUND person whose box ENGULFS the small tracked
                    # subject at moderate overlap — the pink-suit child at
                    # t=25.5s on real footage was 2.67x the tracked box in
                    # ONE frame (IoU 0.37, just past the old bi<0.30 gate)
                    # and her skin-heavy torso scraped past the 0.65 veto
                    # at 0.71. A subject can't triple in size in 1/30s, so
                    # a jump that big needs POSITIVE proof it is still ours,
                    # at ANY overlap: the anchor agreeing, or (person
                    # tracks) a same-PERSON-grade appearance match (>= 0.80
                    # — the gap between the subject's own 0.94+ and a
                    # look-alike's 0.71). Else drop it and let coverage
                    # freeze on the last true position (fail closed).
                    pb = [float(v) for v in pick[:4]]
                    pa = (pb[2] - pb[0]) * (pb[3] - pb[1])
                    ca = max((cur[2] - cur[0]) * (cur[3] - cur[1]), 1e-9)
                    # a jump vs the CURRENT box (a bigger object engulfing
                    # us THIS frame — the pink-suit child was 2.67x the
                    # tracked box) OR vs the slow reference (a look-alike
                    # bigger than the subject has ever been). ref_a alone
                    # missed it: it had grown while the subject was close
                    # earlier, so pa/ref_a fell under 1.8 even as pa/current
                    # hit 2.67. Use both.
                    par = max(pa / ca, pa / ref_a)
                    if par > 1.8:
                        # For a PERSON, appearance is the AUTHORITY: the
                        # VitTrack anchor drifts onto a larger look-alike
                        # during the handoff and would rubber-stamp it
                        # (on this footage it confirmed the pink-suit
                        # child at t=25.5s), so a big jump needs a
                        # same-person-grade torso match (>= 0.80 — the gap
                        # between the subject's own 0.94+ and the
                        # look-alike's 0.71), NOT the anchor. Only when
                        # there is no appearance cue (animals/objects) do
                        # we fall back to the anchor.
                        if ref_hist is not None:
                            ch2 = _crop_hist(fr, pb, _poly(pick))
                            ok = (ch2 is not None and cv2.compareHist(
                                    ref_hist, ch2,
                                    cv2.HISTCMP_CORREL) >= 0.80)
                        else:
                            ok = (vbox is not None and vscore >= 0.35
                                  and _iou(pb, vbox) >= 0.25)
                        if not ok:
                            if not held:
                                log("      track: refused a %.1fx size "
                                    "jump at t=%.1fs — a larger look-alike, "
                                    "not the tracked %s" % (par, t2, tname))
                            pick = None
                # APPEARANCE veto on EVERY accept (PERSON tracks only —
                # ref_hist is None otherwise; see `appid`). A crossing
                # between similar-sized people is decided by IoU alone,
                # and on real footage a walking child stole the track
                # GRADUALLY — each frame overlapped the previous box, no
                # rival was visible, and every mixed accept re-painted
                # the fingerprint toward the thief. Two defenses: the
                # fingerprint is a SLOW EMA (below) that a 1s crossing
                # cannot repaint, and every accept must resemble it —
                # torso-band histogram correlation >= 0.55 (same person
                # measures 0.88+ across seconds, a different child
                # 0.46-0.62), tightened to 0.65 when the accept is
                # discontinuous, contested, weak, or a sudden size jump.
                #   The veto fires WHILE HELD too: the theft's decisive
                # moment is the held/frozen recovery, when the real
                # subject is occluded and the look-alike is the only
                # candidate overlapping the frozen box — skipping the
                # veto there let the pink-suited child be grabbed during
                # recovery (the exact reported swap). This is safe
                # because it is PERSON-ONLY: an animal/object (no stable
                # torso clothing) never runs it, so a dog's legitimate
                # scale/pose change on recovery is judged by geometry +
                # bystander cannot-link, not appearance.
                if pick is not None and ref_hist is not None:
                    pb2 = [float(v) for v in pick[:4]]
                    pna = (pb2[2] - pb2[0]) * (pb2[3] - pb2[1])
                    cna = max((cur[2] - cur[0]) * (cur[3] - cur[1]), 1e-9)
                    strict = (det_gap > 0 or n_rivals >= 2 or bi < 0.5
                              or pna > 1.5 * cna)
                    ch = _crop_hist(fr, pb2, _poly(pick))
                    if ch is not None and cv2.compareHist(
                            ref_hist, ch, cv2.HISTCMP_CORREL) \
                            < (0.65 if strict else 0.55):
                        if not held:
                            log("      track: rejected a look-alike at "
                                "t=%.1fs (appearance mismatch) — the "
                                "%s is hidden or obscured" % (t2, tname))
                        pick = None
                if pick is not None:
                    held = False
                    hold_t = 0.0
                    det_gap = 0.0
                    cur = [float(v) for v in pick[:4]]
                    na = (cur[2] - cur[0]) * (cur[3] - cur[1])
                    ref_a += (0.5 if na > ref_a else 0.05) * (na - ref_a)
                    last_poly = _poly(pick)
                    nh = _crop_hist(fr, cur, last_poly) if appid else None
                    if nh is not None:
                        if ref_hist is None:
                            ref_hist = nh
                        else:
                            # SLOW blend: identity memory must outlive a
                            # crossing — full replacement let mixed
                            # occlusion crops repaint it in under a
                            # second (the gradual-capture failure)
                            ref_hist = ref_hist * 0.9 + nh * 0.1
                            cv2.normalize(ref_hist, ref_hist)
                    samples.append((t2, tuple(cur), float(pick[4]),
                                    last_poly, tcls))
                    # re-anchor EVERY confident hit: drift can never
                    # accumulate past one blink (their SAM2 refreshes its
                    # memory each frame; this is our equivalent)
                    trk = _anchor_init(fr, cur) or trk
                elif (vbox is not None and vscore >= 0.35
                        and _iou(vbox, cur) >= 0.20
                        and det_gap + step <= 0.8):
                    # detector blinked and the anchor still agrees with
                    # the last detection: ride it — coverage moves WITH
                    # the object instead of freezing (no lag, no float).
                    # A drifted anchor fails the agreement test and is
                    # ignored. Rides bridge BLINKS only (<=0.8s without a
                    # detection): an unbounded ride let the anchor carry a
                    # box around the frame long after the subject left —
                    # the floating-blur failure — so past a blink's length
                    # the track freezes and ends like any other loss.
                    held = False
                    hold_t = 0.0
                    det_gap += step
                    cur = vbox
                    # paint the LAST silhouette stretched over the ridden
                    # box (slightly inflated for staleness) instead of a
                    # bare rectangle — the object is still visible, the
                    # detector just blinked, and a block-shaped blur over
                    # a visible subject reads as "gave up"
                    ew = 0.06 * (cur[2] - cur[0])
                    eh = 0.06 * (cur[3] - cur[1])
                    samples.append((t2, (cur[0] - ew, cur[1] - eh,
                                         cur[2] + ew, cur[3] + eh),
                                    round(0.1 * vscore, 3),
                                    last_poly, tcls))
                elif frag is not None and fcov >= 0.5:
                    # the object is PARTLY visible: a small same-class
                    # detection sits mostly inside the held box (a head
                    # peeking past an occluder, on real footage). It must
                    # never steal identity or resize the track — slivers
                    # did, badly — but it MUST be masked: emit the union
                    # of held box and fragment, masking the fragment's
                    # own silhouette snugly plus the held box as a
                    # region, so the visible part is covered tight and
                    # the uncertain part stays covered.
                    held = False
                    hold_t = 0.0
                    det_gap = 0.0       # the object is visibly here
                    fb = [float(v) for v in frag[:4]]
                    cc = (max(0.0, cur[0]), max(0.0, cur[1]),
                          min(float(W), cur[2]), min(float(H), cur[3]))
                    ub = (min(cc[0], fb[0]), min(cc[1], fb[1]),
                          max(cc[2], fb[2]), max(cc[3], fb[3]))
                    uw = max(1e-6, ub[2] - ub[0])
                    uh = max(1e-6, ub[3] - ub[1])
                    fpoly = _poly(frag)
                    if fpoly:
                        polys = [(((cc[0] - ub[0]) / uw,
                                   (cc[1] - ub[1]) / uh),
                                  ((cc[2] - ub[0]) / uw,
                                   (cc[1] - ub[1]) / uh),
                                  ((cc[2] - ub[0]) / uw,
                                   (cc[3] - ub[1]) / uh),
                                  ((cc[0] - ub[0]) / uw,
                                   (cc[3] - ub[1]) / uh))]
                        fw = max(1e-6, fb[2] - fb[0])
                        fh = max(1e-6, fb[3] - fb[1])
                        for pts in fpoly:
                            polys.append(tuple(
                                ((qx * fw + fb[0] - ub[0]) / uw,
                                 (qy * fh + fb[1] - ub[1]) / uh)
                                for qx, qy in pts))
                        samples.append((t2, ub, float(frag[4]),
                                        tuple(polys), tcls))
                    else:
                        samples.append((t2, ub, float(frag[4]),
                                        (), tcls))
                else:
                    # both the detector and the anchor are blind: freeze
                    # the last box CLAMPED to the frame for a short grace,
                    # then end. Never guess a position.
                    if not held:
                        held = True
                        hold_t = 0.0
                        log("      track: %s lost at t=%.1fs — holding "
                            "its last box briefly" % (tname, t2))
                    hold_t += step
                    det_gap += step
                    if hold_t > 0.8:
                        # hidden past a blink's length: go DORMANT
                        # instead of ending — stop painting blur (the
                        # subject is not visible) but keep watching this
                        # window for its re-emergence. Every same-class
                        # object visible RIGHT NOW is a bystander and is
                        # barred from ever inheriting the track.
                        watching = True
                        bystanders = [[float(v) for v in d[:4]]
                                      for d in dets]
                        log("      track: %s hidden at t=%.1fs — pausing "
                            "the blur and watching for it to reappear"
                            % (tname, t2))
                        t = t2
                        continue
                    clamp = (max(0.0, cur[0]), max(0.0, cur[1]),
                             min(float(W), cur[2]), min(float(H), cur[3]))
                    # a box that slid fully off-frame clamps to nothing —
                    # emit no sample for it (nothing visible to cover)
                    if clamp[2] - clamp[0] >= 8 and clamp[3] - clamp[1] >= 8:
                        samples.append((t2, clamp, 0.0, (), tcls))
                if time.time() - _last_log >= 3.0:
                    _last_log = time.time()
                    log("        …tracking %s to t=%.1fs (%d samples)"
                        % ("forward" if direction > 0 else "backward",
                           t2, len(samples)))
                t = t2
    finally:
        det.want_any = prev_any
        cap.release()
    samples.sort(key=lambda s: s[0])
    return samples


def track_manual_region(video, box, t_ref, t0, t1, cb=None,
                        step_frames=2, thr=0.55, scale=0.5,
                        person_det=None):
    """Track a user-drawn screen-space box through [t0, t1], starting
    from its appearance at t_ref and walking both directions. This powers
    targeted redaction: circle anything the detectors don't know (a
    tattoo, a badge, a specific person) on one frame, pick the time
    window, and the blur follows it.

    Primary engine: cv2.TrackerVit (learned tracker, auto-downloaded
    pinned model) — survives scale change, turning, and appearance drift
    that plain template matching cannot (a subject walking toward the
    camera killed the old matcher in ~1s; VitTrack held the full clip).
    Fallback engine: multi-scale template matching (NCC on half-scale
    smoothed grayscale, template refresh gated on confidence >0.80).

    FAIL CLOSED on loss: when the engine loses the object mid-frame, the
    box FREEZES in place and coverage continues to the window edge — the
    blur may go stale but it never silently vanishes (the old behaviour
    ended the span, un-blurring the subject; a real user hit this).
    Coverage only ENDS early when the object visibly leaves the frame
    (frozen box touching the frame edge). Held samples carry score 0.0
    so review can show where the lock was lost.

    Returns [(t, (x1, y1, x2, y2), score), ...] sorted by t — screen-space
    boxes, one per step_frames. Empty if the video/box is unusable."""
    log = (cb.log if cb else print)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(step_frames)) / fps
    t_ref = min(max(t_ref, t0), t1)
    W = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
    H = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0

    def _frame(t):
        return _grab_frame(cap, t, fps)

    def _left_frame(b):
        # the object is gone only when the box CENTER walks off-screen —
        # a box mid-dip can balloon to touch every edge while the object
        # is still dead centre (seen on real footage)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        return not (0.02 * W < cx < 0.98 * W and 0.02 * H < cy < 0.98 * H)

    if (box[2] - box[0]) * scale < 8 or (box[3] - box[1]) * scale < 8:
        cap.release()
        log("      track: region too small to track reliably")
        return []

    if person_det is not None:
        # a drawn box that CONTAINS A PERSON gets detector-driven
        # tracking: body-tight boxes + silhouettes every frame, immune
        # to the scale/appearance drift that plagues generic trackers
        try:
            # detector masks are repainted at every sample; at the default
            # 2-frame cadence the outline visibly STEPS/flickers at half
            # the frame rate (real footage) — detect EVERY frame instead
            ps = _track_person_dense(video, box, t_ref, t0, t1,
                                     person_det, log, step_frames=1,
                                     cancelled=(cb.cancelled if cb else None))
        except Exception as e:
            log("      track: person-detector path failed (%s) — using "
                "the generic tracker" % e)
            ps = []
        if ps:
            live = sum(1 for x in ps if x[2] > 0.0) / float(len(ps))
            if live >= 0.5:
                cap.release()
                return ps
            # the detector barely sees this object (marginal class, odd
            # angle) — frozen coverage would win over live tracking.
            # The generic tracker follows pixels and will do better.
            log("      track: the detector only saw the object in %d%% "
                "of frames — using the generic tracker instead"
                % round(live * 100))
        else:
            log("      track: nothing recognizable under the drawn box — "
                "tracking the region as a generic object")

    samples = [(t_ref, (float(box[0]), float(box[1]),
                        float(box[2]), float(box[3])), 1.0)]
    _last_log = time.time()

    def _hold_rest(t, cur, direction, out):
        """Fail-closed coverage: freeze the box and emit it to the window
        edge (unless the object left the frame — nothing to protect)."""
        if _left_frame(cur):
            log("      track: object left the frame at t=%.1fs — "
                "coverage ends there" % t)
            return
        log("      track: LOST the object at t=%.1fs — holding the last "
            "box to the window edge (review and trim if needed)" % t)
        t2 = t + direction * step
        while t0 - 1e-6 <= t2 <= t1 + 1e-6:
            out.append((t2, (cur[0], cur[1], cur[2], cur[3]), 0.0))
            t2 += direction * step

    vit = _vittrack_factory(log)
    if vit is not None:
        fr0 = None
        for dt in (0.0, 0.066, -0.066, 0.33, -0.33, 1.0):
            ts = t_ref + dt
            if ts < t0 - 1e-6 or ts > t1 + 1e-6:
                continue
            fr0 = _frame(ts)
            if fr0 is not None:
                t_ref = ts
                break
        if fr0 is None:
            log("      track: could not READ the video near t=%.1fs — "
                "cannot start tracking there (is the clip shorter than "
                "expected?)" % t_ref)
            cap.release()
            return []
        sm0 = cv2.resize(fr0, None, fx=scale, fy=scale)
        for direction in (1, -1):
            trk = vit()
            trk.init(sm0, (int(box[0] * scale), int(box[1] * scale),
                           max(8, int((box[2] - box[0]) * scale)),
                           max(8, int((box[3] - box[1]) * scale))))
            cur = [float(v) for v in box]
            held = False
            t = t_ref
            if direction == 1:  # forward: sequential reads, no re-seeking
                # robust prime: positions the decoder just past t_ref's
                # frame even when random POS_MSEC seek fails on this file
                _grab_frame(cap, t_ref, fps)
                rev = None
            else:
                # backward: chunked forward reads served in reverse — a
                # per-step backward seek decodes keyframe-to-target every
                # step (from frame ZERO on a single-keyframe export)
                rev = _RevReader(cap, fps)
            while True:
                if cb is not None and cb.cancelled():
                    raise PipelineCancelled()
                t2 = t + direction * step
                if t2 < t0 - 1e-6 or t2 > t1 + 1e-6:
                    break
                if direction == 1:
                    fr = None
                    for _ in range(max(1, int(step_frames))):
                        ok0, fr0_ = cap.read()
                        if not ok0:
                            fr = None
                            break
                        fr = fr0_
                else:
                    fr = rev.get(t2)
                if fr is None:
                    break
                ok, bb = trk.update(cv2.resize(fr, None,
                                               fx=scale, fy=scale))
                score = float(trk.getTrackingScore())
                nb = None
                if ok:
                    x, y, w, h = bb
                    nb = [x / scale, y / scale,
                          (x + w) / scale, (y + h) / scale]
                if nb is not None and score >= 0.30:
                    cur = nb
                    held = False
                    if _left_frame(cur):
                        log("      track: object left the frame at "
                            "t=%.1fs — coverage ends there" % t2)
                        break
                    samples.append((t2, tuple(cur), score))
                elif nb is not None and score >= 0.15:
                    # uncertain: the box may be loose OR drifting. Blur
                    # the UNION of it and the last confident box — covers
                    # either way (over-blur beats under-blur) — and keep
                    # following so a re-lock resumes cleanly.
                    if not held:
                        held = True
                        log("      track: weak lock at t=%.1fs — blur "
                            "widens to cover the uncertainty until the "
                            "tracker re-locks" % t2)
                    u = (min(cur[0], nb[0]), min(cur[1], nb[1]),
                         max(cur[2], nb[2]), max(cur[3], nb[3]))
                    samples.append((t2, u, 0.0))
                else:
                    # truly lost: do NOT move the blur on a guess —
                    # freeze it; the tracker keeps looking each frame and
                    # resumes the moment it re-locks (score recovers)
                    if not held:
                        held = True
                        log("      track: LOST the object at t=%.1fs — "
                            "blur holds its last position until the "
                            "tracker re-acquires" % t2)
                    samples.append((t2, tuple(cur), 0.0))
                if time.time() - _last_log >= 3.0:
                    _last_log = time.time()
                    log("        …tracking %s to t=%.1fs (%d samples)"
                        % ("forward" if direction > 0 else "backward",
                           t2, len(samples)))
                t = t2
        cap.release()
        samples.sort(key=lambda s: s[0])
        return samples

    # ---- template fallback (no TrackerVit / no model) ----------------
    def _gray(t):
        fr = _frame(t)
        if fr is None:
            return None
        g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), None,
                       fx=scale, fy=scale)
        return cv2.GaussianBlur(g, (3, 3), 0)

    g0 = _gray(t_ref)
    if g0 is None:
        cap.release()
        return []
    gh, gw = g0.shape[:2]
    x1 = max(0, int(box[0] * scale)); y1 = max(0, int(box[1] * scale))
    x2 = min(gw, int(box[2] * scale)); y2 = min(gh, int(box[3] * scale))
    if x2 - x1 < 8 or y2 - y1 < 8:
        cap.release()
        log("      track: region too small to track reliably")
        return []
    tmpl0 = g0[y1:y2, x1:x2]
    if float(tmpl0.std()) < 4:
        log("      track: NOTE — region has very little texture; the match "
            "may lose it quickly. Consider a slightly larger box.")

    for direction in (1, -1):
        cur = list(box)
        tmpl = tmpl0.copy()
        s_cum = 1.0                 # cumulative scale vs the drawn box
        t = t_ref
        while True:
            t2 = t + direction * step
            if t2 < t0 - 1e-6 or t2 > t1 + 1e-6:
                break
            g = _gray(t2)
            if g is None:
                break
            th_, tw_ = tmpl.shape
            m = int(max(16, 1.5 * max(tw_, th_)))
            rx1 = max(0, int(cur[0] * scale) - m)
            ry1 = max(0, int(cur[1] * scale) - m)
            rx2 = min(g.shape[1], int(cur[2] * scale) + m)
            ry2 = min(g.shape[0], int(cur[3] * scale) + m)
            best = None             # (score, gx, gy, f, tw2, th2)
            for f in (0.93, 1.0, 1.075):
                if not 0.4 <= s_cum * f <= 3.0:
                    continue        # runaway scale = drift, not zoom
                tw2, th2 = int(tw_ * f), int(th_ * f)
                if (tw2 < 8 or th2 < 8 or rx2 - rx1 < tw2
                        or ry2 - ry1 < th2):
                    continue
                tm = tmpl if f == 1.0 else cv2.resize(tmpl, (tw2, th2))
                res = cv2.matchTemplate(g[ry1:ry2, rx1:rx2], tm,
                                        cv2.TM_CCOEFF_NORMED)
                _, mx, _, loc = cv2.minMaxLoc(res)
                if best is None or mx > best[0]:
                    best = (mx, rx1 + loc[0], ry1 + loc[1], f, tw2, th2)
            if best is None or best[0] < thr:
                _hold_rest(t, cur, direction, samples)
                break
            mx, gx, gy, f, tw2, th2 = best
            s_cum *= f
            nx, ny = gx / scale, gy / scale
            cur = [nx, ny, nx + tw2 / scale, ny + th2 / scale]
            samples.append((t2, (cur[0], cur[1], cur[2], cur[3]),
                            float(mx)))
            if mx > 0.80:           # confident: adopt current appearance
                cand = g[gy:gy + th2, gx:gx + tw2]
                if cand.shape == (th2, tw2):
                    tmpl = cand.copy()
            if time.time() - _last_log >= 3.0:
                _last_log = time.time()
                log("        …tracking %s to t=%.1fs (%d samples)"
                    % ("forward" if direction > 0 else "backward",
                       t2, len(samples)))
            t = t2
    cap.release()
    samples.sort(key=lambda s: s[0])
    return samples


def group_persons(dets, video, cb=None):
    """Cluster dense FACE tracks by facial IDENTITY so review shows one
    card per PERSON — one blur/keep decision applied to every appearance.
    Nobody blurs a face in one clip and leaves the same face visible in
    another; per-person is the decision users are actually making.

    Uses SFace embeddings (OpenCV zoo, Apache-2.0, auto-downloaded ~38 MB
    like YuNet) aligned via YuNet landmarks on each track's best frames.
    The 0.40 cosine threshold is CONSERVATIVE (same person measures ~0.9,
    different people ~0.0-0.35): a missed merge only shows an extra card,
    but a wrong merge could hide someone inside a kept person. Tracks
    where no face embeds (junk detections, extreme profiles, faces too
    small to identify) keep person=-1 and stay individual cards.

    Three defenses against WRONG merges (each validated on real crowd
    footage — a news studio with ~20 schoolchildren, where the original
    single-link union-find at 0.40 merged 83% of all face samples into
    ONE review card, hiding most of the room behind a single thumbnail):
      1. TEMPORAL CANNOT-LINK: tracks co-visible in the same frames for
         >0.5s are different people BY DEFINITION and never merge, no
         matter how similar their embeddings — the strongest signal, and
         model-free. (Embeddings measurably fail on similar-age children
         at broadcast resolution; co-visibility does not.) The 0.5s
         tolerance absorbs boundary flicker; the rare true dual
         appearance (a monitor wall showing the anchor) just costs an
         extra card — fail closed.
      2. CENTROID-linkage, not single-link: a track joins a cluster only
         if it matches the cluster's AVERAGE identity, so one noisy
         embedding can't chain strangers together.
      3. Embeddings only from re-detected faces >=32 px across — SFace on
         smaller crops is noise that links strangers.
    Cosine threshold 0.55: children of similar age measure 0.4-0.6 apart
    (adults ~0.0-0.35), so the old "conservative" 0.40 merged different
    kids; same-person tracks measure ~0.9 and still group fine. On the
    validation video: 21 persons in a room of ~22, every surviving merge
    a genuine re-appearance. Returns (embedded_tracks, n_persons)."""
    cb = cb or Callbacks()
    tracks = {}
    for d in dets:
        if getattr(d, "dense", False) and d.category == "face" \
                and getattr(d, "track", -1) >= 0:
            tracks.setdefault(d.track, []).append(d)
    if not tracks:
        return (0, 0)
    if not (hasattr(cv2, "FaceRecognizerSF_create")
            and hasattr(cv2, "FaceDetectorYN_create")):
        return (0, 0)
    mdir = _model_dir()
    sface = os.path.join(mdir, "face_recognition_sface_2021dec.onnx")
    yunet = os.path.join(mdir, "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(sface) or os.path.getsize(sface) < 10000:
        cb.log("      downloading SFace identity model (~38 MB, one time)…")
        _fetch_model(SFACE_URL, sface, sha256=SFACE_SHA256, log_fn=cb.log)
    if not os.path.exists(yunet) or os.path.getsize(yunet) < 10000:
        _fetch_model(YUNET_URL, yunet, sha256=YUNET_SHA256, log_fn=cb.log)
    rec = _make_sface(sface)
    det = _make_yunet(yunet, (320, 320), 0.5)
    cap = cv2.VideoCapture(video)
    fpsv = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cb.log("      person grouping: matching %d face track(s) by identity…"
           % len(tracks))
    _last_log = time.time()
    # Collect every needed frame up front and fetch in ASCENDING order
    # with forward-only decoding. Per-sample seeks decoded a real
    # single-keyframe 4K export from frame ZERO on every embedding grab
    # (the second quadratic site that file exposed, after the onset
    # walk-back): 3 grabs x 75 tracks of full-file decodes. Sorted
    # forward reads cost at most one pass of the file; on files where
    # seeking IS cheap the first large jump still seeks, and only a
    # measured-slow seek (>2 s) switches to roll-forward.
    reqs = []
    for tid, samples in tracks.items():
        best = sorted(samples, key=lambda d: -d.confidence)[:3]
        for d in best:
            t = min(max(d.last_seen, d.t_start), d.t_end)
            reqs.append((int(round(t * fpsv)), tid, d))
    reqs.sort(key=lambda r: r[0])
    _pos = {"i": 0, "slow": False}
    _memo = {"idx": -1, "fr": None}

    def _fetch(idx):
        if idx == _memo["idx"]:
            return _memo["fr"]
        gap = idx - _pos["i"]
        if gap < 0:
            return None                  # behind (rounding dupe): skip
        if gap > 300 and not _pos["slow"]:
            t0 = time.time()
            fr = _grab_frame(cap, idx / fpsv, fpsv)
            if time.time() - t0 > 2.0:
                _pos["slow"] = True      # sparse keyframes: stop seeking
            if fr is not None:
                _pos["i"] = idx + 1      # _grab_frame just read frame idx
                _memo.update(idx=idx, fr=fr)
                return fr
        fr = None
        while _pos["i"] <= idx:
            ok, fr = cap.read()
            if not ok:
                return None
            _pos["i"] += 1
        _memo.update(idx=idx, fr=fr)
        return fr

    feats_by = {}
    for n_done, (idx, tid, d) in enumerate(reqs):
        if cb.cancelled():
            raise PipelineCancelled()
        if time.time() - _last_log >= 3.0:
            _last_log = time.time()
            cb.log("        …%d/%d face samples embedded"
                   % (n_done + 1, len(reqs)))
        fr = _fetch(idx)
        if fr is None:
            continue
        sb = (d.cbox[0] + d.aoff[0], d.cbox[1] + d.aoff[1],
              d.cbox[2] + d.aoff[0], d.cbox[3] + d.aoff[1])
        # re-detect in a CROP around the known box, not the full frame:
        # only detections overlapping sb are ever used (IoU gate below),
        # and full-frame YuNet at 4K cost seconds per sample — 225
        # samples of it was the third hotspot the single-keyframe export
        # exposed. The crop is the box grown ~1.5x on each side, so a
        # slightly-shifted re-detection still lands inside.
        fh, fw = fr.shape[:2]
        mw = max(48, int(1.5 * (sb[2] - sb[0])))
        mh = max(48, int(1.5 * (sb[3] - sb[1])))
        ox1 = max(0, int(sb[0]) - mw)
        oy1 = max(0, int(sb[1]) - mh)
        ox2 = min(fw, int(sb[2]) + mw)
        oy2 = min(fh, int(sb[3]) + mh)
        crop = fr[oy1:oy2, ox1:ox2]
        if crop.size == 0:
            continue
        det.setInputSize((crop.shape[1], crop.shape[0]))
        _, rows = det.detect(crop)
        if rows is None:
            continue
        sb_rel = (sb[0] - ox1, sb[1] - oy1, sb[2] - ox1, sb[3] - oy1)
        rbest, riou = None, 0.2
        for r in rows:
            rb = (r[0], r[1], r[0] + r[2], r[1] + r[3])
            iou = _box_iou(rb, sb_rel)
            if iou > riou:
                rbest, riou = r, iou
        if rbest is None:
            continue
        if float(rbest[2]) < 32 or float(rbest[3]) < 32:
            continue        # too small to identify: noise embedding
        f = rec.feature(rec.alignCrop(crop, rbest)).flatten()
        n = float(np.linalg.norm(f))
        if n > 0:
            feats_by.setdefault(tid, []).append(f / n)
    embs = {}
    for tid, feats in feats_by.items():
        e = np.mean(feats, axis=0)
        embs[tid] = e / np.linalg.norm(e)
    cap.release()
    # centroid-linkage: big stable tracks seed clusters; each remaining
    # track joins only if it matches the cluster's AVERAGE identity. This
    # cannot chain through one noisy link the way single-link union-find
    # did (crowd footage merged most of the room into one "person").
    spans = {tid: (min(d.t_start for d in ds), max(d.t_end for d in ds))
             for tid, ds in tracks.items()}

    def _covis(a, b):
        return max(0.0, min(spans[a][1], spans[b][1])
                   - max(spans[a][0], spans[b][0]))

    order = sorted(embs, key=lambda t: (-len(tracks[t]), t))
    clusters = []            # [running_sum_vector, [track ids]]
    for t in order:
        e = embs[t]
        best, best_s = None, 0.55
        for c in clusters:
            # temporal cannot-link: on-screen at the same time for >0.5s
            # means different people, whatever the embeddings say
            if any(_covis(t, m) > 0.5 for m in c[1]):
                continue
            cen = c[0] / np.linalg.norm(c[0])
            s = float(np.dot(cen, e))
            if s >= best_s:
                best, best_s = c, s
        if best is None:
            clusters.append([e.copy(), [t]])
        else:
            best[0] = best[0] + e
            best[1].append(t)
    for pid, c in enumerate(clusters):
        for t in c[1]:
            for d in tracks[t]:
                d.person = pid
    return (len(embs), len(clusters))


def _scan_words(words):
    """Every word a scan record holds, alternative readings included."""
    alt = getattr(words, "alt", None)
    return list(words) + [w for a in alt for w in a] if alt else words


def _region_reads(words, cbox, text, fuzz, min_conf):
    """How a scan's words relate to a span: (same, other) — whether any
    word inside cbox still reads like `text`, and the normalized words
    there that read as something else. partial_ratio catches cursor-
    occluded or split reads of the SAME string ("errin" ~ "herrin")."""
    mx1, my1, mx2, my2 = cbox
    mt = PhiMemory.norm(text)
    same, other = False, []
    for txt, (x1, y1, x2, y2), conf in words:
        cxm, cym = (x1 + x2) / 2, (y1 + y2) / 2
        if conf < min_conf or not (mx1 - 6 <= cxm <= mx2 + 6
                                   and my1 - 4 <= cym <= my2 + 4):
            continue
        n = PhiMemory.norm(txt)
        if len(n) < 3:
            continue
        if fuzz.ratio(n, mt) >= 70 or fuzz.partial_ratio(n, mt) >= 85:
            same = True
        else:
            other.append(n)
    return same, other


def merge_detections(dets, hold, scans=None, bridge_gap=4.0, fuzz=None,
                     gap_check=None):
    """Chain detections of the same category whose content boxes overlap.

    Short gaps (within `hold`) chain unconditionally, as before. Longer gaps
    up to `bridge_gap` seconds are BRIDGED — kept blurred straight through —
    unless an intermediate scan positively saw different, readable text in
    that region (i.e. the content genuinely changed). An empty or unreadable
    region during the gap is treated as an OCR miss and stays covered:
    fail closed, never flash PII."""
    dets = sorted(dets, key=lambda d: d.t_start)
    merged = []
    mergeable = []  # Non-dense detections only

    def contradicted(m, t_from, t_to):
        """True only if the gap contains STABLE different text — the same
        different string read on two or more scans. A single divergent read
        is far more likely to be the mouse cursor sitting over the word (or
        another transient occlusion) garbling OCR than genuinely new content:
        real replacement text reads consistently, cursor garble varies every
        scan. Fail closed — an unstable read keeps the region blurred."""
        if not scans:
            return False
        mx1, my1, mx2, my2 = m.cbox
        seen = {}
        for st, _cum, words in scans:
            if not (t_from + 0.01 < st < t_to - 0.01):
                continue
            # an alternative reading that still sees the text outvotes a
            # garbled primary one: the content is there, keep covering it
            if fuzz and m.text and any(
                    _region_reads(a, m.cbox, m.text, fuzz, 0.6)[0]
                    for a in getattr(words, "alt", ())):
                continue
            for txt, (x1, y1, x2, y2), conf in words:
                if conf < 0.6:
                    continue
                cxm = (x1 + x2) / 2
                cym = (y1 + y2) / 2
                if mx1 - 6 <= cxm <= mx2 + 6 and my1 - 4 <= cym <= my2 + 4:
                    n = PhiMemory.norm(txt)
                    if fuzz:
                        mt = PhiMemory.norm(m.text)
                        # partial_ratio catches cursor-occluded reads of the
                        # SAME word ("errin" ~ "herrin"): those are evidence
                        # the word is still there, never evidence it changed
                        same = (fuzz.ratio(n, mt) >= 70
                                or fuzz.partial_ratio(n, mt) >= 85)
                    else:
                        same = False
                    if not same and len(n) >= 3:
                        seen[n] = seen.get(n, 0) + 1
                        if seen[n] >= 2:
                            return True
        return False

    for d in dets:
        d.last_seen = d.t_start
        if getattr(d, 'dense', False):
            merged.append(d)
            continue
        if not getattr(d, "dense", False):
            # dense samples keep their sub-frame hold: stamping them with the
            # multi-second OCR hold leaves every PAST position blurred for
            # `hold` seconds — a trail of stale boxes marching away from a
            # moving face. Their continuity across detector flicker and the
            # onset gap is handled per-track by smooth_dense_tracks().
            d.t_end = d.t_start + hold
        for m in reversed(mergeable):
            if m.category != d.category or not boxes_overlap(m.cbox, d.cbox):
                continue
            if getattr(d, "dense", False) or getattr(m, "dense", False):
                # dense face boxes are per-frame position samples of a possibly
                # moving face — never merge them, or the bounding box balloons
                # to cover the whole path. Each stands alone with its short
                # hold, so the blur rides the face frame by frame.
                continue
            # different readable text in the same spot is a DIFFERENT object
            # (e.g. names sliding through one row of an inner-scrolling list)
            # — never fuse them, or the region's text and its frames diverge
            if fuzz and m.text and d.text:
                _mn = PhiMemory.norm(m.text)
                _dn = PhiMemory.norm(d.text)
                if (fuzz.ratio(_mn, _dn) < 70
                        and fuzz.partial_ratio(_mn, _dn) < 85):
                    continue
            gap = d.t_start - m.last_seen
            ok = gap <= hold
            if not ok and not contradicted(m, m.last_seen, d.t_start):
                if gap <= bridge_gap:
                    ok = True
                elif gap_check is not None:
                    # beyond the configured bridge: ask the pixels. The file
                    # is checked at points inside the gap — bridge any length
                    # of gap the content verifiably persisted through, refuse
                    # if it visibly changed. The knob stops mattering.
                    ok = gap_check(m, m.last_seen, d.t_start)
            if ok:
                m.last_seen = max(m.last_seen, d.t_start)
                m.t_end = max(m.t_end, d.t_end)
                m.cbox = (min(m.cbox[0], d.cbox[0]), min(m.cbox[1], d.cbox[1]),
                          max(m.cbox[2], d.cbox[2]), max(m.cbox[3], d.cbox[3]))
                break
        else:
            merged.append(d)
            mergeable.append(d)

    # Tail extension: a span ends `hold` after its LAST positive detection,
    # but the text often outlives that detection — under heavy compression
    # the final scans read only fragments ('4111.' '1111-1111' '1111'),
    # which fail the full pattern yet are strong evidence the string is
    # still on screen (the benchmark's compressed card leaked exactly this
    # tail). Walk the scans PAST each span's last sighting: while a scan's
    # words in the region fuzzy-match the span text (the same same-word
    # test contradicted() uses), the content verifiably persisted — extend
    # coverage through that scan. A scan with no matching read stops the
    # walk, so a real scene change never accretes stale blur.
    if scans and fuzz:
        for m in merged:
            if getattr(m, "dense", False) or not m.text:
                continue
            for st, _cum, words in scans:
                if st <= m.last_seen + 0.01:
                    continue
                if st - m.last_seen > bridge_gap:
                    break
                if not _region_reads(_scan_words(words), m.cbox, m.text,
                                     fuzz, 0.5)[0]:
                    break
                m.last_seen = st
                m.t_end = max(m.t_end, st + hold)
    return merged


def _settled_from(ref, windows, after=(), thresh=0.6, half_thresh=0.7):
    """Index into `windows` (gray crops around a region, consecutive
    frames, the last one a frame OCR positively read as different content)
    of the first frame from which the region shows that final content and
    nothing of `ref` (the region while the old text was on screen) — or
    None when it never clearly does. Pure, unit-tested.

    Both conditions hold for EVERY frame from there on: it matches the
    final frame (a fade or slide still in progress does not), and neither
    the whole old crop nor either half of it is found anywhere in the
    window (a cursor over the text, a partial repaint, a small shift, a
    similar value). `after`: the rest of the hold; the old content coming
    back there (a popup that closed) vetoes the whole thing.

    Thresholds: measured over 5 UI fonts, DIFFERENT text peaks at 0.58 for
    the whole crop and 0.69 for a half; the same text, or one with a
    single character changed, scores 0.98+."""
    h, w = ref.shape[:2]
    if not windows or w < 12 or h < 4 or float(ref.std()) < 4:
        return None                      # nothing to compare: keep the hold
    parts = [(q, th) for q, th in ((ref, thresh),
                                   (ref[:, :w // 2], half_thresh),
                                   (ref[:, w // 2:], half_thresh))
             if float(q.std()) >= 4]

    def shows_old(r):
        if r.shape[0] < h or r.shape[1] < w:
            return True                  # cannot tell
        return float(r.std()) >= 1 and any(
            float(cv2.matchTemplate(r, q, cv2.TM_CCOEFF_NORMED).max())
            >= th for q, th in parts)

    if any(shows_old(r) for r in after):
        return None
    last = windows[-1]
    calm = cv2.GaussianBlur(last, (3, 3), 0)
    first = None
    for i in range(len(windows) - 1, -1, -1):
        r = windows[i]
        if r.shape != last.shape or shows_old(r):
            break
        if float(np.percentile(cv2.absdiff(
                cv2.GaussianBlur(r, (3, 3), 0), calm), 98)) > 24:
            break
        first = i
    return first


def trim_held_tails(merged, scans, video, fps, fuzz, cum=None):
    """End a text span's hold at a CONFIRMED screen change (issue #30).

    Every text span stays covered for `hold` seconds past its last
    sighting, because OCR misses text that is still there. When the screen
    switched instead, that hold covers whatever replaced the text. It is
    cut short only when two independent witnesses agree:
      - OCR: the next scan falls inside the hold, confidently reads
        different text in the region, and no reading of it still sees the
        old text ANYWHERE on screen (it may only have moved);
      - pixels: the region settled on that new content (_settled_from),
        both where scroll tracking puts it and where it sat on screen — a
        hard cut can register as a phantom scroll.
    Anything less (unreadable, blank, mid-fade, no scan in time) keeps the
    full hold. Returns (spans trimmed, seconds removed)."""
    def at(i):
        return cum[i] if cum and 0 <= i < len(cum) else (0.0, 0.0)

    jobs = {}
    for m in merged:
        if (getattr(m, "dense", False) or not m.text
                or m.category in ("face", "manual")
                or m.t_end <= m.last_seen + 1.5 / fps):
            continue
        nxt = next((s for s in scans if s[0] > m.last_seen + 0.01), None)
        if nxt is None or nxt[0] > m.t_end:
            continue
        st, off, words = nxt
        i0, i1 = int(round(m.last_seen * fps)), int(round(st * fps))
        if i1 <= i0:
            continue
        everywhere = (-1e9, -1e9, 1e9, 1e9)
        if _region_reads(_scan_words(words), everywhere, m.text, fuzz,
                         0.0)[0]:
            continue
        o0 = at(i0)
        dx, dy = o0[0] - off[0], o0[1] - off[1]
        fixed = (m.cbox[0] + dx, m.cbox[1] + dy,
                 m.cbox[2] + dx, m.cbox[3] + dy)
        if not all(_region_reads(words, b, m.text, fuzz, 0.8)[1]
                   for b in (m.cbox, fixed)):
            continue
        jobs.setdefault((i0, i1, int(m.t_end * fps)), []).append(m)
    if not jobs:
        return 0, 0.0

    M = 8

    def crop(fr, m, off, pad):
        H, W = fr.shape[:2]
        x1, y1 = int(m.cbox[0] + off[0]) - pad, int(m.cbox[1] + off[1]) - pad
        x2, y2 = int(m.cbox[2] + off[0]) + pad, int(m.cbox[3] + off[1]) + pad
        c = fr[max(0, y1):min(H, max(0, y2)), max(0, x1):min(W, max(0, x2))]
        return (cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.size
                else np.zeros((0, 0), np.uint8))

    n, secs = 0, 0.0
    cap = cv2.VideoCapture(video)
    try:
        for (i0, i1, i2), items in sorted(jobs.items(), key=lambda j: j[0]):
            if not _seek_cap(cap, i0, fps):
                continue
            refs, tracked, fixed = [], [], []
            for i in range(i0, max(i1, i2) + 1):
                ok, fr = cap.read()
                if not ok:
                    break
                if i == i0:
                    refs = [crop(fr, m, at(i0), 0) for m in items]
                    continue
                tracked.append([crop(fr, m, at(i), M) for m in items])
                fixed.append([crop(fr, m, at(i0), M) for m in items])
            nw = i1 - i0
            if len(tracked) < nw:
                continue                 # short read: cannot verify
            for k, m in enumerate(items):
                js = [_settled_from(refs[k], [f[k] for f in path[:nw]],
                                    [f[k] for f in path[nw:]])
                      for path in (tracked, fixed)]
                if None in js:
                    continue
                # frame i0 + 1 + j is the first to show only new content
                end = max(m.last_seen, (i0 + max(js)) / fps)
                if end < m.t_end:
                    n += 1
                    secs += m.t_end - end
                    m.t_end = end
    finally:
        cap.release()
    return n, secs


# ----------------------------------------------------------------------------
# Render
# ----------------------------------------------------------------------------

def _inpaint_fill(img, x1, y1, x2, y2):
    """Region fill for mode "inpaint": reconstruct the area from its
    surroundings (cv2 Telea) on a context-padded crop, so the object
    looks like it was never there. Unlike blur/mosaic the result
    retains NOTHING of the original pixels — it cannot be reversed by
    deblurring/depixelation attacks. Accepts 8-bit BGR frames and
    10-bit single-channel planes (HDR path: inpainted content is
    synthetic anyway, so the 8-bit round-trip inside the region loses
    nothing that matters; untouched pixels are never touched)."""
    h, w = img.shape[:2]
    pw, ph = max(16, (x2 - x1) // 2), max(16, (y2 - y1) // 2)
    cx1, cy1 = max(0, x1 - pw), max(0, y1 - ph)
    cx2, cy2 = min(w, x2 + pw), min(h, y2 + ph)
    crop = img[cy1:cy2, cx1:cx2]
    ten_bit = crop.dtype == np.uint16
    work = ((np.clip(crop, 0, 1023) >> 2).astype(np.uint8)
            if ten_bit else crop)
    mask = np.zeros(work.shape[:2], np.uint8)
    mask[y1 - cy1:y2 - cy1, x1 - cx1:x2 - cx1] = 255
    # inpainting cost grows with area — halve very large crops
    if max(work.shape[:2]) > 720:
        s = 720.0 / max(work.shape[:2])
        sm = cv2.resize(work, None, fx=s, fy=s)
        mk = cv2.resize(mask, (sm.shape[1], sm.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
        fill = cv2.inpaint(sm, mk, 3, cv2.INPAINT_TELEA)
        fill = cv2.resize(fill, (work.shape[1], work.shape[0]))
    else:
        fill = cv2.inpaint(work, mask, 3, cv2.INPAINT_TELEA)
    out = fill[y1 - cy1:y2 - cy1, x1 - cx1:x2 - cx1]
    return (out.astype(np.uint16) << 2) if ten_bit else out


def _gauss_big(roi, k):
    """Region-strength Gaussian blur that stays fast on huge regions.

    The redaction kernel scales with the region (k ~ width/3), and a
    direct GaussianBlur with a 400+ tap kernel over a megapixel
    4K tracked-person region measured 1.7 SECONDS per frame — the whole
    render crawled (a real 26s 4K job estimated 56 minutes). Above a
    threshold, blur a downscaled copy with a small kernel and upscale
    back: the INTER_AREA downscale destroys the fine detail irreversibly
    BEFORE the blur even runs, so the redaction is never weaker than the
    direct kernel — the same low-pass at ~1% of the cost. Works on 8-bit
    BGR and 10-bit single-channel planes alike."""
    if k <= 63:
        return cv2.GaussianBlur(roi, (k, k), 0)
    h, w = roi.shape[:2]
    s = 63.0 / k
    small = cv2.resize(roi, (max(1, int(w * s)), max(1, int(h * s))),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (63, 63), 0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def blur_region(frame, x1, y1, x2, y2, mode, shape="rect"):
    h, w = frame.shape[:2]
    x1 = max(0, int(x1)); y1 = max(0, int(y1))
    x2 = min(w, int(x2)); y2 = min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    if mode == "box":
        filled = np.zeros_like(roi)
    elif mode == "inpaint":
        filled = _inpaint_fill(frame, x1, y1, x2, y2)
    elif mode == "mosaic":
        # fragment size scales with the region (~14 tiles across) so small
        # and large faces pixelate consistently — deface sizes fragments in
        # absolute pixels and its users ask for exactly this (issue #60)
        fw = max(6, (x2 - x1) // 14)
        small = cv2.resize(roi, (max(1, (x2 - x1) // fw),
                                 max(1, (y2 - y1) // fw)),
                           interpolation=cv2.INTER_LINEAR)
        filled = cv2.resize(small, (x2 - x1, y2 - y1),
                            interpolation=cv2.INTER_NEAREST)
    else:
        # kernel = 2/3 of the region LONG SIDE (was 1/3 width, then 2/3
        # width): the re-identification benchmark caught both steps. Close-up
        # faces (200-750px) survived a 1/3-width blur at SFace similarity
        # 0.57-0.69; 2/3 width dropped them to 0.11-0.23, at or below the
        # cross-person chance floor. Then frame-border face SLIVERS (a
        # 32x101 half-face at x=0) re-identified at 0.55-0.71 through the
        # width-scaled kernel — a narrow-but-tall region got the k=31 floor
        # against 100+px of content. Scaling by the long side drops the
        # same slivers to 0.15-0.57. Square faces are unaffected.
        k = max(31, ((2 * max(x2 - x1, y2 - y1) // 3) | 1))
        filled = _gauss_big(roi, k)
    if shape == "ellipse":
        # elliptical mask hugs a face: no smeared background corners, which
        # is most of why box-blurred faces read as "whole body blurred"
        rw, rh = x2 - x1, y2 - y1
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.ellipse(mask, (rw // 2, rh // 2),
                    (max(1, rw // 2), max(1, rh // 2)),
                    0, 0, 360, 255, -1)
        # A face cut off by the frame border continues PAST that border, but
        # the inscribed ellipse above pulls AWAY from it — leaving the
        # region's border-side corners unblurred (the boat-video top-of-frame
        # face leak). For every border the region touches, union in a second
        # ellipse whose virtual box mirrors past that border: its visible
        # part is a half-ellipse that stays full-size AT the border. The
        # union only ever adds coverage — fail closed.
        vx1, vy1, vx2, vy2 = 0, 0, rw, rh
        if x1 <= 1: vx1 = -rw
        if y1 <= 1: vy1 = -rh
        if x2 >= w - 1: vx2 = 2 * rw
        if y2 >= h - 1: vy2 = 2 * rh
        if (vx1, vy1, vx2, vy2) != (0, 0, rw, rh):
            cv2.ellipse(mask, ((vx1 + vx2) // 2, (vy1 + vy2) // 2),
                        (max(1, (vx2 - vx1) // 2), max(1, (vy2 - vy1) // 2)),
                        0, 0, 360, 255, -1)
        # cv2.copyTo: same result as boolean fancy-indexing, ~28x faster
        # on 4K person-sized regions (writes in place through the view)
        cv2.copyTo(filled, mask, roi)
    else:
        frame[y1:y2, x1:x2] = filled


def blur_silhouette(frame, x1, y1, x2, y2, mode, polys, poly_box,
                    pad_px=0):
    """Redact ONLY the pixels inside a detection's silhouette polygon(s) —
    the segmentation-model equivalent of blur_region, so a walking person's
    body is masked without a box of blurred background around them.

    (x1..y2) is the PADDED region to operate in; poly points are normalized
    to poly_box (the unpadded detection box). pad_px dilates the mask
    outward — the silhouette version of the box pad: over-blur beats
    under-blur. Any degenerate mask falls back to the full box redaction
    (fail closed), never to nothing."""
    h, w = frame.shape[:2]
    x1i, y1i = max(0, int(x1)), max(0, int(y1))
    x2i, y2i = min(w, int(x2)), min(h, int(y2))
    if x2i <= x1i or y2i <= y1i:
        return
    if not polys:
        blur_region(frame, x1, y1, x2, y2, mode)
        return
    pbx1, pby1, pbx2, pby2 = poly_box
    pbw, pbh = max(1.0, pbx2 - pbx1), max(1.0, pby2 - pby1)
    rw, rh = x2i - x1i, y2i - y1i
    mask = np.zeros((rh, rw), np.uint8)
    for pts in polys:
        arr = np.array([[int(round(float(qx) * pbw + pbx1)) - x1i,
                         int(round(float(qy) * pbh + pby1)) - y1i]
                        for qx, qy in pts], np.int32)
        if len(arr) >= 3:
            cv2.fillPoly(mask, [arr], 255)
    if not mask.any():
        blur_region(frame, x1, y1, x2, y2, mode)   # fail closed
        return
    if pad_px > 0:
        k = 2 * int(pad_px) + 1
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8))
    roi = frame[y1i:y2i, x1i:x2i]
    if mode == "box":
        filled = np.zeros_like(roi)
    elif mode == "inpaint":
        filled = _inpaint_fill(frame, x1i, y1i, x2i, y2i)
    elif mode == "mosaic":
        fw = max(6, rw // 14)
        small = cv2.resize(roi, (max(1, rw // fw), max(1, rh // fw)),
                           interpolation=cv2.INTER_LINEAR)
        filled = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
    else:
        k = max(31, ((2 * max(rw, rh) // 3) | 1))
        filled = _gauss_big(roi, k)
    cv2.copyTo(filled, mask, roi)


def probe_audio_tracks(src):
    """Per audio track, in file order: {"codec": ffprobe codec_name,
    "tag": codec_tag_string}. [] if none / no ffprobe."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=codec_name,codec_tag_string",
             "-of", "json", src],
            capture_output=True, text=True, timeout=30).stdout
        return [{"codec": (s.get("codec_name") or "").lower(),
                 "tag": s.get("codec_tag_string") or ""}
                for s in json.loads(out or "{}").get("streams", [])]
    except Exception:
        return []


def probe_audio_streams(src):
    """Number of audio streams in the file (0 if none / no ffprobe)."""
    return len(probe_audio_tracks(src))


# audio codecs FFmpeg always decodes natively — no probe needed
_NATIVE_AUDIO = {"aac", "mp3", "mp2", "ac3", "eac3", "alac", "opus",
                 "flac", "vorbis"}
# codecs that may be STREAM-COPIED into each output container as-is;
# anything else usable is re-encoded to AAC rather than failing the mux
_AUDIO_COPY_OK = {".mp4": {"aac", "mp3", "ac3", "eac3", "alac"},
                  ".mov": {"aac", "mp3", "ac3", "eac3", "alac"},
                  ".mkv": None}         # None = any decodable codec


def _audio_track_usable(src, i, codec):
    """True if FFmpeg can DECODE audio track i — the precondition for
    both redacting it and muxing it. Apple's spatial-audio track (APAC,
    tag 'apac') on iPhone recordings reads as codec 'unknown': it can be
    neither decoded nor muxed into MP4, and copying every track
    unconditionally made ffmpeg quit at the first frame ('[Errno 32]
    Broken pipe'). Unrecognized codecs are unusable outright; recognized
    but uncommon ones must prove a short real decode."""
    if codec in ("", "unknown", "none"):
        return False
    if codec in _NATIVE_AUDIO or codec.startswith("pcm_"):
        return True
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", src,
                            "-map", f"0:a:{i}", "-t", "0.5",
                            "-f", "null", "-"],
                           capture_output=True, timeout=60)
        return r.returncode == 0
    except Exception:
        return False


def usable_audio_tracks(src):
    """0-based indices of the audio tracks FFmpeg can decode, file order."""
    return [i for i, t in enumerate(probe_audio_tracks(src))
            if _audio_track_usable(src, i, t["codec"])]


def probe_has_audio(src):
    """True if the file has at least one audio stream (ffprobe)."""
    return probe_audio_streams(src) > 0


def audio_ffmpeg_args(src, spans, ain=1, mute_tracks=(), container=".mp4",
                      lane_count=None, log=None):
    """ffmpeg (map_args, codec_args) for the render output's audio.

    spans: [(t0, t1, mode)] with mode "mute" or "bleep" — spoken names,
    numbers, and addresses leak PII no matter how good the visual blur is,
    so the renderer can silence (or tone over) marked time ranges.
    mute_tracks: 1-based audio-track numbers to REMOVE from the output
    entirely (or "all") — multi-track sources (game + mic commentary,
    camera + lav) keep their other tracks. Span redaction applies to
    every kept track.

    Only tracks FFmpeg can DECODE ever reach the output: an undecodable
    track (iPhone spatial audio, APAC) can be neither redacted nor muxed,
    so it is dropped LOUDLY — and never passed through, since a copied
    track would carry speech the spans mute. Kept tracks stream-copy when
    the container accepts their codec, else re-encode to AAC.

    lane_count: how many audio lanes the editor showed. Browsers list
    only playable tracks, so the editor's numbering can skip an
    undecodable one; mute numbers resolve against whichever numbering
    the lane count matches, and an ambiguous mapping drops ALL audio
    (fail closed — muting the wrong track would leak the one asked for)."""
    log = log or (lambda m: None)
    spans = [(float(a), float(b), (m or "mute"))
             for a, b, m in (spans or []) if float(b) > float(a) >= 0]
    tracks = probe_audio_tracks(src)
    n = len(tracks)
    if n == 0:
        return (["-map", f"{ain}:a?"], ["-c:a", "copy"])
    if mute_tracks == "all" or (mute_tracks and "all" in mute_tracks):
        return ([], [])                       # no audio in the output
    usable = [i for i, t in enumerate(tracks)
              if _audio_track_usable(src, i, t["codec"])]
    for i, t in enumerate(tracks):
        if i not in usable:
            log("      audio: track %d (%s) cannot be decoded — dropped "
                "from the output%s" % (
                    i + 1, t["tag"] or t["codec"] or "unknown codec",
                    "; on iPhone spatial-audio recordings the AAC track "
                    "carries the same sound" if t["tag"] == "apac" else ""))
    muted_nums = sorted({int(x) for x in mute_tracks or ()})
    if lane_count is None or lane_count == n:
        number = list(range(n))               # lanes = every track
    elif lane_count == len(usable):
        number = usable                       # lanes = decodable tracks
    else:
        number = None
    if muted_nums and (number is None
                       or any(m < 1 or m > len(number) for m in muted_nums)):
        log("      WARNING: the muted audio lane(s) %s can't be matched to "
            "this file's tracks (editor showed %s lane(s); the file has %d "
            "track(s), %d decodable) — removing ALL audio rather than "
            "risk keeping the muted one"
            % (",".join(map(str, muted_nums)), lane_count, n, len(usable)))
        return ([], [])
    muted = {number[m - 1] for m in muted_nums}
    kept = [i for i in usable if i not in muted]
    if not kept:
        if not usable:
            log("      audio: no decodable audio track — the output has "
                "no audio")
        return ([], [])
    if not spans:
        allow = _AUDIO_COPY_OK.get(container.lower(),
                                   _AUDIO_COPY_OK[".mp4"])
        maps, codecs, copy_all = [], [], True
        for k, i in enumerate(kept):
            maps += ["-map", f"{ain}:a:{i}"]
            if allow is None or tracks[i]["codec"] in allow:
                codecs += [f"-c:a:{k}", "copy"]
            else:
                copy_all = False
                codecs += [f"-c:a:{k}", "aac", f"-b:a:{k}", "192k"]
                log("      audio: track %d (%s) re-encoded to AAC — %s "
                    "can't hold it as-is" % (i + 1, tracks[i]["codec"],
                                             container.lstrip(".")))
        if copy_all and len(kept) == n:
            return (["-map", f"{ain}:a?"], ["-c:a", "copy"])
        return (maps, ["-c:a", "copy"] if copy_all else codecs)
    allx = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b, _ in spans)
    bx = "+".join(f"between(t,{a:.3f},{b:.3f})"
                  for a, b, m in spans if m == "bleep")
    fc, maps = [], []
    if bx and len(kept) > 1:
        fc.append("sine=frequency=1000[tn];[tn]asplit=%d%s"
                  % (len(kept), "".join(f"[t{k}]" for k in range(len(kept)))))
    elif bx:
        fc.append("sine=frequency=1000[t0]")
    for k, i in enumerate(kept):
        if bx:
            fc.append(f"[{ain}:a:{i}]volume=enable='{allx}':volume=0[m{k}]")
            fc.append(f"[t{k}]volume=enable='not({bx})':volume=0,"
                      f"volume=0.3[b{k}]")
            fc.append(f"[m{k}][b{k}]amix=inputs=2:duration=first:"
                      f"normalize=0[o{k}]")
            maps += ["-map", f"[o{k}]"]
        else:
            fc.append(f"[{ain}:a:{i}]volume=enable='{allx}':volume=0[o{k}]")
            maps += ["-map", f"[o{k}]"]
    return (["-filter_complex", ";".join(fc)] + maps,
            ["-c:a", "aac", "-b:a", "192k"])


def _ffmpeg_failure(err_file, what, rc=None, hint=""):
    """RuntimeError carrying the TAIL of ffmpeg's own stderr (captured to
    a temp file), so the job log names the real cause — 'Could not find
    tag for codec ...' — instead of the '[Errno 32] Broken pipe' Python
    sees when the encoder exits mid-stream."""
    tail = ""
    try:
        err_file.seek(0)
        lines = [ln.strip() for ln in err_file.read().decode(
            "utf-8", "replace").splitlines() if ln.strip()]
        tail = " | ".join(lines[-4:])[-600:]
    except Exception:
        pass
    msg = "%s failed%s" % (what, (" (ffmpeg exit %s)" % rc)
                           if rc is not None else "")
    return RuntimeError(msg + (": " + tail if tail else
                               " — ffmpeg gave no error message")
                        + (" — " + hint if hint else ""))


def parse_audio_spans(spec, mode="mute"):
    """'12.5-19.0,84-90' -> [(12.5, 19.0, mode), ...]. Raises on garbage."""
    spans = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        spans.append((float(a), float(b), mode))
    return spans


class PipelineCancelled(Exception):
    """Raised internally when a Callbacks.cancelled() returns True."""


class Callbacks:
    """Hooks for embedding the pipeline (GUI, batch runner, tests).
    The default implementation reproduces the CLI's print behavior."""
    wants_frames = False   # set True to receive scan_frame() calls

    def log(self, msg):
        print(msg, flush=True)

    def progress(self, stage, current, total):
        pass  # stage is "scan" or "render"

    def scan_frame(self, frame_bgr, t, found):
        pass  # annotated copy of the frame just OCR'd (only if wants_frames)

    def cancelled(self):
        return False


def _ort_session(path):
    """onnxruntime session on the best available hardware: CUDA (the
    :cuda image) > OpenVINO (the :intel image — AUTO targets the
    iGPU/Arc and falls back to CPU) > DirectML (the Windows installer —
    any DirectX 12 GPU: NVIDIA, AMD or Intel) > CPU. OPENSCRUB_CPU_DNN=1
    forces CPU. CPU is always listed last so onnxruntime can fall back
    per-node if GPU init fails at runtime — a driver mismatch degrades
    to CPU instead of killing the job."""
    import onnxruntime as ort
    avail = ort.get_available_providers()
    force_cpu = os.environ.get("OPENSCRUB_CPU_DNN") == "1"
    gpu = ([] if force_cpu else
           [p for p in ("CUDAExecutionProvider", "OpenVINOExecutionProvider",
                        "DmlExecutionProvider")
            if p in avail])
    if "OpenVINOExecutionProvider" in gpu:
        withopts = [("OpenVINOExecutionProvider",
                     {"device_type": "AUTO:GPU,CPU"})
                    if p == "OpenVINOExecutionProvider" else p
                    for p in gpu] + ["CPUExecutionProvider"]
        try:
            return ort.InferenceSession(path, providers=withopts)
        except Exception:
            pass    # device-option drift across ORT versions: retry plain
    sess_opts = None
    if gpu and gpu[0] == "DmlExecutionProvider":
        # DirectML requires memory-pattern optimization off and sequential
        # execution — onnxruntime raises at inference otherwise. (No effect
        # on the other providers; only set when DirectML leads.)
        sess_opts = ort.SessionOptions()
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, sess_options=sess_opts,
                                providers=gpu + ["CPUExecutionProvider"])


def _ort_gpu_available():
    """True if onnxruntime can reach a GPU here — OpenVINO on Intel
    iGPUs/Arc, CUDA on NVIDIA, DirectML on the Windows installer (any
    DirectX 12 GPU). Used to route ONNX face models onto the GPU on
    builds where OpenCV's DNN cannot (the Intel and Windows builds),
    while the CUDA image — where OpenCV already has the GPU — stays on
    its existing OpenCV path. OPENSCRUB_CPU_DNN=1 forces CPU (mirrors
    _ort_session)."""
    if os.environ.get("OPENSCRUB_CPU_DNN", "").lower() in (
            "1", "true", "yes"):
        return False
    try:
        import onnxruntime as ort
        return bool(set(ort.get_available_providers())
                    & {"OpenVINOExecutionProvider", "CUDAExecutionProvider",
                       "DmlExecutionProvider"})
    except Exception:
        return False


_ENC_LADDERS = {"auto": ["h264_nvenc", "h264_qsv"],
                "nvenc": ["h264_nvenc"],
                "qsv": ["h264_qsv"],
                "x264": []}


def nvenc_available(encoder_pref, cb):
    """Pick the video encoder — GPU ladder with CPU fallback. NVENC
    (NVIDIA) is tried first, then QSV (Intel iGPU/Arc — the :intel
    Docker image). Every candidate must pass a tiny REAL test encode
    before being trusted, so we fail fast instead of discovering a
    broken encoder after a full render; no working GPU encoder →
    libx264 (CPU)."""
    if encoder_pref == "x264":
        return "libx264"
    if not shutil.which("ffmpeg"):
        return None
    try:
        listed = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True, text=True, timeout=15).stdout
    except Exception:
        listed = ""
    ladder = _ENC_LADDERS.get(encoder_pref, _ENC_LADDERS["auto"])
    present = [e for e in ladder if e in listed]
    if not present:
        cb.log("      note: no GPU encoder (%s) in this ffmpeg build — "
               "using libx264.\n"
               "            Install a full build (e.g. `winget install "
               "Gyan.FFmpeg`) for GPU encoding." % "/".join(ladder))
        return "libx264"
    for enc in present:
        try:
            # 30 frames: GPU encoders buffer frames internally (B-frames/
            # lookahead), so a too-short test can emit zero packets on a
            # WORKING encoder
            test = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error",
                 "-f", "lavfi", "-i", "color=black:s=256x256:r=30",
                 "-t", "1", "-c:v", enc, "-f", "null", "-"],
                capture_output=True, text=True, timeout=60)
            if test.returncode == 0:
                return enc
            err = (test.stderr or "").strip() or "(no error output)"
            cb.log(f"      note: {enc} failed its test encode — trying the "
                   "next encoder. ffmpeg said:")
            for line in err.splitlines()[-12:]:
                cb.log(f"            {line}")
        except Exception as e:
            cb.log(f"      note: {enc} test errored ({e})")
    return "libx264"


_HEVC10 = {}


def hevc10_encoder(encoder="auto", cb=None):
    """-> "hevc_nvenc" | "libx265" | None. Which 10-bit HEVC encoder this
    machine can actually run (verified with a real test encode) — needed to
    PRESERVE HDR output. encoder="x264" (the CPU choice) skips the GPU."""
    cb = cb or Callbacks()
    order = {"x264": ["libx265"],
             "nvenc": ["hevc_nvenc", "libx265"],
             "qsv": ["hevc_qsv", "libx265"]}.get(
        encoder, ["hevc_nvenc", "hevc_qsv", "libx265"])
    key = tuple(order)
    if key in _HEVC10:
        return _HEVC10[key]
    found = None
    for enc in order:
        pixfmt = "yuv420p10le" if enc == "libx265" else "p010le"
        try:
            t = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error",
                 "-f", "lavfi", "-i", "color=black:s=256x256:r=30", "-t", "1",
                 "-c:v", enc, "-pix_fmt", pixfmt, "-f", "null", "-"],
                capture_output=True, text=True, timeout=60)
            if t.returncode == 0:
                found = enc
                break
        except Exception:
            continue
    _HEVC10[key] = found
    return found


def color_tags(path):
    """-> dict of the stream's color metadata (only the tags that are set).
    Used to stamp HDR output with the same primaries/transfer as the input."""
    if not shutil.which("ffprobe"):
        return {}
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries",
                            "stream=color_transfer,color_primaries,color_space",
                            "-of", "json", path],
                           capture_output=True, text=True, timeout=30)
        st = json.loads(p.stdout)["streams"][0]
    except Exception:
        return {}
    out = {}
    for k, flag in (("color_primaries", "-color_primaries"),
                    ("color_transfer", "-color_trc"),
                    ("color_space", "-colorspace")):
        v = st.get(k)
        if v and v != "unknown":
            out[flag] = v
    return out


def _blur_yuv10(y, u, v, x1, y1, x2, y2, mode, shape="rect"):
    """blur_region for a 10-bit planar YUV420 frame: Y full-res, U/V
    half-res. Working in the native YUV domain means untouched pixels never
    go through ANY colorspace conversion — the HDR signal passes straight
    through."""
    h, w = y.shape
    x1 = max(0, int(x1)); y1 = max(0, int(y1))
    x2 = min(w, int(x2)); y2 = min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    # which frame borders the region touches, decided ONCE on the full-res
    # luma coords (the chroma planes are half-res, so per-plane checks would
    # misfire). Used by the ellipse mask below — see blur_region for why.
    edge_l, edge_t = x1 <= 1, y1 <= 1
    edge_r, edge_b = x2 >= w - 1, y2 >= h - 1

    def _fill(plane, px1, py1, px2, py2, black, kmin):
        if px2 <= px1 or py2 <= py1:
            return
        roi = plane[py1:py2, px1:px2]
        if mode == "box":
            filled = np.full_like(roi, black)
        elif mode == "inpaint":
            filled = _inpaint_fill(plane, px1, py1, px2, py2)
        elif mode == "mosaic":
            fw = max(6, (px2 - px1) // 14)
            small = cv2.resize(roi, (max(1, (px2 - px1) // fw),
                                     max(1, (py2 - py1) // fw)),
                               interpolation=cv2.INTER_LINEAR)
            filled = cv2.resize(small, (px2 - px1, py2 - py1),
                                interpolation=cv2.INTER_NEAREST)
        else:
            k = max(kmin, ((2 * max(px2 - px1, py2 - py1) // 3) | 1))
            filled = _gauss_big(roi, k)
        if shape == "ellipse":
            rw, rh = px2 - px1, py2 - py1
            mask = np.zeros(roi.shape, np.uint8)
            cv2.ellipse(mask, (rw // 2, rh // 2),
                        (max(1, rw // 2), max(1, rh // 2)),
                        0, 0, 360, 255, -1)
            # border-touching face: union in the mirrored ellipse so the
            # visible half stays full-size at the frame border instead of
            # pinching away from it (same fix as blur_region — fail closed)
            vx1, vy1, vx2, vy2 = 0, 0, rw, rh
            if edge_l: vx1 = -rw
            if edge_t: vy1 = -rh
            if edge_r: vx2 = 2 * rw
            if edge_b: vy2 = 2 * rh
            if (vx1, vy1, vx2, vy2) != (0, 0, rw, rh):
                cv2.ellipse(mask, ((vx1 + vx2) // 2, (vy1 + vy2) // 2),
                            (max(1, (vx2 - vx1) // 2),
                             max(1, (vy2 - vy1) // 2)),
                            0, 0, 360, 255, -1)
            cv2.copyTo(filled, mask, roi)
        else:
            plane[py1:py2, px1:px2] = filled

    _fill(y, x1, y1, x2, y2, 64, 31)          # 10-bit limited-range black
    cx1, cy1 = x1 // 2, y1 // 2
    cx2, cy2 = min(w // 2, (x2 + 1) // 2), min(h // 2, (y2 + 1) // 2)
    _fill(u, cx1, cy1, cx2, cy2, 512, 15)
    _fill(v, cx1, cy1, cx2, cy2, 512, 15)


def _blur_silhouette_yuv10(y, u, v, x1, y1, x2, y2, mode, polys,
                           poly_box, pad_px=0):
    """blur_silhouette for the 10-bit planar HDR path: rasterize the
    silhouette at luma resolution and redact each plane only inside the
    (dilated) mask — untouched pixels never leave the native YUV domain.
    Degenerate masks fall back to the full box (fail closed), exactly
    like the SDR version."""
    h, w = y.shape
    x1i, y1i = max(0, int(x1)), max(0, int(y1))
    x2i, y2i = min(w, int(x2)), min(h, int(y2))
    if x2i <= x1i or y2i <= y1i:
        return
    if not polys:
        _blur_yuv10(y, u, v, x1, y1, x2, y2, mode)
        return
    pbx1, pby1, pbx2, pby2 = poly_box
    pbw, pbh = max(1.0, pbx2 - pbx1), max(1.0, pby2 - pby1)
    rw, rh = x2i - x1i, y2i - y1i
    mask = np.zeros((rh, rw), np.uint8)
    for pts in polys:
        arr = np.array([[int(round(float(qx) * pbw + pbx1)) - x1i,
                         int(round(float(qy) * pbh + pby1)) - y1i]
                        for qx, qy in pts], np.int32)
        if len(arr) >= 3:
            cv2.fillPoly(mask, [arr], 255)
    if not mask.any():
        _blur_yuv10(y, u, v, x1, y1, x2, y2, mode)     # fail closed
        return
    if pad_px > 0:
        k = 2 * int(pad_px) + 1
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8))

    def _fill_masked(plane, px1, py1, px2, py2, black, kmin):
        if px2 <= px1 or py2 <= py1:
            return
        roi = plane[py1:py2, px1:px2]
        if mode == "box":
            filled = np.full_like(roi, black)
        elif mode == "inpaint":
            filled = _inpaint_fill(plane, px1, py1, px2, py2)
        elif mode == "mosaic":
            fw = max(6, (px2 - px1) // 14)
            small = cv2.resize(roi, (max(1, (px2 - px1) // fw),
                                     max(1, (py2 - py1) // fw)),
                               interpolation=cv2.INTER_LINEAR)
            filled = cv2.resize(small, (px2 - px1, py2 - py1),
                                interpolation=cv2.INTER_NEAREST)
        else:
            k = max(kmin, ((2 * max(px2 - px1, py2 - py1) // 3) | 1))
            filled = _gauss_big(roi, k)
        m = mask
        if m.shape != roi.shape:            # chroma planes are half-res
            m = cv2.resize(mask, (roi.shape[1], roi.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        cv2.copyTo(filled, m, roi)

    _fill_masked(y, x1i, y1i, x2i, y2i, 64, 31)
    _fill_masked(u, x1i // 2, y1i // 2,
                 min(u.shape[1], (x2i + 1) // 2),
                 min(u.shape[0], (y2i + 1) // 2), 512, 15)
    _fill_masked(v, x1i // 2, y1i // 2,
                 min(v.shape[1], (x2i + 1) // 2),
                 min(v.shape[0], (y2i + 1) // 2), 512, 15)


def apply_coverage(dets, coverage, cb=None):
    """Render-time coverage level for body-shaped redactions (dense
    'person' and tracked-object 'manual' samples).

    'tight' (default) keeps the silhouette masks — best looking, least
    protective: body build, height, and walking gait survive, and gait
    recognizers consume exactly the silhouette sequences it produces.
    'box' blurs the full detection box — hides body shape, but a box
    that bobs with every step still leaks cadence. 'concealed' is
    witness-grade: silhouettes dropped AND each track's box becomes the
    union of its neighbours within ±0.6s plus a 12% pad, so the cover
    GLIDES instead of bobbing — body outline, build, and step cadence
    are all destroyed. Returns a NEW list (originals untouched: the
    report keeps tight samples so a re-render can change coverage)."""
    if coverage not in ("box", "concealed"):
        return dets
    out, per_track = [], {}
    for d in dets:
        if getattr(d, "dense", False) and d.category in ("person", "manual"):
            c = copy.copy(d)
            c.poly = ()
            out.append(c)
            if coverage == "concealed" and getattr(d, "track", -1) >= 0:
                per_track.setdefault(c.track, []).append(c)
        else:
            out.append(d)
    for ds in per_track.values():
        ds.sort(key=lambda x: x.t_start)
        ts = [x.t_start for x in ds]
        boxes = [x.cbox for x in ds]
        n = len(ds)
        lo = 0
        new = []
        for i in range(n):
            while ts[i] - ts[lo] > 0.6:
                lo += 1
            x1 = y1 = float("inf")
            x2 = y2 = float("-inf")
            j = lo
            while j < n and ts[j] - ts[i] <= 0.6:
                b = boxes[j]
                x1, y1 = min(x1, b[0]), min(y1, b[1])
                x2, y2 = max(x2, b[2]), max(y2, b[3])
                j += 1
            px, py = 0.12 * (x2 - x1), 0.12 * (y2 - y1)
            new.append((int(x1 - px), int(y1 - py),
                        int(x2 + px), int(y2 + py)))
        for x, nb in zip(ds, new):
            x.cbox = nb
    if cb:
        cb.log("      coverage: %s — silhouettes replaced with %s"
               % (coverage, "full detection boxes" if coverage == "box"
                  else "gliding oversized boxes (body shape and walking "
                       "gait concealed)"))
    return out


def _dedupe_dense(act):
    """Dense track samples are POSITION SNAPSHOTS whose spans carry a
    small grace overlap; a frame covered by TWO snapshots of the same
    object would get blurred twice at slightly offset positions — the
    output then pulses at half the frame rate (visible flicker on real
    footage). Keep only the latest-started snapshot per track."""
    latest = {}
    for d in act:
        if d.dense and d.track >= 0:
            p = latest.get(d.track)
            if p is None or d.t_start > p.t_start:
                latest[d.track] = d
    if not latest:
        return act
    return [d for d in act
            if not (d.dense and d.track >= 0 and latest[d.track] is not d)]


def _suppress_textless_bands(bands, n_raw_hits):
    """-> (bands, suppressed). Safety bands exist to cover unscanned TEXT
    scrolling into view. A scan whose OCR found ZERO text in any sampled
    frame has proven there is nothing for bands to protect — but camera
    bob still fakes scroll offsets on handheld footage that
    probe_camera_motion reads as static (too steady to look like a
    camera), and a real selfie job (address category, no on-screen text)
    shipped with a thin phantom blur bar at the bottom edge. With zero
    text hits there is no text-leak risk to mitigate, so dropping the
    bands is fail-closed by construction; any text hit at all keeps them
    untouched."""
    if n_raw_hits or not any(abs(x) > 2 or abs(y) > 2 for x, y in bands):
        return bands, False
    return [(0.0, 0.0)] * len(bands), True


# Output quality tiers (--out-quality): per-encoder constant-quality
# values. archival = visually lossless (the historical fixed setting —
# a 12s 1080x1920/60 HDR clip came out 142MB, too big to share);
# balanced ~ 1/3 the size; share ~ 1/8, still clean for messaging.
# OUTPUT renders only — scan copies and HDR intermediates stay
# near-lossless (they feed detection and re-renders). HEVC steps are one
# larger per tier (its quality scale runs ~1 lower than H.264's).
_OUT_QUALITY = {
    "h264_nvenc": {"archival": "19", "balanced": "24", "share": "29"},
    "hevc_nvenc": {"archival": "19", "balanced": "25", "share": "30"},
    "h264_qsv":   {"archival": "19", "balanced": "24", "share": "29"},
    "hevc_qsv":   {"archival": "19", "balanced": "25", "share": "30"},
    "libx264":    {"archival": "18", "balanced": "23", "share": "28"},
    "libx265":    {"archival": "18", "balanced": "23", "share": "28"},
}


def _out_q(codec, quality):
    return _OUT_QUALITY.get(codec, _OUT_QUALITY["libx264"]).get(
        quality or "archival", _OUT_QUALITY[codec]["archival"])


# bits-per-pixel budgets for the size-oriented tiers on NVENC. Constant-
# quality NVENC has no size anchor: on noisy 4K/60 HDR footage cq~30
# still produced a 123MB 12-second "share" file. A VBR ceiling scaled by
# resolution and fps makes the tiers mean something in MB (12s of 4K60
# HEVC "share" ≈ 30MB, 1080p30 h264 ≈ 5MB); quality mode still governs
# below the ceiling. archival stays pure constant-quality, uncapped.
_TIER_BPP = {"balanced": {"h264": 0.14, "hevc": 0.10},
             "share": {"h264": 0.06, "hevc": 0.04}}


def _rate_cap_args(codec, out_quality, w, h, fps):
    """-> extra ffmpeg args (possibly []) putting a resolution-scaled
    bitrate ceiling on NVENC for the balanced/share tiers. Pure —
    unit-tested. CPU x264/x265 CRF and QSV global_quality already track
    size predictably and are left alone."""
    if not codec.endswith("_nvenc"):
        return []
    bpp = _TIER_BPP.get(out_quality or "", {}).get(
        "hevc" if codec.startswith("hevc") else "h264")
    if not bpp:
        return []
    cap = int(w * h * max(1.0, fps) * bpp)
    return ["-maxrate", str(cap), "-bufsize", str(2 * cap)]


def render_hdr(src, dst, detections, cum, bands, fps, pad, mode,
               encoder, tags, band_margin=25, progress_every=60, cb=None,
               mode_map=None, face_shape="ellipse", audio_spans=None,
               mute_tracks=(), out_quality="archival", audio_lanes=None):
    """render(), but 10-bit end to end: decode the HDR source to raw
    yuv420p10le, blur the planes in place, encode 10-bit HEVC with the
    source's color tags (PQ/HLG + BT.2020) carried over. `hvc1` tagging
    keeps QuickTime/Apple players happy. No preview mode — previews use
    the SDR copy."""
    mode_map = mode_map or {}
    def _mode_for(cat):
        return mode_map.get(cat, mode)
    cb = cb or Callbacks()
    meta = cv2.VideoCapture(src)
    w = int(meta.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(meta.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(meta.get(cv2.CAP_PROP_FRAME_COUNT))
    meta.release()
    cb.log(f"      encoder: {encoder} 10-bit"
           + (" (GPU)" if encoder.endswith(("_nvenc", "_qsv")) else " (CPU)"))

    dec = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", src,
         "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        bufsize=w * h * 6)
    q = _out_q(encoder, out_quality)
    vargs = (["-c:v", "hevc_nvenc", "-preset", "p4", "-cq", q,
              "-profile:v", "main10", "-pix_fmt", "p010le"]
             if encoder == "hevc_nvenc" else
             ["-c:v", "hevc_qsv", "-preset", "medium",
              "-global_quality", q, "-profile:v", "main10",
              "-pix_fmt", "p010le"]
             if encoder == "hevc_qsv" else
             ["-c:v", "libx265", "-crf", q, "-preset", "fast",
              "-pix_fmt", "yuv420p10le"])
    vargs += _rate_cap_args(encoder, out_quality, w, h, fps)

    # Explicitly signal HDR color properties in the x265 bitstream.
    # Generic FFmpeg color flags alone are not reliable on every build.
    if encoder == "libx265":
        x265_names = {
            "-color_primaries": "colorprim",
            "-color_trc": "transfer",
            "-colorspace": "colormatrix",
        }
        x265_tags = ":".join(
            f"{x265_names[flag]}={value}"
            for flag, value in (tags or {}).items()
            if flag in x265_names
        )
        if x265_tags:
            vargs += ["-x265-params", x265_tags]

    targs = [a for kv in (tags or {}).items() for a in kv]
    if os.path.splitext(dst)[1].lower() in (".mp4", ".mov"):
        targs += ["-tag:v", "hvc1"]          # QuickTime/Apple compatibility
    amap, acodec = audio_ffmpeg_args(
        src, audio_spans, mute_tracks=mute_tracks,
        container=os.path.splitext(dst)[1] or ".mp4",
        lane_count=audio_lanes, log=cb.log)
    ff_err = tempfile.TemporaryFile()   # see render(): names the cause
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "yuv420p10le",
         "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "pipe:0",
         "-i", src, "-map", "0:v:0", *amap,
         # a redacted file must not carry the source's GPS position,
         # capture time, or device identifiers — strip ALL container and
         # stream metadata (the explicit color tags above are encoder
         # flags, not metadata, so HDR signalling survives)
         "-map_metadata", "-1", "-map_chapters", "-1",
         *vargs, *targs, *acodec, dst],
        stdin=subprocess.PIPE, stderr=ff_err)

    buckets = {}
    for d in detections:
        for s in range(int(d.t_start), int(d.t_end) + 2):
            buckets.setdefault(s, []).append(d)

    ysz, csz = w * h, (w // 2) * (h // 2)
    fbytes = (ysz + 2 * csz) * 2

    def cleanup_partial():
        for pr in (dec, enc):
            try:
                if pr is enc:
                    pr.stdin.close()
                else:
                    pr.stdout.close()
            except Exception:
                pass
            pr.terminate()
            pr.wait()
        if os.path.exists(dst):
            try:
                os.remove(dst)
            except OSError:
                pass

    idx = 0
    while True:
        if idx % 30 == 0 and cb.cancelled():
            cleanup_partial()
            raise PipelineCancelled()
        raw = dec.stdout.read(fbytes)
        if len(raw) < fbytes:
            break
        buf = np.frombuffer(raw, dtype=np.uint16).copy()
        y = buf[:ysz].reshape(h, w)
        u = buf[ysz:ysz + csz].reshape(h // 2, w // 2)
        v = buf[ysz + csz:].reshape(h // 2, w // 2)
        t = idx / fps
        ox, oy = cum[min(idx, len(cum) - 1)]

        act = [d for d in buckets.get(int(t), [])
               if d.t_start - 0.01 <= t <= d.t_end + 0.01]
        for d in _dedupe_dense(act):
            drift = min(24.0, 0.05 * (abs(ox - d.aoff[0]) + abs(oy - d.aoff[1])))
            px = pad + drift
            if d.poly:
                _blur_silhouette_yuv10(
                    y, u, v, d.cbox[0] + ox - px, d.cbox[1] + oy - px,
                    d.cbox[2] + ox + px, d.cbox[3] + oy + px,
                    _mode_for(d.category), d.poly,
                    (d.cbox[0] + ox, d.cbox[1] + oy,
                     d.cbox[2] + ox, d.cbox[3] + oy), pad_px=px)
            else:
                _blur_yuv10(y, u, v, d.cbox[0] + ox - px, d.cbox[1] + oy - px,
                            d.cbox[2] + ox + px, d.cbox[3] + oy + px,
                            _mode_for(d.category),
                            shape=("ellipse" if d.category == "face"
                                   and face_shape == "ellipse" else "rect"))

        bx, by = bands[min(idx, len(bands) - 1)]
        vals = set(mode_map.values()) | {mode}
        band_mode = ("box" if ("box" in vals or "inpaint" in vals)
                     else "mosaic" if "mosaic" in vals else "blur")
        def band(x1, y1_, x2, y2_):
            _blur_yuv10(y, u, v, x1, y1_, x2, y2_, band_mode)
        if by < -2:
            band(0, h - (abs(by) + band_margin), w, h)
        elif by > 2:
            band(0, 0, w, by + band_margin)
        if bx < -2:
            band(w - (abs(bx) + band_margin), 0, w, h)
        elif bx > 2:
            band(0, 0, bx + band_margin, h)

        try:
            enc.stdin.write(buf.tobytes())
        except (BrokenPipeError, OSError):
            rc = enc.wait()
            err = _ffmpeg_failure(ff_err, "HDR encode", rc)
            cleanup_partial()
            raise err
        idx += 1
        if idx % progress_every == 0:
            cb.progress("render", idx, total)
        if idx % 300 == 0:
            cb.log(f"  rendering… {idx}/{max(total, idx)}")

    dec.stdout.close()
    dec.wait()
    cb.progress("render", max(total, idx), max(total, idx))
    try:
        enc.stdin.close()
    except (BrokenPipeError, OSError):
        pass                        # exit code + stderr say why below
    rc = enc.wait()
    if rc != 0:
        raise _ffmpeg_failure(ff_err, "HDR encode", rc)
    cb.log(f"      HDR preserved: 10-bit HEVC, color tags "
           + (", ".join(f"{k.lstrip('-')}={v}" for k, v in (tags or {}).items())
              or "(none in source)"))


def render(src, dst, detections, cum, bands, fps, pad, mode, preview,
           encoder="auto", band_margin=25, progress_every=60, cb=None,
           mode_map=None, draw_scores=False, vcodec="h264",
           face_shape="ellipse", audio_spans=None, clip=None,
           mute_tracks=(), out_quality="archival", audio_lanes=None):
    # mode_map: {category: "blur"|"box"} overrides the global `mode` per
    # category. Lets you black-box the reversible-blur-vulnerable categories
    # (SSN, MRN, account numbers) while blurring faces, in one render.
    mode_map = mode_map or {}
    def _mode_for(cat):
        return mode_map.get(cat, mode)
    cb = cb or Callbacks()
    cap = cv2.VideoCapture(src)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # --- output sink: single-pass ffmpeg pipe (NVENC if available) ---
    proc = None
    ff_err = None
    out = None
    tmp_video = None
    codec = nvenc_available(encoder, cb)
    if vcodec == "hevc" and codec:
        henc = hevc10_encoder(encoder, cb)   # verified hevc encoder ladder
        if henc is None:
            cb.log("      note: no HEVC encoder available — falling back "
                   "to H.264")
        else:
            codec = henc
    if codec:
        cb.log(f"      encoder: {codec}"
               + (" (GPU)" if codec.endswith(("_nvenc", "_qsv"))
                  else " (CPU)"))
        q = _out_q(codec, out_quality)
        if codec == "h264_nvenc":
            vargs = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", q]
        elif codec == "hevc_nvenc":
            vargs = ["-c:v", "hevc_nvenc", "-preset", "p4", "-cq", q]
        elif codec == "h264_qsv":
            vargs = ["-c:v", "h264_qsv", "-preset", "medium",
                     "-global_quality", q]
        elif codec == "hevc_qsv":
            vargs = ["-c:v", "hevc_qsv", "-preset", "medium",
                     "-global_quality", q]
        elif codec == "libx265":
            vargs = ["-c:v", "libx265", "-crf", q, "-preset", "fast"]
        else:
            vargs = ["-c:v", "libx264", "-crf", q, "-preset", "fast"]
        vargs += _rate_cap_args(codec, out_quality, w, h, fps)
        if codec in ("hevc_nvenc", "hevc_qsv", "libx265") \
                and os.path.splitext(dst)[1].lower() in (".mp4", ".mov"):
            vargs += ["-tag:v", "hvc1"]      # QuickTime/Apple compatibility
        # output trim ("keep bookends"): only [cs, ce] of the video reaches
        # the output. The piped video restarts at 0, so the audio input is
        # seeked the same way and any redaction spans shift accordingly.
        cs, ce = (clip if clip else (0.0, None))
        aspans_eff = audio_spans
        ain_opts = []
        if clip:
            ain_opts = ["-ss", f"{cs:.3f}"] + (
                ["-to", f"{ce:.3f}"] if ce is not None else [])
            aspans_eff = [(max(0.0, a - cs), b - cs, m)
                          for a, b, m in (audio_spans or [])
                          if b > cs and (ce is None or a < ce)]
            cb.log(f"      output trim: keeping {cs:.1f}s"
                   f"–{(ce if ce is not None else 'end')}"
                   + ("s" if ce is not None else ""))
        amap, acodec = audio_ffmpeg_args(
            src, aspans_eff, mute_tracks=mute_tracks,
            container=os.path.splitext(dst)[1] or ".mp4",
            lane_count=audio_lanes, log=cb.log)
        if aspans_eff and amap:
            cb.log("      audio: %d span(s) redacted (%s)" % (
                len(aspans_eff),
                ", ".join(sorted({m for _, _, m in aspans_eff}))))
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "pipe:0",
               *ain_opts, "-i", src, "-map", "0:v:0", *amap,
               # a redacted file must not carry the source's GPS
               # position, capture time, or device identifiers — strip
               # ALL container and stream metadata
               "-map_metadata", "-1", "-map_chapters", "-1",
               *vargs, "-pix_fmt", "yuv420p", *acodec, dst]
        # ffmpeg's stderr goes to a temp FILE (a pipe could fill and
        # deadlock the frame writes): when the encoder dies, its own
        # error message is what the job log needs — a bare "[Errno 32]
        # Broken pipe" diagnosed nothing
        ff_err = tempfile.TemporaryFile()
        gpu_hint = ("if it persists, try the x264 encoder"
                    if codec.endswith(("_nvenc", "_qsv")) else "")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=ff_err)
    else:
        if audio_spans:
            cb.log("      WARNING: audio redaction requires ffmpeg — the "
                   "OpenCV fallback writes NO audio at all.")
        cb.log("      encoder: OpenCV mp4v (ffmpeg not found — no audio!)")
        tmp_video = dst + ".noaudio.mp4"
        out = cv2.VideoWriter(tmp_video, cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (w, h))

    buckets = {}
    for d in detections:
        for s in range(int(d.t_start), int(d.t_end) + 2):
            buckets.setdefault(s, []).append(d)

    def cleanup_partial():
        cap.release()
        if proc is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.terminate()
            proc.wait()
        if out is not None:
            out.release()
        for p in (dst, tmp_video):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    idx = 0
    if clip and clip[0] > 0.5:
        tgt = int(clip[0] * fps)
        if _seek_cap(cap, tgt, fps):     # verified — a lying seek would
            idx = tgt                    # shift the whole trimmed render
        # unseekable: decode from 0; the undershoot guard below skips
        # frames before the clip start one by one
    while True:
        if idx % 30 == 0 and cb.cancelled():
            cleanup_partial()
            raise PipelineCancelled()
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        if clip:
            if t < clip[0] - 1e-6:          # seek undershoot guard
                idx += 1
                continue
            if clip[1] is not None and t > clip[1] + 1e-6:
                break                       # keep-window over: stop encoding
        ox, oy = cum[min(idx, len(cum) - 1)]

        # 1. tracked PII boxes, translated by scroll offset
        act = [d for d in buckets.get(int(t), [])
               if d.t_start - 0.01 <= t <= d.t_end + 0.01]
        for d in _dedupe_dense(act):
            # drift allowance: residual tracking error grows (slowly) with
            # distance scrolled since detection — expand the box to cover it
            drift = min(24.0, 0.05 * (abs(ox - d.aoff[0]) + abs(oy - d.aoff[1])))
            px = pad + drift
            x1 = d.cbox[0] + ox - px
            y1 = d.cbox[1] + oy - px
            x2 = d.cbox[2] + ox + px
            y2 = d.cbox[3] + oy + px
            pbox = (d.cbox[0] + ox, d.cbox[1] + oy,
                    d.cbox[2] + ox, d.cbox[3] + oy)
            if preview:
                cv2.rectangle(frame, (int(max(0, x1)), int(max(0, y1))),
                              (int(min(w, x2)), int(min(h, y2))), (0, 0, 255), 2)
                for pts in (d.poly or ()):
                    arr = np.array(
                        [[int(float(qx) * (pbox[2] - pbox[0]) + pbox[0]),
                          int(float(qy) * (pbox[3] - pbox[1]) + pbox[1])]
                         for qx, qy in pts], np.int32)
                    if len(arr) >= 3:
                        cv2.polylines(frame, [arr], True, (0, 0, 255), 2)
                label = d.category
                if draw_scores and d.category == "face":
                    label = f"face {d.confidence:.2f}"
                cv2.putText(frame, label, (int(max(0, x1)), int(max(12, y1 - 4))),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            elif d.poly:
                # segmentation silhouette: mask only the body, not the box —
                # px (pad+drift) becomes an outward mask dilation
                blur_silhouette(frame, x1, y1, x2, y2, _mode_for(d.category),
                                d.poly, pbox, pad_px=px)
            else:
                blur_region(frame, x1, y1, x2, y2, _mode_for(d.category),
                            shape=("ellipse" if d.category == "face"
                                   and face_shape == "ellipse" else "rect"))

        # 2. safety bands: unscanned content that scrolled into view
        bx, by = bands[min(idx, len(bands) - 1)]
        vals = set(mode_map.values()) | {mode}
        band_mode = ("box" if ("box" in vals or "inpaint" in vals)
                     else "mosaic" if "mosaic" in vals else "blur")  # never weaker
        def band(x1, y1, x2, y2):
            if preview:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2 - 1), int(y2 - 1)), (0, 165, 255), 2)
            else:
                blur_region(frame, x1, y1, x2, y2, band_mode)
        if by < -2:      # content moved up -> unscanned strip entering at bottom
            band(0, h - (abs(by) + band_margin), w, h)
        elif by > 2:     # content moved down -> unscanned strip at top
            band(0, 0, w, by + band_margin)
        if bx < -2:      # content moved left -> strip at right
            band(w - (abs(bx) + band_margin), 0, w, h)
        elif bx > 2:
            band(0, 0, bx + band_margin, h)

        if proc is not None:
            try:
                proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError):
                # the encoder exited mid-stream: report ITS reason
                rc = proc.wait()
                err = _ffmpeg_failure(ff_err, "video encode", rc,
                                      hint=gpu_hint)
                cleanup_partial()
                raise err
        else:
            out.write(frame)
        idx += 1
        if idx % progress_every == 0:
            cb.progress("render", idx, total)
        if idx % 300 == 0:
            cb.log(f"  rendering… {idx}/{total} ({100 * idx // max(total, 1)}%)")

    cap.release()
    cb.progress("render", total, total)
    if proc is not None:
        try:
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass                        # exit code + stderr say why below
        rc = proc.wait()
        if rc != 0:
            raise _ffmpeg_failure(ff_err, "video encode", rc,
                                  hint=gpu_hint)
    else:
        out.release()
        os.replace(tmp_video, dst)


# ----------------------------------------------------------------------------
# Face detection (photos, people on camera, webcam bubbles — OCR is blind to these)
# ----------------------------------------------------------------------------

YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
             "main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
SFACE_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
             "main/models/face_recognition_sface/"
             "face_recognition_sface_2021dec.onnx")
# sha256 of the authentic files, matching the upstream Git-LFS object ids —
# every download is verified against these before it is trusted (fail closed)
PPDET_URL = ("https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/"
             "resolve/main/inference.onnx")
PPDET_SHA256 = ("d73e0058b7a8086bbd57f3d10b8bcd4f"
                "f95363f67e06e2762b5e814fe9c9410e")
# PP-OCRv6 small RECOGNITION model (reads the characters) — the second
# half of the OnnxOcrBackend OCR engine. Same model family PaddleBackend
# runs, but through onnxruntime so it GPU-accelerates on the engine's
# provider ladder (OpenVINO on Intel, CUDA on NVIDIA). The inference.yml
# carries the CTC character dictionary (18708 entries; the vocab is
# blank@0 + dict@1..18708 + space@18709). Apache-2.0.
PPREC_URL = ("https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/"
             "resolve/main/inference.onnx")
PPREC_SHA256 = ("5435fd747c9e0efe15a96d0b378d5bd1"
                "57e9492ed8fd80edf08f30d02fa24634")
PPREC_YML_URL = ("https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/"
                 "resolve/main/inference.yml")
PPREC_YML_SHA256 = ("ab078671bb49f06228eadccd34f1bb50"
                    "1e157f7a047095ffb943ba81512c77d1")
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SFACE_SHA256 = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"


def _sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lfs_fallback_url(url):
    """media.githubusercontent.com is GitHub's Git-LFS media host and serves
    transient 404/500s when the upstream repo's LFS bandwidth quota runs out
    (this broke a release build once). The LFS batch API is the canonical
    channel git-lfs itself uses: read the object id from the tiny, reliable
    raw pointer file, then ask the batch endpoint for a fresh download href."""
    import json as _json
    import urllib.request
    pre = "https://media.githubusercontent.com/media/"
    if not url.startswith(pre):
        return None
    owner, repo, rest = url[len(pre):].split("/", 2)
    ptr = urllib.request.urlopen(
        "https://raw.githubusercontent.com/%s/%s/%s" % (owner, repo, rest),
        timeout=30).read(4096).decode("utf-8", "replace")
    oid = size = None
    for ln in ptr.splitlines():
        if ln.startswith("oid sha256:"):
            oid = ln.split(":", 1)[1].strip()
        elif ln.startswith("size "):
            size = int(ln.split()[1])
    if not oid or not size:
        return None
    req = urllib.request.Request(
        "https://github.com/%s/%s.git/info/lfs/objects/batch" % (owner, repo),
        data=_json.dumps({"operation": "download", "transfers": ["basic"],
                          "objects": [{"oid": oid, "size": size}]}).encode(),
        headers={"Accept": "application/vnd.git-lfs+json",
                 "Content-Type": "application/vnd.git-lfs+json"})
    resp = _json.loads(urllib.request.urlopen(req, timeout=30).read())
    return resp["objects"][0]["actions"]["download"]["href"]


def _fetch_model(url, dest, sha256=None, tries=4, delay=3.0, log_fn=None):
    """Download url -> dest, fail closed. Retries transient upstream errors
    with backoff, switches to the Git-LFS batch channel from the third try,
    rejects anything pointer-sized, verifies the pinned sha256, and only
    moves the file into place once it checks out. Raises on final failure —
    callers keep their existing fallbacks (Haar cascade, skip grouping)."""
    import urllib.request
    part = dest + ".part"
    last = None
    for i in range(tries):
        if i:
            time.sleep(delay * (2 ** min(i - 1, 3)))
        src = url
        if i >= 2:
            try:
                src = _lfs_fallback_url(url) or url
            except Exception:
                src = url
        try:
            urllib.request.urlretrieve(src, part)
            size = os.path.getsize(part)
            if size < 10000:      # a Git-LFS pointer is ~131 bytes — never
                raise IOError(    # let one masquerade as a model
                    "downloaded file too small (%d bytes)" % size)
            if sha256 and _sha256_file(part) != sha256:
                raise IOError("sha256 mismatch — rejecting download")
            os.replace(part, dest)
            return dest
        except Exception as e:
            last = e
            if log_fn:
                log_fn("      model download failed (%s)%s"
                       % (e, " — retrying…" if i < tries - 1 else ""))
    try:
        if os.path.exists(part):
            os.remove(part)
    except OSError:
        pass
    raise last


# --- OpenCV DNN device selection -------------------------------------------
# The stock opencv-python wheel is CPU-only, so face detection (YuNet/SCRFD/
# CenterFace) and SFace grouping run on the CPU. The CUDA Docker image ships
# a CUDA-built OpenCV; when a GPU is present we push those nets onto it. All
# helpers fall back to CPU cleanly, so the CPU image behaves exactly as
# before. Set OPENSCRUB_CPU_DNN=1 to force CPU even on a CUDA build.
_CUDA_DNN = None


def cuda_dnn_available():
    global _CUDA_DNN
    if _CUDA_DNN is None:
        ok = False
        if os.environ.get("OPENSCRUB_CPU_DNN", "").lower() not in (
                "1", "true", "yes"):
            try:
                ok = (hasattr(cv2, "cuda")
                      and cv2.cuda.getCudaEnabledDeviceCount() > 0
                      and hasattr(cv2.dnn, "DNN_BACKEND_CUDA"))
            except Exception:
                ok = False
        _CUDA_DNN = ok
    return _CUDA_DNN


def _apply_cuda_dnn(net):
    """Push a cv2.dnn net to the GPU when available; no-op on CPU builds."""
    if cuda_dnn_available():
        try:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        except Exception:
            pass
    return net


def _make_yunet(model, size, thresh):
    if cuda_dnn_available():
        try:
            return cv2.FaceDetectorYN_create(
                model, "", size, thresh, 0.3, 5000,
                cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA)
        except Exception:
            pass
    return cv2.FaceDetectorYN_create(model, "", size, thresh)


def _make_sface(model):
    if cuda_dnn_available():
        try:
            return cv2.FaceRecognizerSF_create(
                model, "", cv2.dnn.DNN_BACKEND_CUDA, cv2.dnn.DNN_TARGET_CUDA)
        except Exception:
            pass
    return cv2.FaceRecognizerSF_create(model, "")


def _model_dir():
    d = os.path.join(os.path.expanduser("~"), ".openscrub", "models")
    os.makedirs(d, exist_ok=True)
    return d


def install_is_readonly():
    """True when the code lives somewhere the user shouldn't write to:
    pip's site-packages, or a frozen (PyInstaller) install under Program
    Files. Folder/git deploys return False and keep writing next to the
    code, as always."""
    p = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
    return ("site-packages" in p or "dist-packages" in p
            or bool(getattr(sys, "frozen", False)))


def user_data_dir():
    """Per-user writable data root (mirrors openscrub_web's choice):
    %LOCALAPPDATA%/OpenScrub on Windows, ~/.local/share/OpenScrub elsewhere.

    The env-derived root is confined BEFORE any filesystem use: a hostile
    or mangled LOCALAPPDATA can't point OpenScrub's writes at a system
    directory. If it resolves outside the user's own profile (very rare:
    profile folder redirection), we fall back to ~/.local/share rather
    than honour it. NOTE the guard's exact shape — canonicalize, then a
    SINGLE startswith condition whose true branch adopts the value — is
    deliberate: it's the one form CodeQL's path-injection barrier analysis
    recognizes; compound conditions (`x != a and not x.startswith(b)`)
    defeat its dominance check and the taint (and the alert) survives."""
    home = os.path.realpath(os.path.expanduser("~"))
    base = os.path.join(home, ".local", "share")
    env = os.environ.get("LOCALAPPDATA")
    if env:
        cand = os.path.realpath(env)
        if cand.startswith(home.rstrip(os.sep) + os.sep):
            base = cand
    d = os.path.join(base, "OpenScrub")
    os.makedirs(d, exist_ok=True)
    return d


MODEL_KINDS = ("plate", "face", "person")


# Registry fields that are pure documentation, refreshed from the shipped
# registry into per-user copies. Everything else (sha256 pins above all)
# is the user's.
_REGISTRY_DOC_FIELDS = ("label", "license", "attribution", "notes",
                        "source_url")


def model_registry_path(kind="plate"):
    """Path of the WRITABLE model registry for `kind` ("plate" or "face" —
    TOFU pins are written back here).

    Folder deploys use <kind>_models.json next to the code. Read-only
    installs (pip / frozen) use a per-user copy seeded from the packaged
    registry; new models added by a release are merged into that copy on
    read (never overwriting an existing entry's pinned hash)."""
    # Whitelist the kind before it ever forms a filename (real defense:
    # `kind` arrives raw from the `/api/models/<kind>` route).
    if kind not in MODEL_KINDS:
        raise ValueError("unknown model kind: %r" % (kind,))
    # Then build the filename from LITERALS, branching on equality — the
    # request-tainted value never becomes part of a path expression. The
    # raise above already guarantees kind is valid, but CodeQL doesn't
    # credit membership-in-a-module-constant as a taint barrier (its
    # "uncontrolled data in path expression" alerts survived it); a literal
    # in every branch leaves nothing to flag, for this or any scanner.
    if kind == "face":
        fname = "face_models.json"
    elif kind == "person":
        fname = "person_models.json"
    else:
        fname = "plate_models.json"
    here = os.path.dirname(os.path.abspath(__file__))
    packaged = os.path.join(here, fname)
    if not install_is_readonly():
        return packaged
    user = os.path.join(user_data_dir(), fname)
    try:
        if not os.path.exists(user) and os.path.exists(packaged):
            shutil.copy2(packaged, user)
        elif os.path.exists(user) and os.path.exists(packaged):
            with open(user, encoding="utf-8") as f:
                mine = json.load(f)
            with open(packaged, encoding="utf-8") as f:
                shipped = json.load(f)
            have = {m.get("id") for m in mine.get("models", [])}
            new = [m for m in shipped.get("models", [])
                   if m.get("id") not in have]
            changed = bool(new)
            if any(m.get("recommended") for m in new):
                # a release introduced a new recommended model: the entry
                # it replaces stops being recommended, or the copy would
                # carry two
                still = {m.get("id") for m in shipped.get("models", [])
                         if m.get("recommended")}
                for m in mine.get("models", []):
                    if m.get("recommended") and m.get("id") not in still:
                        m["recommended"] = False
            if new:
                mine.setdefault("models", []).extend(new)
            # a release can CORRECT an existing entry's documentation (a
            # wrong attribution once lived here for every user who had
            # already seeded a copy) — refresh descriptive fields from
            # the shipped registry, but never the security-relevant ones:
            # sha256 pins, download_url, input_size and recommended stay
            # exactly as the user's copy has them
            shipped_by_id = {m.get("id"): m
                             for m in shipped.get("models", [])}
            for m in mine.get("models", []):
                s = shipped_by_id.get(m.get("id"))
                if not s:
                    continue
                # a pin the user's copy never had is FILLED from the
                # release (same URL only); an existing one is never touched
                if (not (m.get("sha256") or "").strip() and s.get("sha256")
                        and m.get("download_url") == s.get("download_url")):
                    m["sha256"] = s["sha256"]
                    changed = True
                for k in _REGISTRY_DOC_FIELDS:
                    if k in s and m.get(k) != s[k]:
                        m[k] = s[k]
                        changed = True
            if changed:
                with open(user, "w", encoding="utf-8") as f:
                    json.dump(mine, f, indent=2)
    except Exception:
        pass                    # fall through: a readable path either way
    return user if os.path.exists(user) else packaged


def plate_registry_path():
    return model_registry_path("plate")


def load_model_registry(kind="plate"):
    """Return the curated model list for `kind`, or [] if absent."""
    try:
        with open(model_registry_path(kind), encoding="utf-8") as f:
            return json.load(f).get("models", [])
    except Exception:
        return []


def load_plate_registry():
    return load_model_registry("plate")


def download_model(entry, kind="plate", dest_dir=None, cb=None,
                   progress=None):
    """Download a registry model to models/<id>.onnx, verifying its SHA-256.

    entry: a dict from load_model_registry(kind). progress: optional
    callable (fraction_0_to_1). Returns the saved path. Raises on any
    failure (bad URL, hash mismatch) after removing a partial/incorrect
    file — a privacy tool must never silently run an unverified model.
    """
    import hashlib, urllib.request
    if kind not in MODEL_KINDS:
        raise ValueError("unknown model kind: %r" % (kind,))
    log = (cb.log if cb else print)
    url = entry.get("download_url", "")
    want = (entry.get("sha256", "") or "").lower()
    if not url or url == "TODO_VERIFY":
        raise ValueError("model '%s' has no verified download_url yet "
                         "(registry entry says TODO_VERIFY)" % entry.get("id"))
    dest_dir = dest_dir or (
        os.path.join(user_data_dir(), "models") if install_is_readonly()
        else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models"))
    os.makedirs(dest_dir, exist_ok=True)
    # the id comes from a JSON registry file — reduce it to a strict
    # basename so a crafted id ("../evil") can never escape dest_dir
    safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", str(entry.get("id")
                                                  or (kind + "_model")))
    dest = os.path.join(dest_dir, "%s.onnx" % safe_id)
    tmp = dest + ".part"
    log("      downloading %s model: %s" % (kind, entry.get("label", entry.get("id"))))
    h = hashlib.sha256()
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        while True:
            chunk = r.read(65536)
            if not chunk:
                break
            f.write(chunk); h.update(chunk); got += len(chunk)
            if progress and total:
                progress(min(1.0, got / total))
    digest = h.hexdigest()
    if want and want != "todo_verify" and digest != want:
        os.remove(tmp)
        raise ValueError("SHA-256 mismatch for %s: got %s, expected %s — "
                         "file rejected." % (entry.get("id"), digest, want))
    if not want or want == "todo_verify":
        # trust-on-first-use: pin the computed hash into the registry so every
        # later download of this model must match this exact file.
        log("      first download of this model: pinning sha256=%s" % digest[:16] + "…")
        try:
            with open(model_registry_path(kind), encoding="utf-8") as f:
                reg = json.load(f)
            for m in reg.get("models", []):
                if m.get("id") == entry.get("id"):
                    m["sha256"] = digest
            with open(model_registry_path(kind), "w", encoding="utf-8") as f:
                json.dump(reg, f, indent=2)
        except Exception as e:
            log("      (could not pin hash into registry: %s)" % e)
    os.replace(tmp, dest)
    log("      saved verified model -> %s" % dest)
    return dest


def download_plate_model(entry, dest_dir=None, cb=None, progress=None):
    return download_model(entry, "plate", dest_dir=dest_dir, cb=cb,
                          progress=progress)


def autofetchable_model(kind):
    """The registry entry an unattended download may use for `kind`, or
    None. Gated on THREE properties: recommended, a permissive license
    (MIT/Apache/BSD — AGPL and non-commercial models must stay an explicit
    user choice), and a PINNED sha256 (the TOFU first-download pin is a
    user decision, not an automatic one)."""
    for m in load_model_registry(kind):
        if (m.get("recommended") and (m.get("sha256") or "").strip()
                and str(m.get("license", "")).lower().startswith(
                    ("mit", "apache", "bsd"))):
            return m
    return None


def autofetch_model(kind, cb=None):
    """Fetch the RECOMMENDED model for `kind` unattended, YuNet-style, and
    return its path — or None on any failure (never raises; the caller
    degrades to the fail-closed inert-category guard). See
    autofetchable_model for what may be fetched without asking.
    Issue #18: a plate-only job on a fresh Docker install scanned with
    no plate model and 'succeeded' having looked for nothing.
    OPENSCRUB_NO_AUTOFETCH=1 disables it (air-gapped installs, tests)."""
    if os.environ.get("OPENSCRUB_NO_AUTOFETCH"):
        return None
    log = (cb.log if cb else print)
    try:
        entry = autofetchable_model(kind)
        if entry is None:
            return None
        log("      %s detector: no model installed — downloading the "
            "recommended one (%s, %s, sha256-pinned%s)…"
            % (kind, entry.get("id"), entry.get("license"),
               ", ~%s MB" % entry["size_mb"] if entry.get("size_mb")
               else ""))
        return download_model(entry, kind, cb=cb)
    except Exception as e:
        log("      %s detector: automatic download failed (%s) — "
            "download one in Settings → Detection models." % (kind, e))
        return None


def autofetch_plate_model(cb=None):
    return autofetch_model("plate", cb)


def autofetch_person_model(cb=None):
    return autofetch_model("person", cb)


COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush")


class PlateDetector:
    """License-plate detector using a single-class YOLO ONNX model (no PyTorch
    / ultralytics dependency at runtime).

    Two inference backends, tried in order per model:
      1. OpenCV DNN — fast, honours the app's CUDA target. Handles raw YOLO
         detect heads (1,5,8400) and any graph OpenCV can build.
      2. onnxruntime — fallback for "end2end" exports whose baked-in ONNX
         NonMaxSuppression node OpenCV's DNN CANNOT build (readNetFromONNX
         raises 'Can't create layer ... NonMaxSuppression'). EVERY
         open-image-models YOLOv9 plate model in the registry is such an
         export, so without onnxruntime the plate category would silently do
         nothing — a fail-open hole in a fail-closed privacy tool.

    Three output conventions are auto-detected by shape (see _decode): a raw
    YOLO head (1,5,8400), a 6-col end2end (N,6)=x1,y1,x2,y2,score,class, and a
    7-col end2end (N,7)=batch,x1,y1,x2,y2,class,score — the last is what the
    current open-image-models YOLOv9 models emit.

    The model file is NOT bundled — it's downloaded/placed by the optional
    installer or the model picker. If the model is absent (or neither backend
    can load it) the detector is INERT (find() returns []), so the plate
    category simply does nothing rather than erroring — mirroring how
    FaceDetector degrades, and keeping plates an opt-in capability.
    """

    INPUT = 640          # YOLOv8 square input
    MODEL_ENV = "OPENSCRUB_PLATE_MODEL"
    KIND = "plate"                     # registry kind + log label
    LABEL = "plate detector"
    DEFAULT_BASE = "plate_yolov8.onnx"  # conventional model filename
    WANT_CLASS = None    # None = single-class model (plates); an int keeps
                         # only that class id from multi-class COCO models
                         # (PersonDetector uses 0 = person)

    def __init__(self, cb=None, model_path=None, thresh=0.35, nms=0.45,
                 expand=0.08, input_size=640):
        self.log = (cb.log if cb else print)
        self.INPUT = int(input_size)
        self.thresh = float(thresh)
        self.want_any = False   # tracking mode: decode EVERY class,
                                # rows gain (poly, cls) tail elements
        self.nms = float(nms)
        self.expand = float(expand)
        self.net = None          # OpenCV DNN backend (raw-head models)
        self.ort = None          # onnxruntime backend (end2end/NMS models)
        self._ort_in = None
        self._ort_out = None
        found, reg_in = self.resolve_model(model_path)
        self.model_path = found
        if reg_in:
            self.INPUT = reg_in
        if not found:
            # name the ONE-CLICK path first: the old message only offered
            # a file path with a stale v8 filename, and a real user read
            # it as "OpenScrub looks for the wrong model" (issue #18)
            self.log("      %s: no model installed — %s category INACTIVE "
                     "this scan. Download one in Settings → Detection "
                     "models (one click, hash-verified), or place a YOLO "
                     "ONNX at models/%s or set $%s."
                     % (self.LABEL, self.KIND, self.DEFAULT_BASE,
                        self.MODEL_ENV))
            return
        base = os.path.basename(found)
        if self._load_special(found):
            return
        # Backend 1 — OpenCV DNN. Handles raw YOLO detect heads (1,5,8400) and
        # any graph OpenCV can build; fast, and honours the app's CUDA target.
        # OpenCV prints a red ERROR to stderr when it can't build a node (e.g.
        # the end2end NonMaxSuppression) even though we catch it and fall back
        # to onnxruntime — silence its logger just around this probe so a
        # working fallback doesn't look like a failure to the user. (Top-level
        # cv2.setLogLevel is thread-safe and present on 4.x/5.x; the older
        # cv2.utils.logging module is absent on headless 4.x builds.)
        _prev_ll = None
        try:
            _prev_ll = cv2.getLogLevel()
            cv2.setLogLevel(0)   # 0 = SILENT
        except Exception:
            _prev_ll = None
        try:
            net = _apply_cuda_dnn(cv2.dnn.readNetFromONNX(found))
            # honour the same CPU/GPU intent the rest of the app uses
            try:
                if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            except Exception:
                pass
            # LOADING IS NOT PROOF. OpenCV 5's ONNX importer ACCEPTS the
            # end2end YOLOv9 graphs that 4.x rejected right here at
            # readNetFromONNX ("Can't create layer ... NonMaxSuppression")
            # — and then dies at the FIRST real inference inside the
            # baked-in NMS machinery ("gather2_layer ... (-211) some of
            # indices are outside of range", issue #16: Windows installer
            # with OpenCV 5.0.0), killing the whole scan after the user
            # waited out an 18 GB upload. So the probe runs the exact call
            # sequence find() uses — blob, forward, decode — on a blank
            # letterbox frame; a backend that cannot survive that is a
            # load FAILURE, and the model moves to onnxruntime, which is
            # field-proven on these exports.
            self._selftest_cv2(net)
            self.net = net
            cv2_err = None
        except Exception as e:
            cv2_err = e
        finally:
            if _prev_ll is not None:
                try:
                    cv2.setLogLevel(_prev_ll)
                except Exception:
                    pass
        if self.net is not None:
            self.log("      %s: loaded %s (OpenCV DNN)" % (self.LABEL, base))
            return
        # Backend 2 — onnxruntime. REQUIRED for "end2end" exports whose baked-in
        # NonMaxSuppression node OpenCV's DNN cannot build — that includes EVERY
        # open-image-models YOLOv9 plate model in the registry. cv2.dnn raises
        # 'Can\'t create layer ... of type "NonMaxSuppression"' on those, which
        # would otherwise leave the plate category silently inactive (plates
        # never blurred) — a fail-OPEN hole in a fail-closed privacy tool.
        try:
            import onnxruntime as ort
        except Exception:
            self.log("      %s: OpenCV DNN can't load %s (%s) and "
                     "onnxruntime is not installed — %s category INACTIVE. "
                     "Install onnxruntime (pip install onnxruntime) to "
                     "enable these models." % (self.LABEL, base, cv2_err,
                                               self.KIND))
            return
        try:
            # Run plates on the GPU when possible: prefer CUDA if this
            # onnxruntime build offers it (onnxruntime-gpu, shipped in the CUDA
            # Docker image), else CPU (the plain onnxruntime wheel). Listing
            # CPU as the second provider lets onnxruntime fall back per-node if
            # CUDA init fails at runtime, so a cuDNN mismatch degrades to CPU
            # rather than killing the job. OPENSCRUB_CPU_DNN=1 forces CPU, the
            # same escape hatch the OpenCV DNN path honours.
            sess = _ort_session(found)
            ort_in = sess.get_inputs()[0].name
            ort_out = [o.name for o in sess.get_outputs()]
            # same proof-of-inference the cv2 backend now gets: a model
            # NEITHER backend can actually run must be rejected loudly at
            # load (category INACTIVE), never trusted until mid-scan.
            self._decode(np.asarray(
                sess.run(ort_out, {ort_in: self._probe_blob()})[0]),
                1.0, self.INPUT, self.INPUT)
            self.ort = sess
            self._ort_in = ort_in
            self._ort_out = ort_out
            self.log("      %s: loaded %s (onnxruntime, %s)"
                     % (self.LABEL, base, sess.get_providers()[0]))
        except Exception as e:
            self.log("      %s: failed to load model — OpenCV DNN "
                     "(%s) and onnxruntime (%s) both errored. %s category "
                     "INACTIVE." % (self.LABEL, cv2_err, e, self.KIND))
            self.net = None
            self.ort = None

    def _load_special(self, path):
        """Hook for models that aren't YOLO exports. True = handled
        (loaded, or rejected loudly)."""
        return False

    @property
    def tile_input(self):
        """Input size _maybe_tiled compares the frame with."""
        return self.INPUT

    def _probe_blob(self):
        """A blank letterbox frame in onnxruntime input layout (NCHW RGB
        fp32, /255) — shared by both backends' load-time self-tests."""
        canvas = np.full((self.INPUT, self.INPUT, 3), 114, np.uint8)
        inp = np.ascontiguousarray(
            canvas[:, :, ::-1].transpose(2, 0, 1)[None]).astype(np.float32)
        inp /= 255.0
        return inp

    def _selftest_cv2(self, net):
        """One REAL inference through a candidate OpenCV-DNN net, the same
        call sequence find() runs (blob -> forward -> _decode). Raises on
        any failure so __init__ treats the backend as unusable and falls
        back to onnxruntime — a load probe alone proved worthless on
        OpenCV 5, whose importer defers graph failures to the first
        forward (issue #16)."""
        canvas = np.full((self.INPUT, self.INPUT, 3), 114, np.uint8)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0,
                                     (self.INPUT, self.INPUT),
                                     swapRB=True, crop=False)
        net.setInput(blob)
        self._decode(np.asarray(net.forward()), 1.0, self.INPUT, self.INPUT)

    def _cv2_midscan_rescue(self, err):
        """A cv2.dnn forward that passed the load-time self-test failed
        mid-scan anyway. Dropping the detector silently would fail OPEN
        (the category just stops blurring), so move the model to
        onnxruntime and keep scanning; if onnxruntime cannot take over,
        re-raise so the scan dies LOUDLY instead of shipping an
        under-redacted video."""
        self.log("      %s: OpenCV DNN inference failed mid-scan (%s) — "
                 "moving the model to onnxruntime" % (self.LABEL, err))
        try:
            sess = _ort_session(self.model_path)
            self._ort_in = sess.get_inputs()[0].name
            self._ort_out = [o.name for o in sess.get_outputs()]
            self.ort = sess
            self.net = None
            self.log("      %s: continuing on onnxruntime (%s)"
                     % (self.LABEL, sess.get_providers()[0]))
        except Exception as e2:
            self.log("      %s: onnxruntime could not take over (%s) — "
                     "failing the scan rather than continuing without the "
                     "%s category" % (self.LABEL, e2, self.KIND))
            raise err

    def available(self):
        return self.net is not None or self.ort is not None

    @classmethod
    def resolve_model(cls, model_path=None):
        """Resolve the model file this detector would load, WITHOUT
        loading it — the exact candidate ladder __init__ uses: explicit
        arg > env var > conventional filenames > registry-downloaded ids,
        each searched across every root. Returns (path_or_None,
        registry_input_size_or_None). Shared with the web app's
        /api/model_status so the editor can warn BEFORE a scan that a
        selected category has no model (issue #18)."""
        candidates = []
        if model_path:
            candidates.append(model_path)
        env = os.environ.get(cls.MODEL_ENV)
        if env:
            candidates.append(env)
        here = os.path.dirname(os.path.abspath(__file__))
        # read-only installs (pip / frozen) download models to the
        # per-user data dir instead of next to the code — search both.
        roots = [here]
        if install_is_readonly():
            roots.append(user_data_dir())
        # the auto-download cache (~/.openscrub/models — where YuNet-style
        # fetches land and where the Docker images bake the recommended
        # plate model) is searched LAST, so explicit picks always win.
        # NOTE it is itself a models dir, not a root with a models/ child.
        cache = _model_dir()
        for r in roots:
            candidates += [
                os.path.join(r, "models", cls.DEFAULT_BASE),
                os.path.join(r, cls.DEFAULT_BASE),
            ]
        candidates.append(os.path.join(cache, cls.DEFAULT_BASE))
        # registry-downloaded models are saved as models/<registry-id>.onnx;
        # search those too (recommended entries first), and pick up each
        # model's declared input size from the registry.
        reg_size = {}
        try:
            reg = load_model_registry(cls.KIND)
            for m in sorted(reg,
                            key=lambda x: not x.get("recommended", False)):
                size = int(m.get("input_size", 640) or 640)
                for r in roots:
                    mp = os.path.join(r, "models", "%s.onnx" % m.get("id"))
                    candidates.append(mp)
                    reg_size[mp] = size
                mp = os.path.join(cache, "%s.onnx" % m.get("id"))
                candidates.append(mp)
                reg_size[mp] = size
        except Exception:
            pass
        found = next((c for c in candidates if c and os.path.exists(c)),
                     None)
        return found, reg_size.get(found)

    def find(self, frame, detect_scale=1.0):
        """-> [(x1,y1,x2,y2,conf)] in full-frame pixels. Empty if no model.

        detect_scale is accepted for call-site symmetry with FaceDetector but
        intentionally unused: the letterbox below already resizes every frame
        to the model's fixed input size, so an extra pre-downscale would only
        lose detail without saving time."""
        if self.net is None and self.ort is None:
            return []
        h, w = frame.shape[:2]
        # letterbox to a square INPUT (preserve aspect, pad 114 like YOLO)
        s = self.INPUT / max(h, w)
        nw, nh = int(round(w * s)), int(round(h * s))
        resized = cv2.resize(frame, (nw, nh))
        canvas = np.full((self.INPUT, self.INPUT, 3), 114, np.uint8)
        canvas[:nh, :nw] = resized
        if self.ort is not None:
            # onnxruntime: BGR->RGB, HWC->CHW, /255, batched fp32 (identical
            # preprocessing to the cv2 blob below — only the runtime differs).
            inp = np.ascontiguousarray(
                canvas[:, :, ::-1].transpose(2, 0, 1)[None]).astype(np.float32)
            inp /= 255.0
            out = self.ort.run(self._ort_out, {self._ort_in: inp})[0]
        else:
            blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0,
                                         (self.INPUT, self.INPUT),
                                         swapRB=True, crop=False)
            self.net.setInput(blob)
            try:
                out = self.net.forward()
            except Exception as e:
                # passed the load-time self-test but died on a real frame
                # anyway: rescue onto onnxruntime (or raise, fail closed)
                self._cv2_midscan_rescue(e)
                inp = np.ascontiguousarray(
                    canvas[:, :, ::-1].transpose(2, 0, 1)[None]
                ).astype(np.float32)
                inp /= 255.0
                out = self.ort.run(self._ort_out, {self._ort_in: inp})[0]
        return self._decode(np.asarray(out), s, w, h)

    def _decode(self, out, s, w, h):
        """Turn a raw model output tensor into [(x1,y1,x2,y2,conf)] full-frame
        boxes. Backend-agnostic (OpenCV DNN and onnxruntime feed the same
        arrays) and pure — unit-testable without a model. `s` is the letterbox
        scale, (w,h) the original frame size."""
        # Drop leading singleton (batch) axes WITHOUT collapsing a lone
        # detection row: np.squeeze on (1,1,C) would yield a 1-D vector and
        # lose the single box. cv2 may return (N,C) or (1,N,C) by version.
        while out.ndim > 2 and out.shape[0] == 1:
            out = out[0]
        if out.ndim != 2:
            return []
        # Three ONNX output conventions are supported, auto-detected by shape:
        #
        #  (A) raw YOLOv8 detect head: shape (5, 8400) — rows are cx,cy,w,h,
        #      score for a single class; needs decode + NMS here.
        #  (B) "end2end" export, 6 cols: (N, 6) = x1,y1,x2,y2,score,class,
        #      NMS baked into the graph. Scale back to full-frame pixels.
        #  (C) "end2end" export, 7 cols: (N, 7) = batch,x1,y1,x2,y2,class,
        #      score — the layout the CURRENT open-image-models YOLOv9 models
        #      emit (their postprocess reads cols 1:5 / 5 / 6). Earlier code
        #      only knew (B) and mis-read (C) as a raw head, IndexError-ing on
        #      row[4] and crashing the whole scan (a moving object with a
        #      plate would take the job down). Both end2end widths now parse.
        #
        # ONNX emits end2end as (batch,N,C), so after stripping batch the LAST
        # axis is the attribute axis (C in {6,7}) and rows are axis 0. Accept a
        # transposed export (C on axis 0) only when the other axis is clearly a
        # box count (larger, and not the 8400-anchor raw head).
        a, b = out.shape
        cols = None
        if b in (6, 7):
            rows, cols = out, b
        elif a in (6, 7) and b != 8400 and b > a:
            rows, cols = out.T, a

        res = []
        if cols is not None:
            for r in rows:
                if cols == 7:      # batch,x1,y1,x2,y2,class,score
                    x1, y1, x2, y2, score = (float(r[1]), float(r[2]),
                                             float(r[3]), float(r[4]),
                                             float(r[6]))
                    kls = float(r[5])
                else:              # x1,y1,x2,y2,score,class
                    x1, y1, x2, y2, score = (float(r[0]), float(r[1]),
                                             float(r[2]), float(r[3]),
                                             float(r[4]))
                    kls = float(r[5]) if len(r) > 5 else 0.0
                # multi-class COCO models (person): keep ONLY the wanted
                # class — unless want_any (object tracking) keeps them all
                if (not self.want_any and self.WANT_CLASS is not None
                        and int(kls) != self.WANT_CLASS):
                    continue
                if score < self.thresh:
                    continue
                # scale from letterboxed INPUT-space back to full frame
                bx1, by1, bx2, by2 = x1 / s, y1 / s, x2 / s, y2 / s
                bw, bh = bx2 - bx1, by2 - by1
                ex, ey = bw * self.expand, bh * self.expand
                row = (max(0.0, bx1 - ex), max(0.0, by1 - ey),
                       min(float(w), bx2 + ex), min(float(h), by2 + ey),
                       round(score, 3))
                res.append(row + ((), int(kls)) if self.want_any else row)
            return res

        # raw YOLOv8 head: (5, 8400) -> transpose to per-box rows
        if out.shape[0] < out.shape[1]:
            out = out.T
        nc = out.shape[1] - 4
        boxes, scores, klss = [], [], []
        for row in out:
            if self.want_any and nc > 1:
                kls = int(np.argmax(row[4:4 + nc]))
                score = float(row[4 + kls])
            else:
                kls = self.WANT_CLASS or 0
                score = float(row[4 + kls])
            if score < self.thresh:
                continue
            cx, cy, bw, bh = row[0], row[1], row[2], row[3]
            x = (cx - bw / 2) / s
            y = (cy - bh / 2) / s
            boxes.append([int(x), int(y), int(bw / s), int(bh / s)])
            scores.append(score)
            klss.append(kls)
        if not boxes:
            return []
        # class-aware NMS (offset trick): a ball held by a person must not
        # be suppressed by the person's box
        nboxes = ([[b[0] + k * 8192, b[1] + k * 8192, b[2], b[3]]
                   for b, k in zip(boxes, klss)]
                  if self.want_any else boxes)
        idxs = cv2.dnn.NMSBoxes(nboxes, scores, self.thresh, self.nms)
        for i in np.array(idxs).flatten():
            bx, by, bw, bh = boxes[i]
            ex, ey = int(bw * self.expand), int(bh * self.expand)
            x1 = max(0, bx - ex); y1 = max(0, by - ey)
            x2 = min(w, bx + bw + ex); y2 = min(h, by + bh + ey)
            row = (float(x1), float(y1), float(x2), float(y2), scores[i])
            res.append(row + ((), klss[i]) if self.want_any else row)
        return res


class QRDetector:
    """QR / barcode region detector (built into OpenCV — zero setup).
    A QR code in frame can encode URLs, Wi-Fi credentials, or a vCard,
    and cameras resolve them at surprising distance — treat them like
    plates: detect the REGION every frame and blur it. Detection only,
    never decoded: reading the payload is not our business."""

    def __init__(self, cb=None):
        self.log = (cb.log if cb else print)
        self.qr = cv2.QRCodeDetector()
        try:
            self.bar = cv2.barcode.BarcodeDetector()
        except Exception:
            self.bar = None

    def available(self):
        return True

    def find(self, frame, scale=1.0):
        out = []
        for det in (self.qr, self.bar):
            if det is None:
                continue
            try:
                ok, pts = det.detectMulti(frame)
            except Exception:
                continue
            if not ok or pts is None:
                continue
            for quad in np.asarray(pts).reshape(-1, 4, 2):
                x1, y1 = float(quad[:, 0].min()), float(quad[:, 1].min())
                x2, y2 = float(quad[:, 0].max()), float(quad[:, 1].max())
                w, h = x2 - x1, y2 - y1
                if w < 8 or h < 8 or w > frame.shape[1] * 0.9:
                    continue          # degenerate / full-frame misfire
                px, py = w * 0.08, h * 0.08
                out.append((x1 - px, y1 - py, x2 + px, y2 + py, 0.9))
        return _nms_boxes(out, 0.4)


_FULLWIDTH = {ord(c): ord(a) for c, a in zip(
    "０１２３４５６７８９（）－．，：／＠＃",
    "0123456789()-.,:/@#")}
_FULLWIDTH[0x3000] = 0x20          # ideographic space


def _ascii_forms(s):
    """Map full-width/CJK punctuation and digits to their ASCII forms
    (pure, unit-tested). PP-OCR's vocabulary is Chinese-first and it
    returns '（555）013-8842' for a plain US phone number — no PII regex
    matches that, so a real phone number sailed through untouched. The
    glyphs are visually identical to a reader; only the code points
    differ, so normalizing costs nothing and closes the hole."""
    return s.translate(_FULLWIDTH)


def _ctc_greedy_decode(logits, charmap, space_thresh=0.01, with_pos=False):
    """Greedy CTC decode (pure, unit-tested) for the PP-OCR recognizer.
    Per-timestep argmax, collapse consecutive repeats, drop blank
    (index 0), map indices through charmap. `charmap[0]` is the blank.
    Returns (text, mean confidence over the kept, non-blank steps).

    SPACE RECOVERY: PP-OCR's space class routinely loses the argmax to
    blank at real word gaps, so a pure argmax decode welds words
    together — "SSN 123-45-6789" came back as "SSN123-45-6789" and
    "4210 Kestrel Hollow Road" as "4210KestrelHollowRoad", which breaks
    EVERY multi-token PII regex (address/phone/ssn silently stopped
    matching once this backend became the CPU/Intel/Windows default).
    The signal is there underneath: measured on real frames, the peak
    space-class probability inside a word-gap blank run ranges 0.013 to
    0.165 while inside a word it stays at or below 0.001 — at least a
    10x separation everywhere it was measured (the first threshold,
    0.05, sat INSIDE the word-gap range and welded exactly the rows
    whose gap signal was weakest: small text — "SSN123-45-6789" again).
    So when a blank run between two characters carries space probability
    above space_thresh, emit the space the argmax dropped. Languages
    that do not use spaces are unaffected (space probability stays flat).

    with_pos=True additionally returns the per-character TIMESTEP of
    each emitted char (recovered spaces get their blank run's start).
    Timesteps map linearly onto the crop width, which gives true
    per-word boxes downstream — the proportional character-count split
    used before drifted off the real word positions and blur landed
    beside the text it was covering."""
    idx = logits.argmax(1)
    prob = logits.max(1)
    sp = (len(charmap) - 1) if (charmap and charmap[-1] == " ") else -1
    chars, confs, pos, prev = [], [], [], -1
    run = None                      # start index of the current blank run
    for t in range(len(idx)):
        i = int(idx[t])
        if i == 0:
            if run is None:
                run = t
            prev = i
            continue
        if i != prev and i < len(charmap):
            # any nonempty blank run can carry a space: a tight det crop
            # compresses the word gap to a SINGLE timestep (measured
            # p=0.02-0.065 there, still ~10x above the within-word
            # ceiling of ~0.001) — requiring 2+ steps welded exactly
            # those rows
            if (sp > 0 and chars and run is not None and t - run >= 1
                    and charmap[i] != " " and chars[-1] != " "
                    and float(logits[run:t, sp].max()) > space_thresh):
                chars.append(" ")
                pos.append(run)
            chars.append(charmap[i])
            confs.append(float(prob[t]))
            pos.append(t)
        run = None
        prev = i
    text = "".join(chars)
    conf = float(np.mean(confs)) if confs else 0.0
    if with_pos:
        return text, conf, pos
    return text, conf


def _decode_db(prob, w, h, nw, nh, thresh=0.3, box_thresh=0.5, pad_frac=0.55):
    """Pure DB-head decode (unit-tested): probability map -> text-region
    boxes in frame coords. Contours on the thresholded map are scored
    by their MEAN probability; boxes are unclipped outward by ~55% of
    the short side because DB is trained on SHRUNK text kernels — the
    pad restores full glyph coverage (over-cover beats a clipped
    ascender, fail closed). OCR crops pass a SMALLER pad_frac: the
    recognizer wants a tight line, not a blur-safety margin of extra
    background."""
    bitmap = (prob > thresh).astype(np.uint8)
    cnts, _ = cv2.findContours(bitmap, cv2.RETR_LIST,
                               cv2.CHAIN_APPROX_SIMPLE)
    sx, sy = w / float(nw), h / float(nh)
    out = []
    for c_ in cnts:
        if cv2.contourArea(c_) < 9:
            continue
        mask = np.zeros_like(bitmap)
        cv2.drawContours(mask, [c_], -1, 1, -1)
        score = float((prob * mask).sum() / max(1, int(mask.sum())))
        if score < box_thresh:
            continue
        x, y, bw, bh = cv2.boundingRect(c_)
        pad = int(round(pad_frac * min(bw, bh))) + 1
        out.append(((x - pad) * sx, (y - pad) * sy,
                    (x + bw + pad) * sx, (y + bh + pad) * sy,
                    round(score, 3)))
    return out


class TextRegionDetector:
    """Scene-text region detector — the "anytext" category. Finds text
    REGIONS in the wild (street signs, name badges, papers on a desk,
    whiteboards, handwriting) WITHOUT reading them: you don't need to
    know what a badge says to know it should be blurred, and detection
    works where OCR cannot. PP-OCRv6 small det, official PaddlePaddle
    ONNX export (Apache-2.0), auto-downloaded (~10MB) and sha256-pinned
    exactly like YuNet — zero setup."""

    def __init__(self, cb=None, thresh=0.2, box_thresh=0.45):
        self.log = (cb.log if cb else print)
        self.thresh, self.box_thresh = float(thresh), float(box_thresh)
        self.sess = None
        self._in = None
        try:
            path = os.path.join(_model_dir(),
                                "text_detection_ppocrv6_small.onnx")
            if not os.path.exists(path) or os.path.getsize(path) < 10000:
                self.log("      downloading text-region model "
                         "(~10 MB, one time)…")
                _fetch_model(PPDET_URL, path, sha256=PPDET_SHA256,
                             log_fn=self.log)
            self.sess = _ort_session(path)
            self._in = self.sess.get_inputs()[0].name
            self.log("      all-text detector: PP-OCRv6 det loaded "
                     "(text regions are blurred, never read)")
        except Exception as e:
            self.log("      all-text detector unavailable (%s) — the "
                     "anytext category is INACTIVE this run" % e)
            self.sess = None

    def available(self):
        return self.sess is not None

    def find(self, frame, scale=1.0):
        if self.sess is None:
            return []
        h, w = frame.shape[:2]
        s = 960.0 / max(h, w) if max(h, w) > 960 else 1.0
        nh = max(32, int(round(h * s / 32)) * 32)
        nw = max(32, int(round(w * s / 32)) * 32)
        img = cv2.resize(frame, (nw, nh)).astype(np.float32) / 255.0
        img = ((img[:, :, ::-1] - (0.485, 0.456, 0.406))
               / (0.229, 0.224, 0.225))
        blob = img.transpose(2, 0, 1)[None].astype(np.float32)
        try:
            prob = self.sess.run(None, {self._in: blob})[0][0, 0]
        except Exception:
            return []
        return _decode_db(prob, w, h, nw, nh, self.thresh, self.box_thresh)


class OnnxOcrBackend(OcrBackend):
    """OCR (reads text) using PaddleOCR's PP-OCRv6 small models — detection +
    recognition — run through onnxruntime instead of the PaddlePaddle
    framework. Same model family as PaddleBackend (which may run a
    larger size), but with NO paddlepaddle dependency: inference rides the engine's
    execution-provider ladder (`_ort_session`), so it GPU-ACCELERATES on
    OpenVINO (Intel iGPUs / Arc) and CUDA (NVIDIA), CPU otherwise. This
    is the better-than-Tesseract, GPU-accelerated OCR for the Intel and
    CPU builds; NVIDIA keeps PaddleBackend for now. Output is identical
    in shape to PaddleBackend — line detection, per-word split by
    proportional width — so `detect_phi` behaves the same downstream."""

    def __init__(self, device="auto", cb=None):
        self.log = (cb.log if cb else print)
        md = _model_dir()
        det_path = os.path.join(md, "text_detection_ppocrv6_small.onnx")
        if not os.path.exists(det_path) or os.path.getsize(det_path) < 10000:
            self.log("      downloading OCR detection model "
                     "(~10 MB, one time)…")
            _fetch_model(PPDET_URL, det_path, sha256=PPDET_SHA256,
                         log_fn=self.log)
        rec_path = os.path.join(md, "text_recognition_ppocrv6_small.onnx")
        if not os.path.exists(rec_path) or os.path.getsize(rec_path) < 10000:
            self.log("      downloading OCR recognition model "
                     "(~21 MB, one time)…")
            _fetch_model(PPREC_URL, rec_path, sha256=PPREC_SHA256,
                         log_fn=self.log)
        yml_path = os.path.join(md, "text_recognition_ppocrv6_small.yml")
        if not os.path.exists(yml_path):
            _fetch_model(PPREC_YML_URL, yml_path, sha256=PPREC_YML_SHA256,
                         log_fn=self.log)
        import yaml
        with open(yml_path, encoding="utf-8") as fh:
            chars = yaml.safe_load(fh)["PostProcess"]["character_dict"]
        # CTC vocabulary: blank at 0, dict chars at 1..N, space last.
        self.charmap = [""] + list(chars) + [" "]
        self.det = _ort_session(det_path)
        self.rec = _ort_session(rec_path)
        self._din = self.det.get_inputs()[0].name
        self._rin = self.rec.get_inputs()[0].name
        try:
            prov = self.det.get_providers()[0]
        except Exception:
            prov = "?"
        self.log("      OCR engine: PP-OCRv6 via onnxruntime (%s) — "
                 "GPU-accelerated where available" % prov)

    DET_SIDE = 960          # the text finder's normal long side

    def _detect(self, frame, side=DET_SIDE):
        """DB text-line boxes, tight pad (rec wants the line, not margin)."""
        h, w = frame.shape[:2]
        s = float(side) / max(h, w) if max(h, w) > side else 1.0
        nh = max(32, int(round(h * s / 32)) * 32)
        nw = max(32, int(round(w * s / 32)) * 32)
        img = cv2.resize(frame, (nw, nh)).astype(np.float32) / 255.0
        img = ((img[:, :, ::-1] - (0.485, 0.456, 0.406))
               / (0.229, 0.224, 0.225))
        blob = img.transpose(2, 0, 1)[None].astype(np.float32)
        try:
            prob = self.det.run(None, {self._din: blob})[0][0, 0]
        except Exception:
            return []
        return _decode_db(prob, w, h, nw, nh, 0.2, 0.45, pad_frac=0.12)

    # Word-break thresholds for _ctc_greedy_decode, one reading each. No
    # single value works: measured across fonts, the space probability
    # INSIDE a word reaches 0.05-0.1 while real gaps go down to 0.013, so
    # 0.01 shreds "jane_doe@example.com" into "jane doe@example .com" (an
    # email went out UNBLURRED, issue #29) and 0.5 welds "SSN 123-45-6789".
    # 0.01 is the primary reading; >= 1 keeps only the spaces the model
    # itself chose.
    SPACE_THRESHOLDS = (0.01, 0.1, 1.0)

    # widest recognizer input, at H=48. A longer line is read in pieces:
    # squeezing it to fit made text illegible, and a 14 px email at the end
    # of a full-width 1080p line went out unblurred.
    MAX_REC_W = 2000

    @staticmethod
    def _cut_points(crop, piece):
        """Columns that split a long line crop into pieces at most `piece`
        px wide: [(x, is_word_gap), ...]. Each cut goes through the middle
        of the widest ink-free gap in the last third of the piece, so it
        falls between words whenever there is a gap to use."""
        h, w = crop.shape[:2]
        ink = np.ptp(crop.reshape(h, w, -1).max(2).astype(np.int16), axis=0)
        cuts, x = [], 0
        while w - x > piece:
            lo, hi = x + int(piece * 0.67), x + piece
            seg = ink[lo:hi]
            quiet = seg <= seg.min() + 0.2 * max(1, int(seg.max() - seg.min()))
            best, start = (0, len(seg) - 1), None
            for i, q in enumerate(list(quiet) + [False]):
                if q and start is None:
                    start = i
                elif not q and start is not None:
                    if i - start > best[0]:
                        best = (i - start, (start + i) // 2)
                    start = None
            x = lo + best[1]
            cuts.append((x, best[0] >= 0.2 * h))
        return cuts

    def _recognize(self, crop):
        """Per-timestep character probabilities for one line crop."""
        h, w = crop.shape[:2]

        def run(c):
            rw = max(16, min(self.MAX_REC_W,
                             int(round(48.0 * c.shape[1] / h))))
            img = cv2.resize(c, (rw, 48)).astype(np.float32)
            img = img.transpose(2, 0, 1) / 255.0
            img = (img - 0.5) / 0.5
            return self.rec.run(None, {self._rin:
                                       img[None].astype(np.float32)})[0][0]
        if 48.0 * w / h <= self.MAX_REC_W:
            return run(crop)
        # pieces a little under the cap; every piece keeps the same scale,
        # so the joined timesteps still map linearly onto the crop
        cuts = self._cut_points(crop, max(1, int(0.8 * self.MAX_REC_W
                                                 * h / 48.0)))
        xs = [0] + [c[0] for c in cuts] + [w]
        parts = [np.array(run(crop[:, a:b])) for a, b in zip(xs, xs[1:])
                 if b > a]
        for (_, gap), left, right in zip(cuts, parts, parts[1:]):
            if not gap:
                continue
            # the word gap we cut through is gone from both pieces: put
            # the space back on a blank step beside the cut
            for row in (left[-1], right[0]):
                if int(row.argmax()) == 0:
                    row[:] = 0.0
                    row[-1] = 1.0
                    break
        return np.concatenate(parts)

    def _read_line(self, crop):
        """Recognize one text-line crop (BGR) -> one (text, mean
        confidence, char timesteps, total timesteps) per SPACE_THRESHOLDS
        entry, all from a single inference. PP-OCR rec: resize to H=48
        keeping aspect, normalize BGR to [-1,1], greedy CTC decode
        (collapse repeats, drop blank). The timesteps map linearly onto
        the crop width, so callers can place each WORD exactly."""
        h, w = crop.shape[:2]
        if h < 2 or w < 2:
            return []
        try:
            y = self._recognize(crop)
        except Exception:
            return []
        out = []
        for th in self.SPACE_THRESHOLDS:
            txt, conf, pos = _ctc_greedy_decode(y, self.charmap,
                                                space_thresh=th,
                                                with_pos=True)
            # _ascii_forms is a 1:1 mapping — positions stay aligned
            out.append((_ascii_forms(txt), conf, pos, max(1, len(y))))
        return out

    @staticmethod
    def _split_words(txt, conf, pos, T, box):
        """line box -> per-word boxes from the CTC TIMESTEPS: the
        recognizer says exactly where each character sits across the crop,
        so each word gets its true x-range (the old proportional
        character-count split drifted off the real positions and blur
        landed beside the text). Half a timestep cell of margin on each
        side covers glyph edges."""
        x1, y1, x2, y2 = box
        cell = (float(x2) - float(x1)) / T
        out, i = [], 0
        while i < len(txt):
            if txt[i] == " ":
                i += 1
                continue
            j = i
            while j < len(txt) and txt[j] != " ":
                j += 1
            wx1 = x1 + pos[i] * cell - 0.8 * cell
            wx2 = x1 + (pos[j - 1] + 1) * cell + 0.8 * cell
            out.append((txt[i:j], (int(max(x1, wx1)), int(y1),
                                   int(min(x2, wx2)), int(y2)), conf))
            i = j
        return out

    def _line_boxes(self, frame, side=DET_SIDE):
        H, W = frame.shape[:2]
        boxes = []
        for x1, y1, x2, y2, _ in self._detect(frame, side):
            b = (max(0, int(x1)), max(0, int(y1)),
                 min(W, int(x2)), min(H, int(y2)))
            if b[2] - b[0] >= 6 and b[3] - b[1] >= 6:
                boxes.append(b)
        return boxes

    def _read_box(self, frame, b, boxes):
        """Word lists for one line: [primary, one per SPACE_THRESHOLDS
        entry], or None when nothing was read."""
        x1, y1, x2, y2 = b
        tight = self._read_line(frame[y1:y2, x1:x2])
        if not tight:
            return None
        others = tight[1:]
        yb = self._tall_bottom(frame, b, boxes)
        if yb is not None:
            others = self._read_line(frame[y1:yb, x1:x2]) or others
        first = self._split_words(*tight[0], b)
        return [first] + [self._split_words(*others[k], b)
                          if k < len(others) else first
                          for k in range(len(self.SPACE_THRESHOLDS))]

    def read(self, frame):
        """OcrWords: the primary reading (tight crop, most eager word
        breaks), plus alternatives with fewer breaks — from a taller crop
        when something is drawn below the line. Word boxes always use the
        tight line box, so the readings line up.

        HIGH-RESOLUTION FRAMES get a second, finer search for lines: at
        960 px, 14 px text on a 4K frame is under 4 px tall and was not
        found at all. The finer pass only adds. Lines the normal pass
        missed join every reading; lines it boxed differently become extra
        alternatives, never replacements."""
        boxes = self._line_boxes(frame)
        long_side = max(frame.shape[:2])
        fine = []
        if long_side >= 2.6 * self.DET_SIDE:
            fine = self._line_boxes(frame, max(2 * self.DET_SIDE,
                                               long_side // 2))
        same = {}                       # fine box -> equivalent normal box
        for f in fine:
            m = max(boxes, key=lambda b: _iou(f, b), default=None)
            if m is not None and _iou(f, m) >= 0.6:
                same[f] = m
        def inside(f, b):
            ow = min(f[2], b[2]) - max(f[0], b[0])
            oh = min(f[3], b[3]) - max(f[1], b[1])
            return (max(0, ow) * max(0, oh)
                    / float((f[2] - f[0]) * (f[3] - f[1])))
        new = [f for f in fine if f not in same
               and all(inside(f, b) < 0.3 and inside(b, f) < 0.3
                       for b in boxes)]
        read = {b: self._read_box(frame, b, boxes) for b in boxes}
        for f in fine:
            if f not in same:
                read[f] = self._read_box(frame, f, fine)
        layers = [boxes + new]
        if len(new) + len(same) < len(fine):
            layers.append([same.get(f, f) for f in fine])
        readings = [[w for b in lay if read[b] for w in read[b][k]]
                    for lay in layers
                    for k in range(1 + len(self.SPACE_THRESHOLDS))]
        primary, alts = readings[0], readings[1:]
        # identical readings (most frames of plain text) cost nothing more
        keep, seen = [], [[w[0] for w in primary]]
        for a in alts:
            texts = [w[0] for w in a]
            if texts not in seen:
                seen.append(texts)
                keep.append(a)
        return OcrWords(primary, keep)


# COCO display classes whose CONTENT leaks (a filmed monitor or phone
# shows everything on it): tv, laptop, cell phone
SCREEN_CLASSES = (62, 63, 67)

# Default confidence cutoff for person/screen detection. It was 0.5 until
# v1.0.102: on 300 labelled COCO photos (713 people) that left 35% of the
# people uncovered with the then-recommended model, against 19% at 0.25,
# for 0.2% more of the picture wrongly blurred.
PERSON_THRESH = 0.25

# RF-DETR scores the 91 original COCO category ids; everything else here
# uses the 80-class numbering (COCO_NAMES). Position = 80-class id.
COCO91_IDS = tuple(i for i in range(1, 91) if i not in
                   (12, 26, 29, 30, 45, 66, 68, 69, 71, 83))


def _is_rfdetr_seg(path):
    """True if the ONNX file is an RF-DETR segmentation export (its graph
    names the outputs pred_boxes + pred_masks; no YOLO export does)."""
    import mmap
    try:
        with open(path, "rb") as f, mmap.mmap(
                f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            return (mm.find(b"pred_masks") != -1
                    and mm.find(b"pred_boxes") != -1)
    except Exception:
        return False


class PersonDetector(PlateDetector):
    """Full-BODY person detector: a face blur hides the face, but clothing,
    build, tattoos and gait still identify someone — the person category
    blurs the whole silhouette box. Same dual-backend YOLO ONNX machinery
    as PlateDetector; multi-class COCO models are filtered to class 0
    (person). Curated models live in person_models.json (YOLOv10 end2end
    exports: NMS-free (1,300,6) output, handled by the 6-col decode path).
    INERT without a model file — exactly like plates."""

    MODEL_ENV = "OPENSCRUB_PERSON_MODEL"
    KIND = "person"
    LABEL = "person detector"
    DEFAULT_BASE = "person_yolov8.onnx"
    WANT_CLASS = 0       # COCO class 0 = person
    rfdetr = False       # an RF-DETR segmentation model is loaded

    def __init__(self, cb=None, model_path=None, thresh=PERSON_THRESH,
                 nms=0.45, expand=0.06, input_size=640):
        super().__init__(cb, model_path=model_path, thresh=thresh, nms=nms,
                         expand=expand, input_size=input_size)
        # segmentation models (YOLO -seg exports) have a SECOND output: the
        # (1,32,160,160) prototype masks. When present, find() returns
        # per-person silhouette polygons and the renderer masks only the
        # body — detection-only models still work and blur the box.
        self.seg = False
        try:
            if self.ort is not None:
                self.seg = len(self.ort.get_outputs()) >= 2
            elif self.net is not None:
                self.seg = len(self.net.getUnconnectedOutLayersNames()) >= 2
        except Exception:
            self.seg = False
        # Segmentation graphs have TWO outputs, and OpenCV DNN's layer
        # fusion can assert on multi-output forward AT INFERENCE TIME
        # ('biasLayerData->outputBlobsWrappers.size() == 1 in fuseLayers',
        # seen on the 4.10 CUDA build) — a failure the load-time probe
        # cannot catch and that used to kill the whole scan. Segmentation
        # therefore ALWAYS runs on onnxruntime (a hard dep; GPU build in
        # the CUDA image), rebuilding the session from the resolved path.
        # REGRESSION NOTE: this block is the TAIL OF __init__ — a method
        # inserted between the probe above and this block once orphaned
        # it into dead code and silently broke silhouettes on the CUDA
        # image (v1.0.65). test_person_seg_migration_lives_in_init pins
        # its location.
        if self.seg and self.ort is None and self.net is not None:
            try:
                sess = _ort_session(self.model_path)
                self.ort = sess
                self._ort_in = sess.get_inputs()[0].name
                self._ort_out = [o.name for o in sess.get_outputs()]
                self.net = None
                self.log("      person detector: segmentation model moved "
                         "to onnxruntime (%s) — OpenCV DNN multi-output "
                         "inference is unreliable"
                         % sess.get_providers()[0])
            except Exception as e:
                self.seg = False
                self.log("      person detector: could not open the "
                         "segmentation model with onnxruntime (%s) — "
                         "falling back to BOX masks via OpenCV DNN." % e)
        if self.seg or self.rfdetr:
            self.seg = True
            self.log("      person detector: segmentation model — masking "
                     "body silhouettes, not boxes")

    # -- RF-DETR segmentation (Apache-2.0; recommended since v1.0.102) --
    RF_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    RF_STD = np.array([0.229, 0.224, 0.225], np.float32)
    # a DETR needs no NMS by design, but a low cutoff lets a few duplicate
    # queries through, and each would become its own review card. On 180
    # labelled photos 0.6 removed half of them without losing anyone;
    # 0.45 (the YOLO value) lost people standing behind someone else.
    RF_NMS = 0.6

    @property
    def tile_input(self):
        # RF-DETR's 312 px input finds what the 640 px YOLOs find, so it
        # tiles like a 640 model — taken literally, 312 would mean ten
        # passes over every 1080p frame instead of five
        return max(640, self.INPUT) if self.rfdetr else self.INPUT

    def _load_special(self, path):
        if not _is_rfdetr_seg(path):
            return False
        base = os.path.basename(path)
        try:
            sess = _ort_session(path)
            prov = sess.get_providers()[0]
            if prov != "CPUExecutionProvider":
                # a GPU runtime that can't run this graph — or runs it
                # and gets a different answer — must not decide who gets
                # blurred: check it against the CPU once, at load
                import onnxruntime as ort
                cpu = ort.InferenceSession(
                    path, providers=["CPUExecutionProvider"])
                try:
                    self._rf_same_answer(sess, cpu)
                except Exception as e:
                    self.log("      person detector: %s can't be trusted "
                             "with this model (%s) — running it on the CPU "
                             "(slower)" % (prov, str(e)[:160]))
                    sess = cpu
            self._rf_bind(sess)
            self._find_rfdetr(np.full((48, 64, 3), 114, np.uint8))
            self.log("      person detector: loaded %s (onnxruntime, %s)"
                     % (base, sess.get_providers()[0]))
        except Exception as e:
            self.ort = None
            self.rfdetr = False
            self.log("      person detector: failed to load %s (%s). "
                     "person category INACTIVE." % (base, e))
        return True

    def _rf_bind(self, sess):
        inp = sess.get_inputs()[0]
        self.INPUT = int(inp.shape[2])
        self._ort_in = inp.name
        self._ort_out = ["logits", "pred_boxes", "pred_masks"]
        self.ort = sess
        self.rfdetr = True

    def _rf_same_answer(self, sess, ref):
        """Raise unless both sessions agree on a fixed test picture.
        Compared as sorted values: query order may legitimately differ."""
        n = int(ref.get_inputs()[0].shape[2])
        rng = np.random.default_rng(0)
        pic = cv2.resize(rng.random((9, 9, 3)).astype(np.float32), (n, n),
                         interpolation=cv2.INTER_CUBIC)
        x = ((pic - self.RF_MEAN) / self.RF_STD).transpose(2, 0, 1)[None]
        names = ["logits", "pred_boxes", "pred_masks"]
        a, b = [s_.run(names, {ref.get_inputs()[0].name:
                               np.ascontiguousarray(x, np.float32)})
                for s_ in (sess, ref)]
        for name, u, v, tol in zip(names, a, b, (0.5, 0.05, 0.05)):
            u, v = (np.asarray(q, np.float32)[0] for q in (u, v))
            if u.shape != v.shape or not np.isfinite(u).all():
                raise RuntimeError("bad %s output" % name)
            if name == "logits":
                u, v = u.max(1), v.max(1)
            elif name == "pred_masks":      # share of the picture masked
                u, v = ((q > 0).mean((1, 2)) for q in (u, v))
            off = float(np.abs(np.sort(u, 0) - np.sort(v, 0)).mean())
            if off > tol:
                raise RuntimeError("%s differ from the CPU by %.2f"
                                   % (name, off))

    def _find_rfdetr(self, frame):
        h, w = frame.shape[:2]
        n = self.INPUT
        shrink = max(h, w) > n
        x = cv2.resize(frame, (n, n), interpolation=(
            cv2.INTER_AREA if shrink else cv2.INTER_LINEAR))
        x = (x[:, :, ::-1].astype(np.float32) / 255.0
             - self.RF_MEAN) / self.RF_STD
        logits, boxes, masks = self.ort.run(self._ort_out, {
            self._ort_in: np.ascontiguousarray(x.transpose(2, 0, 1)[None],
                                               np.float32)})
        return self._decode_rfdetr(logits, boxes, masks, w, h)

    def _decode_rfdetr(self, logits, boxes, masks, w, h):
        """Pure (unit-testable): RF-DETR outputs -> silhouette rows, the
        same shape _decode_seg returns. logits (1,Q,91) are per-class
        sigmoid scores on COCO's original ids, boxes (1,Q,4) are
        normalized cx,cy,w,h, masks (1,Q,mh,mw) are logits over the WHOLE
        picture (it is squeezed to a square, not letterboxed)."""
        p = 1.0 / (1.0 + np.exp(-np.asarray(logits, np.float32)[0]))
        p = p[:, list(COCO91_IDS)]                  # -> 80-class ids
        if self.want_any:
            kls = p.argmax(1)
        else:
            kls = np.full(len(p), self.WANT_CLASS or 0)
        score = p[np.arange(len(p)), kls]
        keep = np.where(score >= self.thresh)[0]
        if not len(keep):
            return []
        # work on a canvas like the YOLO path's: long side 640, true aspect
        s = 640.0 / max(h, w)
        cw, ch = max(1, int(round(w * s))), max(1, int(round(h * s)))
        bx = np.asarray(boxes, np.float32)[0]
        rects = []
        for i in keep:
            cx, cy, bw, bh = (float(v) for v in bx[i])
            rects.append([int((cx - bw / 2) * cw), int((cy - bh / 2) * ch),
                          int(bw * cw), int(bh * ch)])
        off = [[r[0] + int(kls[i]) * 8192, r[1] + int(kls[i]) * 8192,
                r[2], r[3]] for r, i in zip(rects, keep)]
        idxs = cv2.dnn.NMSBoxes(off, [float(score[i]) for i in keep],
                                self.thresh, self.RF_NMS)
        res = []
        for j in np.array(idxs).flatten():
            i = keep[j]
            m = cv2.resize(np.asarray(masks[0][i], np.float32), (cw, ch))
            row = self._mask_row(m > 0, rects[j], s, w, h, float(score[i]))
            if row is not None:
                res.append(row + (int(kls[i]),) if self.want_any else row)
        return res

    def find_classes(self, frame, scale=1.0, classes=SCREEN_CLASSES):
        """Detections for OTHER COCO classes from the same loaded model
        (e.g. tv/laptop/phone for the "screen" category) — the person
        model is an 80-class COCO net, so extra categories are free.
        Rows come back as (x1,y1,x2,y2,conf,poly) like find()."""
        prev = self.want_any
        self.want_any = True
        try:
            rows = self.find(frame, scale)
        finally:
            self.want_any = prev
        out = []
        for r in rows:
            kls = int(r[6]) if len(r) > 6 else -1
            if kls in classes:
                out.append(r[:6] if len(r) > 5 else r[:5] + ((),))
        return out

    def find(self, frame, detect_scale=1.0):
        """-> [(x1,y1,x2,y2,conf[,polys])] — 6th element (silhouette
        contours normalized to the box) present only for -seg models."""
        if self.rfdetr:
            return self._find_rfdetr(frame)
        if not self.seg:
            return super().find(frame, detect_scale)
        if self.net is None and self.ort is None:
            return []
        h, w = frame.shape[:2]
        sc = self.INPUT / max(h, w)
        nw, nh = int(round(w * sc)), int(round(h * sc))
        canvas = np.full((self.INPUT, self.INPUT, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(frame, (nw, nh))
        if self.ort is not None:
            inp = np.ascontiguousarray(
                canvas[:, :, ::-1].transpose(2, 0, 1)[None]).astype(np.float32)
            inp /= 255.0
            outs = self.ort.run(None, {self._ort_in: inp})
        else:
            try:
                blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0,
                                             (self.INPUT, self.INPUT),
                                             swapRB=True, crop=False)
                self.net.setInput(blob)
                outs = self.net.forward(
                    self.net.getUnconnectedOutLayersNames())
            except Exception as e:
                # e.g. OpenCV 4.10 fuseLayers assertion — degrade to box
                # detection instead of crashing the scan (logged once)
                self.seg = False
                self.log("      person detector: multi-output inference "
                         "failed on this OpenCV build (%s) — continuing "
                         "with BOX masks instead of silhouettes."
                         % str(e).strip().splitlines()[-1][:120])
                return super().find(frame, detect_scale)
        proto = next((np.asarray(o) for o in outs
                      if np.asarray(o).ndim == 4
                      and np.asarray(o).shape[1] == 32), None)
        det = next((np.asarray(o) for o in outs
                    if np.asarray(o) is not None
                    and np.asarray(o).ndim in (2, 3)
                    and np.asarray(o).shape[-1] >= 100), None)
        if proto is None or det is None:
            # not the layout we expect after all — degrade to box decode
            det0 = next((np.asarray(o) for o in outs
                         if np.asarray(o).ndim in (2, 3)), None)
            return self._decode(det0, sc, w, h) if det0 is not None else []
        return self._decode_seg(det, proto, sc, w, h)

    def _decode_seg(self, det, proto, s, w, h):
        """Pure (unit-testable): YOLO-seg output pair -> silhouette boxes.
        det: (1, 4+nc+32, N) raw head; proto: (1, 32, ph, pw) prototype
        masks. Mask = sigmoid(coeffs @ protos), cropped to the box,
        thresholded at 0.5, then traced into polygons normalized to the
        (expanded) detection box."""
        det = np.asarray(det, np.float32)
        while det.ndim > 2 and det.shape[0] == 1:
            det = det[0]
        if det.ndim != 2:
            return []
        if det.shape[0] < det.shape[1]:
            det = det.T                        # (N, 4+nc+32)
        nc = det.shape[1] - 36
        if nc < 1:
            return []
        ccol = 4 + (self.WANT_CLASS or 0)
        boxes, scores, coefs, klss = [], [], [], []
        for r in det:
            if self.want_any and nc > 1:
                kls = int(np.argmax(r[4:4 + nc]))
                score = float(r[4 + kls])
            else:
                kls = self.WANT_CLASS or 0
                score = float(r[ccol])
            if score < self.thresh:
                continue
            cx, cy, bw, bh = (float(r[0]), float(r[1]),
                              float(r[2]), float(r[3]))
            boxes.append([int(cx - bw / 2), int(cy - bh / 2),
                          int(bw), int(bh)])
            scores.append(score)
            coefs.append(np.asarray(r[4 + nc:4 + nc + 32], np.float32))
            klss.append(kls)
        if not boxes:
            return []
        # class-aware NMS (offset trick) in want_any tracking mode
        nboxes = ([[b[0] + k * 8192, b[1] + k * 8192, b[2], b[3]]
                   for b, k in zip(boxes, klss)]
                  if self.want_any else boxes)
        idxs = cv2.dnn.NMSBoxes(nboxes, scores, self.thresh, self.nms)
        proto = np.asarray(proto, np.float32)
        ph, pw = proto.shape[2], proto.shape[3]
        P = proto[0].reshape(32, -1)
        res = []
        for i in np.array(idxs).flatten():
            bx, by, bw, bh = boxes[i]
            m = (coefs[i] @ P).reshape(ph, pw)
            m = 1.0 / (1.0 + np.exp(-m))
            m = cv2.resize(m, (self.INPUT, self.INPUT))
            row = self._mask_row(m > 0.5, boxes[i], s, w, h, scores[i])
            if row is not None:
                res.append(row + (klss[i],) if self.want_any else row)
        return res

    def _mask_row(self, m, box, s, w, h, score):
        """One detection -> (x1,y1,x2,y2,score,polys), shared by every
        silhouette decoder. m: boolean mask on a canvas that is the frame
        scaled by s; box: [x,y,w,h] on that canvas. None if the box lies
        outside it."""
        mh, mw = m.shape[:2]
        bx, by, bw, bh = box
        x1i, y1i = max(0, bx), max(0, by)
        x2i = min(mw, bx + bw)
        y2i = min(mh, by + bh)
        if x2i <= x1i or y2i <= y1i:
            return None
        # crop the mask to the EXPANDED region the polygons are
        # normalized to, not the tight box — the tight crop CLIPPED
        # body parts the mask knew about (a real dog's snout stayed
        # unblurred at the box edge during an occlusion pass)
        px_ = int(bw * self.expand)
        py_ = int(bh * self.expand)
        mx1, my1 = max(0, bx - px_), max(0, by - py_)
        mx2 = min(mw, bx + bw + px_)
        my2 = min(mh, by + bh + py_)
        mask = np.zeros((mh, mw), np.uint8)
        mask[my1:my2, mx1:mx2] = m[my1:my2, mx1:mx2].astype(np.uint8)
        # expanded box in frame coordinates (this becomes cbox)
        fx1, fy1, fx2, fy2 = x1i / s, y1i / s, x2i / s, y2i / s
        ex = (fx2 - fx1) * self.expand
        ey = (fy2 - fy1) * self.expand
        rx1, ry1 = max(0.0, fx1 - ex), max(0.0, fy1 - ey)
        rx2 = min(float(w), fx2 + ex)
        ry2 = min(float(h), fy2 + ey)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in cnts:
            if cv2.contourArea(c) < 16:
                continue
            c = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2)
            c = c.astype(np.float64) / s          # to frame coords
            qx = (c[:, 0] - rx1) / max(1e-6, rx2 - rx1)
            qy = (c[:, 1] - ry1) / max(1e-6, ry2 - ry1)
            polys.append(tuple(
                (round(float(a), 4), round(float(b), 4))
                for a, b in zip(qx, qy)))
        return (rx1, ry1, rx2, ry2, round(score, 3), tuple(polys))


def _nms_boxes(boxes, thr=0.4):
    """Greedy IoU NMS over [x1,y1,x2,y2,score] lists."""
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.float64)
    idx = b[:, 4].argsort()[::-1]
    keep = []
    while len(idx):
        i = idx[0]
        keep.append(boxes[i])
        rest = idx[1:]
        xx1 = np.maximum(b[i, 0], b[rest, 0])
        yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2])
        yy2 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        a1 = (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1])
        a2 = (b[rest, 2] - b[rest, 0]) * (b[rest, 3] - b[rest, 1])
        iou = inter / np.maximum(a1 + a2 - inter, 1e-6)
        idx = rest[iou < thr]
    return keep


# CLOSE-UP FACE EXPANSION. A fixed 15% margin is right for ordinary
# footage, but in an extreme close-up the neck, collar and clothing just
# below the blur still carry identity: on the public-domain interview
# benchmark clip one fully-blurred close-up face was RE-IDENTIFIED (SFace
# similarity 0.63 >= 0.55) from the neck and uniform insignia under the
# blur. `--coverage concealed` can't help there — it shapes PERSON masks,
# and a frame-filling close-up yields no person detection at all. A 0.45
# margin closed it (0.49, below threshold), but 0.45 everywhere would
# over-blur ordinary footage. So the margin RAMPS with the face's share of
# the frame: the user's own expand up to 15% of frame height/width, rising
# linearly to CLOSEUP_EXPAND at 30%+. It only ever ADDS cover (never below
# the user's setting) and leaves normal-sized faces exactly as before.
CLOSEUP_EXPAND = 0.45
CLOSEUP_SHARE = (0.15, 0.30)


def face_expand_for(base, bw, bh, frame_w, frame_h):
    """Expansion fraction for one face box (pure, unit-tested)."""
    share = max(bw / max(1.0, frame_w), bh / max(1.0, frame_h))
    lo, hi = CLOSEUP_SHARE
    t = min(1.0, max(0.0, (share - lo) / (hi - lo)))
    top = max(base, CLOSEUP_EXPAND)
    return base + (top - base) * t


class FaceDetector:
    """Face detector with three tiers:
    1. an optional user-installed ONNX model (--face-model / registry:
       CenterFace or SCRFD, auto-recognized by output signature) — higher
       recall on small/hard faces;
    2. YuNet DNN (auto-downloaded on first use, ~230 KB) — the zero-setup
       default;
    3. OpenCV's built-in Haar cascade as the last resort.
    Boxes are expanded 15% so hairline/chin aren't left identifiable at the
    blur edge. A model that fails to load falls back LOUDLY to YuNet —
    detection never silently disappears."""

    def __init__(self, cb=None, expand=0.15, thresh=0.6, model_path=None,
                 closeup_margin=True):
        self.expand = expand
        # closeup_margin=False keeps the flat `expand` on every face — for
        # MEASUREMENT code (the re-id benchmark's attacker/oracle), whose
        # crop geometry must not move when the redaction does
        self.closeup_margin = closeup_margin
        self.thresh = float(thresh)
        log = (cb.log if cb else print)
        self.yunet = None
        self.haar = None
        self.net = None          # OpenCV DNN backend
        self.ort = None          # onnxruntime backend (GPU on Intel/CUDA)
        self._fin = None
        self.arch = None
        path = model_path or os.environ.get("OPENSCRUB_FACE_MODEL")
        if path:
            if os.path.exists(path):
                try:
                    # Route the ONNX face model onto onnxruntime when THAT
                    # reaches a GPU here but OpenCV's DNN would not —
                    # OpenVINO on Intel iGPUs/Arc. The CUDA image already
                    # has the GPU through OpenCV (cuda_dnn_available), so it
                    # KEEPS the OpenCV path unchanged; CPU/Windows reach no
                    # GPU either way and also stay on OpenCV. The pure-Python
                    # decode below is identical for both backends.
                    #   A self-test guards it: some ONNX face exports (the
                    # Star-Clouds CenterFace) declare a FIXED input shape
                    # onnxruntime rejects but OpenCV DNN reshapes — those
                    # fall back to OpenCV DNN here rather than losing the
                    # model. So SCRFD GPU-accelerates on Intel; CenterFace
                    # keeps working (on the CPU path, exactly as before).
                    sess = net = None
                    if (path.lower().endswith(".onnx")
                            and not cuda_dnn_available()
                            and _ort_gpu_available()):
                        try:
                            s = _ort_session(path)
                            s.run(None, {s.get_inputs()[0].name:
                                         np.zeros((1, 3, 320, 320),
                                                  np.float32)})
                            sess, nouts = s, len(s.get_outputs())
                        except Exception as e:
                            log("      (face model runs on OpenCV DNN, not "
                                "onnxruntime: %s)" % str(e).splitlines()[0][:70])
                            sess = None
                    if sess is None:
                        net = _apply_cuda_dnn(cv2.dnn.readNet(path))
                        nouts = len(net.getUnconnectedOutLayersNames())
                    if nouts == 4:
                        self.arch = "centerface"
                    elif nouts in (6, 9):
                        self.arch = "scrfd"
                    else:
                        raise ValueError("unrecognized face-model output "
                                         "signature (%d outputs)" % nouts)
                    if sess is not None:
                        self.ort = sess
                        self._fin = sess.get_inputs()[0].name
                        backend = "onnxruntime/%s" % sess.get_providers()[0]
                    else:
                        self.net = net
                        backend = ("OpenCV DNN [GPU]" if cuda_dnn_available()
                                   else "OpenCV DNN")
                    log("      face detector: %s ONNX model (%s, %s) + "
                        "built-in YuNet (detections are UNIONED — an optional "
                        "model can only add faces, never lose the baseline's)"
                        % (self.arch, os.path.basename(path), backend))
                except Exception as e:
                    log(f"      face model failed to load ({e}) — "
                        "falling back to built-in YuNet")
            else:
                log(f"      face model not found: {path} — "
                    "falling back to built-in YuNet")
        model = os.path.join(_model_dir(), "face_detection_yunet_2023mar.onnx")
        if not os.path.exists(model) or os.path.getsize(model) < 10000:
            try:
                log("      downloading YuNet face model (~230 KB, one time)…")
                _fetch_model(YUNET_URL, model, sha256=YUNET_SHA256, log_fn=log)
            except Exception as e:
                log(f"      YuNet download failed ({e}) — using Haar cascade fallback")
        if (os.path.exists(model) and os.path.getsize(model) > 10000
                and hasattr(cv2, "FaceDetectorYN_create")):
            try:
                self.yunet = _make_yunet(model, (320, 320), self.thresh)
                self.size = None
                if self.net is None and self.ort is None:
                    log("      face detector: YuNet (DNN)"
                        + ("  [GPU]" if cuda_dnn_available() else ""))
                return
            except Exception as e:
                log(f"      YuNet init failed ({e}) — using Haar cascade fallback")
        self.haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        log("      face detector: Haar cascade (install note: YuNet is more accurate)")

    def find(self, frame, detect_scale=1.0):
        """-> [(x1, y1, x2, y2, conf)] expanded by face_expand_for (15% by
        default, more for close-ups). detect_scale<1.0
        runs detection on a downscaled copy for speed, mapping boxes back to
        full resolution (output quality is unaffected)."""
        h, w = frame.shape[:2]
        s = detect_scale if 0.2 <= detect_scale < 1.0 else 1.0
        dframe = (cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))))
                  if s < 1.0 else frame)
        dh, dw = dframe.shape[:2]
        # EDGE ASSIST: mirror-pad before detecting. A face clipped by the
        # frame border shows the detector half a face, and every backend
        # scores that below threshold — a real subject half out of the
        # right edge went completely undetected on benchmark footage while
        # 20 interior faces were found. Reflection completes the clipped
        # half with its own mirror image, which detectors score like a
        # normal (symmetric) face sitting across the border. Boxes are
        # mapped back below; anything living mostly in the pad is a mirror
        # phantom of an interior face (which the normal pass already
        # covers) and is dropped.
        pad = self._edge_pad(dw, dh)
        dframe = cv2.copyMakeBorder(dframe, pad, pad, pad, pad,
                                    cv2.BORDER_REFLECT_101)
        pdh, pdw = dframe.shape[:2]
        raw = []
        if self.net is not None or self.ort is not None:
            raw += (self._find_centerface(dframe) if self.arch == "centerface"
                    else self._find_scrfd(dframe))
        if self.yunet is not None:
            if self.size != (pdw, pdh):
                self.yunet.setInputSize((pdw, pdh))
                self.size = (pdw, pdh)
            _, faces = self.yunet.detect(dframe)
            for f in (faces if faces is not None else []):
                x, y, fw, fh, conf = f[0], f[1], f[2], f[3], float(f[-1])
                raw.append([x, y, x + fw, y + fh, conf])
        if (raw or self.net is not None or self.ort is not None
                or self.yunet is not None):
            boxes = _nms_boxes(raw)
        else:
            boxes = []
            gray = cv2.cvtColor(dframe, cv2.COLOR_BGR2GRAY)
            for (x, y, fw, fh) in self.haar.detectMultiScale(gray, 1.1, 5,
                                                             minSize=(36, 36)):
                if 0.8 >= self.thresh:   # Haar has no score; gate by threshold
                    boxes.append((x, y, x + fw, y + fh, 0.8))
        out = []
        for x1, y1, x2, y2, conf in boxes:
            x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 - pad, y2 - pad
            bw, bh = x2 - x1, y2 - y1
            ix = max(0.0, min(x2, dw) - max(x1, 0))
            iy = max(0.0, min(y2, dh) - max(y1, 0))
            if bw <= 0 or bh <= 0 or ix * iy < 0.25 * bw * bh:
                continue                 # mirror phantom, mostly in the pad
            out.append((max(0, x1) / s, max(0, y1) / s,
                        min(dw, x2) / s, min(dh, y2) / s, conf))
        expanded = []
        for x1, y1, x2, y2, conf in out:
            e = (face_expand_for(self.expand, x2 - x1, y2 - y1, w, h)
                 if self.closeup_margin else self.expand)
            ex, ey = (x2 - x1) * e, (y2 - y1) * e
            expanded.append((max(0, x1 - ex), max(0, y1 - ey),
                             min(w, x2 + ex), min(h, y2 + ey), conf))
        return expanded

    @staticmethod
    def _edge_pad(dw, dh):
        """Mirror-pad width for edge-clipped faces: covers faces up to
        ~2x the pad in size whose visible sliver is narrower than the pad."""
        return max(48, int(0.08 * max(dw, dh)))

    def _forward(self, blob):
        """Run the optional ONNX face model and return its output arrays as
        a list — through onnxruntime (GPU where available: OpenVINO on
        Intel, CUDA on NVIDIA) or OpenCV DNN. The decode is identical for
        both; only the inference engine differs."""
        if self.ort is not None:
            return self.ort.run(None, {self._fin: blob})
        self.net.setInput(blob)
        return self.net.forward(self.net.getUnconnectedOutLayersNames())

    def _find_centerface(self, frame):
        """CenterFace decode: heatmap + exp(scale)*4 + offset on a stride-4
        grid, input padded up to a multiple of 32 (validated against the
        reference implementation on a known face)."""
        h, w = frame.shape[:2]
        iw, ih = (w + 31) // 32 * 32, (h + 31) // 32 * 32
        blob = cv2.dnn.blobFromImage(frame, 1.0, (iw, ih), (0, 0, 0),
                                     swapRB=True, crop=False)
        hm, scale, off, _lms = self._forward(blob)
        heat = hm[0, 0]
        ys, xs = np.where(heat > self.thresh)
        sx, sy = w / iw, h / ih
        boxes = []
        for y, x in zip(ys, xs):
            s0 = float(np.exp(scale[0, 0, y, x])) * 4
            s1 = float(np.exp(scale[0, 1, y, x])) * 4
            o0 = float(off[0, 0, y, x])
            o1 = float(off[0, 1, y, x])
            x1 = max(0.0, (x + o1 + 0.5) * 4 - s1 / 2)
            y1 = max(0.0, (y + o0 + 0.5) * 4 - s0 / 2)
            boxes.append([x1 * sx, y1 * sy,
                          min(iw, x1 + s1) * sx, min(ih, y1 + s0) * sy,
                          float(heat[y, x])])
        return _nms_boxes(boxes)

    def _find_scrfd(self, frame):
        """SCRFD decode: per-stride (8/16/32) score + bbox-distance heads,
        2 anchors per cell; outputs are grouped by row count so the export's
        output ordering doesn't matter (validated against det_10g).

        Input is LETTERBOXED (aspect preserved, padded to 32-multiples) up
        to 1280 on the long side — the original fixed 640x640 squeeze
        distorted faces and shrank 1080p frames 3x, making the "best" model
        detect fewer faces than the built-in YuNet."""
        h, w = frame.shape[:2]
        S = min(1280, max(640, (max(h, w) + 31) // 32 * 32))
        scale = min(S / w, S / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        iw, ih = (nw + 31) // 32 * 32, (nh + 31) // 32 * 32
        canvas = np.zeros((ih, iw, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(frame, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (iw, ih),
                                     (127.5, 127.5, 127.5),
                                     swapRB=True, crop=False)
        outs = self._forward(blob)
        groups = {}
        for o in outs:
            o = o.reshape(o.shape[-2], o.shape[-1]) if o.ndim == 3 else o
            groups.setdefault(o.shape[0], {})[o.shape[1]] = o
        boxes = []
        for n, g in groups.items():
            if 1 not in g or 4 not in g:
                continue
            stride = int(round((2 * iw * ih / n) ** 0.5))
            cols = iw // stride
            scores = g[1][:, 0]
            bb = g[4]
            for i in np.where(scores > self.thresh)[0]:
                cell = i // 2                       # 2 anchors per cell
                cx = (cell % cols) * stride
                cy = (cell // cols) * stride
                boxes.append([(cx - bb[i, 0] * stride) / scale,
                              (cy - bb[i, 1] * stride) / scale,
                              (cx + bb[i, 2] * stride) / scale,
                              (cy + bb[i, 3] * stride) / scale,
                              float(scores[i])])
        return _nms_boxes(boxes)


# ----------------------------------------------------------------------------
# Config profiles, ignore regions, provenance
# ----------------------------------------------------------------------------

def apply_config(args, parser):
    """Overlay a YAML config profile onto parsed args. CLI flags win: a
    config value only applies where the CLI value equals the parser default."""
    if not getattr(args, "config", None):
        return args
    import yaml
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    defaults = vars(parser.parse_args([args.video or "x"]))
    for key, val in cfg.items():
        dest = key.replace("-", "_")
        if dest == "ignore_regions":
            args.ignore_regions = [tuple(map(float, r)) for r in (val or [])]
            continue
        if dest == "zones":
            args.zones_data = {c: [tuple(float(v) for v in r) for r in rs]
                               for c, rs in (val or {}).items() if rs}
            continue
        if not hasattr(args, dest):
            raise RuntimeError(f"unknown config key in {args.config}: {key}")
        if getattr(args, dest) == defaults.get(dest):
            setattr(args, dest, val)
    return args


def load_zones(path):
    """Zones file: {"name": [[x1,y1,x2,y2], ...], "dob": [...]} with
    NORMALIZED 0-1 coordinates (resolution-independent). A category with no
    zones (or absent) is unrestricted — full frame."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {cat: [tuple(float(v) for v in r) for r in rects]
            for cat, rects in data.items() if rects}


def zones_to_pixels(zones, w, h):
    return {cat: [(r[0] * w, r[1] * h, r[2] * w, r[3] * h) for r in rects]
            for cat, rects in zones.items()}


def in_any_zone(screen_box, rects):
    cx = (screen_box[0] + screen_box[2]) / 2
    cy = (screen_box[1] + screen_box[3]) / 2
    return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in rects)


def in_ignore_region(screen_box, regions):
    cx = (screen_box[0] + screen_box[2]) / 2
    cy = (screen_box[1] + screen_box[3]) / 2
    return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regions)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _settings_dict(args):
    skip = {"video", "output", "report", "from_report", "batch", "config"}
    out = {k: v for k, v in vars(args).items()
           if k not in skip and isinstance(v, (str, int, float, bool, list,
                                               tuple, type(None)))}
    mm = getattr(args, "mode_map", None)
    if isinstance(mm, dict) and mm:
        out["mode_map"] = ",".join(f"{k}={v}" for k, v in sorted(mm.items()))
    return out


# Spoken-address tail: "<City> <State> 12345". Speech drops the written
# form's comma and usually uses the FULL state name ("Little Rock
# Arkansas 72211"), which RE_CITYSTATEZIP — built for on-screen text —
# cannot match (it requires "City, AR 72211"). A state name/abbreviation
# followed by a ZIP is a strong, low-false-positive signal on its own,
# and these are review suggestions, so over-suggesting beats missing.
_STATE_NAMES = (
    r"alabama|alaska|arizona|arkansas|california|colorado|connecticut|"
    r"delaware|florida|georgia|hawaii|idaho|illinois|indiana|iowa|kansas|"
    r"kentucky|louisiana|maine|maryland|massachusetts|michigan|minnesota|"
    r"mississippi|missouri|montana|nebraska|nevada|new\s+hampshire|"
    r"new\s+jersey|new\s+mexico|new\s+york|north\s+carolina|north\s+dakota|"
    r"ohio|oklahoma|oregon|pennsylvania|rhode\s+island|south\s+carolina|"
    r"south\s+dakota|tennessee|texas|utah|vermont|virginia|washington|"
    r"west\s+virginia|wisconsin|wyoming")
# ZIP tolerant of ASR number formatting: whisper renders "72211" as
# "72,211" (thousands comma) on some builds, and occasionally as spaced/
# hyphenated digits ("7 2 2 1 1"). Anchored right after a state name, the
# tolerance cannot false-positive on ordinary prose.
_ZIP_ASR = r"(?:\d{5}|\d{2},\d{3}|\d(?:[ \-]\d){4})(?:-\d{4})?"
RE_SPOKEN_STATEZIP = re.compile(
    r"(?i)\b(?:[A-Za-z.'\-]+\s+){0,3}(?:" + _STATE_NAMES +
    r"|AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|"
    r"MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|"
    r"VA|WA|WV|WI|WY)[,\s]+" + _ZIP_ASR + r"\b")

# Street line with a SPOKEN house number: whisper sometimes writes "one
# thirteen Main Street" instead of "113 Main Street" — RE_STREET's \d head
# can never match that. Number words (1-6 of them) replace the digit head;
# the same street-suffix requirement keeps false positives low.
_NUMWORDS = (r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|"
             r"eleven|twelve|thir(?:teen|ty)|four(?:teen|ty)|fif(?:teen|ty)|"
             r"six(?:teen|ty)|seven(?:teen|ty)|eigh(?:teen|ty)|"
             r"nine(?:teen|ty)|twenty|hundred|thousand)")
RE_SPOKEN_STREET = re.compile(r"""(?ix)
    \b(?:\d{1,6}|""" + _NUMWORDS + r"""(?:[\s\-]+""" + _NUMWORDS + r"""){0,5})\s+
    (?:[NSEW]\.?\s+|(?:north|south|east|west)\s+)?
    [A-Za-z0-9.'\-]+(?:\s+[A-Za-z0-9.'\-]+){0,4}?\s+
    (?:st|street|ave|avenue|blvd|boulevard|rd|road|dr|drive|ln|lane|ct|court|
       cir|circle|way|pl|place|ter|terrace|pkwy|parkway|hwy|highway|trl|trail|
       loop|pike|row|run|path|crossing|xing|square|sq)\.?
    (?:\s+(?:apt|apartment|suite|ste|unit|bldg|building|fl|floor|rm|room)\.?\s*
       \#?\s*\w+)?
    \b""")

_SPEECH_CHECKS = (
    ("ssn", lambda s: RE_SSN.search(s)),
    ("phone", lambda s: RE_PHONE.search(s)),
    ("email", lambda s: RE_EMAIL.search(s)),
    ("card", lambda s: (m := RE_CARD.search(s))
        and _luhn_ok(re.sub(r"\D", "", m.group()))),
    ("dob", lambda s: RE_DATE.search(s)),
    ("ipaddr", lambda s: RE_IP.search(s)),
    ("bank", lambda s: (m := RE_IBAN.search(s)) and _iban_ok(m.group())),
    ("crypto", lambda s: RE_ETH.search(s) or RE_BECH32.search(s)),
    # address was MISSING here entirely — an address-only spoken-PII job
    # could never suggest anything (a real user hit exactly that).
    # RE_SPOKEN_STREET covers the street line (digit AND word-number house
    # numbers); the other two cover the city/state/ZIP tail in written and
    # spoken forms.
    ("address", lambda s: RE_SPOKEN_STREET.search(s)
        or RE_CITYSTATEZIP.search(s) or RE_SPOKEN_STATEZIP.search(s)),
)


def _speech_suggestions(words, cats, nlp=None, custom_res=(), phrases=()):
    """Pure (unit-tested): whisper word stream [(start, end, token)] ->
    spoken-PII suggestions [{t0, t1, category, text}]. The transcript is
    scanned with the SAME battle-tested patterns the visual text engine
    uses, restricted to the job's selected categories; matches map back
    to word timestamps with a ±0.35s pad, and adjacent same-category
    matches merge. Suggestions only — the human decides in review."""
    if not words:
        return []
    text = ""
    idx = []                       # char -> word index
    for i, (_, _, tok) in enumerate(words):
        tok = normalize_ocr_text(tok)   # transcripts carry en dashes too
        idx.extend([i] * len(tok))
        text += tok
    out = []

    def add(a, b, cat, snip):
        # ±0.5s pad: whisper word timestamps drift by hundreds of ms
        # across builds/quantizations, and a 0.35s pad let the first
        # digit of a spoken house number escape a mute on a real clip.
        wi = idx[max(0, min(a, len(idx) - 1))]
        wj = idx[max(0, min(b - 1, len(idx) - 1))]
        out.append({"t0": round(max(0.0, words[wi][0] - 0.5), 2),
                    "t1": round(words[wj][1] + 0.5, 2),
                    "category": cat, "text": snip.strip()[:80]})

    # regex windows: scan a sliding join so matches can span tokens
    for cat, check in _SPEECH_CHECKS:
        if cat not in cats:
            continue
        pos = 0
        while pos < len(text):
            m = check(text[pos:])
            if not m:
                break
            s, e = pos + m.start(), pos + m.end()
            add(s, e, cat, text[s:e])
            pos = e
    for cid, cre in custom_res:
        if cid not in cats:
            continue
        pos = 0
        while pos < len(text):
            m = cre.search(text[pos:])
            if not m:
                break
            s, e = pos + m.start(), pos + m.end()
            add(s, e, cid, text[s:e])
            pos = e
    if "phrase" in cats and phrases:
        # specific text the user typed, spoken aloud — same forgiving
        # matcher as the on-screen pass (whisper splits/joins words and
        # adds punctuation just like OCR does)
        for wi, wj in phrase_spans([w[2] for w in words], phrases):
            out.append({"t0": round(max(0.0, words[wi][0] - 0.5), 2),
                        "t1": round(words[wj][1] + 0.5, 2),
                        "category": "phrase",
                        "text": "".join(w[2] for w in words[wi:wj + 1]
                                        ).strip()[:80]})
    if "name" in cats and nlp is not None:
        try:
            for ent in nlp(text).ents:
                if ent.label_ == "PERSON":
                    add(ent.start_char, ent.end_char, "name", ent.text)
        except Exception:
            pass
    # merge same-category spans that touch (within 0.6s). Addresses get a
    # wider gap: people naturally pause between the street line and the
    # city/state/ZIP ("113 Main Street … [1.5s] … Springfield Illinois
    # 62704"), and two disjoint suggestions for one spoken address invite
    # a half-redaction.
    out.sort(key=lambda s: (s["category"], s["t0"]))
    merged = []
    for s in out:
        p = merged[-1] if merged else None
        gap = 2.0 if s["category"] == "address" else 0.6
        if (p and p["category"] == s["category"]
                and s["t0"] - p["t1"] <= gap):
            p["t1"] = max(p["t1"], s["t1"])
            if s["text"] not in p["text"]:
                p["text"] = (p["text"] + " … " + s["text"])[:120]
        else:
            merged.append(dict(s))
    merged.sort(key=lambda s: s["t0"])
    return merged


def transcribe_audio_pii(video, cats, cb, model_size="base", nlp=None,
                         custom_res=(), phrases=()):
    """Fully LOCAL speech-to-PII: extract the audio, transcribe with
    faster-whisper (word timestamps, VAD), and run the text engine's
    patterns over the transcript. Spoken names, numbers and addresses
    leak PII no matter how good the visual blur is. Returns
    (suggestions, transcript) where transcript is [[t0, t1, word], ...]
    — the review UI shows it with matched spans highlighted so a human
    can SEE what was heard and mute anything the patterns missed
    (ASR output varies; the transcript view is the fail-closed check).
    ([], []) with a loud note when faster-whisper is not installed or
    the file has no audio. Nothing leaves the machine."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        cb.log("      spoken-PII: faster-whisper is not installed — "
               "`pip install faster-whisper` enables local speech "
               "transcription (the Docker images include it)")
        return [], []
    if not probe_has_audio(video):
        cb.log("      spoken-PII: no audio track — skipped")
        return [], []
    # transcribe the first DECODABLE track explicitly: left to itself
    # ffmpeg picks the "best" stream, which on an iPhone spatial-audio
    # recording can be the undecodable APAC track
    usable = usable_audio_tracks(video)
    if not usable:
        cb.log("      spoken-PII: no decodable audio track — skipped")
        return [], []
    wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        p = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", video,
             "-map", f"0:a:{usable[0]}",
             "-vn", "-ac", "1", "-ar", "16000", wav],
            capture_output=True, text=True)
        if p.returncode != 0:
            cb.log("      spoken-PII: audio extraction failed — skipped")
            return [], []
        cb.log(f"      spoken-PII: transcribing locally (whisper "
               f"{model_size}, CPU)…")
        model = WhisperModel(
            model_size, device="cpu", compute_type="int8",
            download_root=os.path.join(_model_dir(), "whisper"))
        segments, _info = model.transcribe(
            wav, word_timestamps=True, vad_filter=True)
        words = []
        for seg in segments:
            for wd in (seg.words or []):
                words.append((float(wd.start), float(wd.end), wd.word))
        sugg = _speech_suggestions(words, cats, nlp=nlp,
                                   custom_res=custom_res, phrases=phrases)
        cb.log("      spoken-PII: %d word(s) transcribed, %d suggested "
               "span(s)" % (len(words), len(sugg)))
        for s in sugg[:12]:
            cb.log("        %.1f-%.1fs  %-8s  %s"
                   % (s["t0"], s["t1"], s["category"], s["text"]))
        return sugg, [[round(t0, 2), round(t1, 2), tok]
                      for t0, t1, tok in words]
    except Exception as e:
        cb.log(f"      spoken-PII: transcription failed ({e}) — skipped")
        return [], []
    finally:
        try:
            os.remove(wav)
        except OSError:
            pass


def write_report(path, args, state, output_path=None):
    prov = {
        "tool": "openscrub", "version": VERSION,
        "timestamp": datetime.datetime.now().astimezone().isoformat(),
        "input": os.path.abspath(args.video),
        "input_sha256": state.get("input_sha256"),
        "original_input": (os.path.abspath(args.original_video)
                           if getattr(args, "original_video", None) else None),
        "vfr_normalized": bool(getattr(args, "original_video", None)),
        "hdr_tonemapped": bool(getattr(args, "hdr_tonemapped", False)),
        "hdr_output": bool(getattr(args, "hdr_source", None)),
        "metadata_stripped": True,   # renders pass -map_metadata -1
        "zones": getattr(args, "zones_data", None),
        "windows": getattr(args, "windows_data", None),
        "settings": _settings_dict(args),
    }
    if output_path and os.path.exists(output_path):
        prov["output"] = os.path.abspath(output_path)
        prov["output_sha256"] = sha256_file(output_path)
    doc = {
        "provenance": prov,
        "render_state": {
            "fps": state["fps"],
            "cum": [[round(x, 1), round(y, 1)] for x, y in state["cum"]],
            "bands": [[round(x, 1), round(y, 1)] for x, y in state["bands"]],
        },
        "detections": ([dict(asdict(d), enabled=True)
                        for d in state["detections"]]
                       + [dict(asdict(d), enabled=False, zone_dropped=True)
                          for d in state.get("zdropped", [])]),
    }
    if state.get("report_rows") is not None:
        # render from a reviewed report (issue #27): write the review's rows
        # back VERBATIM — Blur/Keep flags, box/time edits, zone-dropped rows
        # and row order (the review UI addresses rows by index). Rebuilding
        # them from the enabled-only render set deleted every "Keep"
        # decision the moment a render finished.
        doc["detections"] = state["report_rows"]
    # additive field: audio redaction spans survive report round-trips (the
    # web review stores them here; the render-end rewrite must not drop them)
    aspans = getattr(args, "audio_spans", None)
    if aspans:
        doc["audio_redactions"] = [
            {"t0": a, "t1": b, "mode": m} for a, b, m in aspans]
    if state.get("audio_suggestions"):
        doc["audio_suggestions"] = state["audio_suggestions"]
    if state.get("audio_transcript"):
        doc["audio_transcript"] = state["audio_transcript"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def load_report(path):
    """-> (detections, render_state, provenance). Accepts v3 plain-list
    reports (no render_state) and v4 dict reports; disabled detections are
    dropped."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, list):
        rows, state, prov = doc, None, {}
    else:
        rows, state, prov = doc.get("detections", []), doc.get("render_state"), \
            doc.get("provenance", {})
    dets = []
    for r in rows:
        if not r.get("enabled", True):
            continue
        dets.append(Detection(
            t_start=float(r["t_start"]), t_end=float(r["t_end"]),
            cbox=tuple(r["cbox"]), category=r["category"], text=r["text"],
            confidence=float(r.get("confidence", 1.0)),
            aoff=tuple(r.get("aoff", (0.0, 0.0))),
            last_seen=float(r.get("last_seen", r["t_start"])),
            # dense/track must survive the round trip: rendering rewrites the
            # report from rehydrated detections, and losing track ids here
            # exploded the re-opened review into one card per frame sample
            dense=bool(r.get("dense", False)),
            track=int(r.get("track", -1)),
            person=int(r.get("person", -1)),
            poly=tuple(r.get("poly") or ()),
            card=int(r.get("card", -1)), group=str(r.get("group") or "")))
    return dets, state, prov


# ----------------------------------------------------------------------------
# Variable frame rate (VFR) handling
# ----------------------------------------------------------------------------

def _probe_duration(path):
    """Video duration in seconds via ffprobe (0.0 if unavailable). The
    authoritative length for resolving fraction-based windows/trim."""
    if not shutil.which("ffprobe"):
        return 0.0
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out) if out else 0.0
    except Exception:
        return 0.0


def probe_vfr(path):
    """-> (is_vfr, avg_fps). Screen recorders (OBS, Game Bar) often produce
    VFR video; the pipeline's frame->time mapping assumes CFR, so VFR input
    causes blur-timing drift and audio desync unless normalized first."""
    if not shutil.which("ffprobe"):
        return False, None
    rc, out, _ = 0, "", ""
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries",
                            "stream=r_frame_rate,avg_frame_rate",
                            "-of", "json", path],
                           capture_output=True, text=True, timeout=30)
        rc, out = p.returncode, p.stdout
    except Exception:
        return False, None
    if rc != 0 or not out:
        return False, None
    try:
        st = json.loads(out)["streams"][0]
        def frac(s):
            a, _, b = s.partition("/")
            return float(a) / float(b or 1) if float(b or 1) else 0.0
        r, avg = frac(st.get("r_frame_rate", "0/1")), frac(st.get("avg_frame_rate", "0/1"))
    except Exception:
        return False, None
    if r <= 0 or avg <= 0:
        return False, avg or None
    return abs(r - avg) / max(r, avg) > 0.005, avg


def probe_hdr(path):
    """-> (is_hdr, desc). HDR when the first video stream signals a PQ or
    HLG transfer function, or BT.2020 primaries on a 10-bit format (what
    iPhone HDR / Dolby Vision clips carry after demux)."""
    if not shutil.which("ffprobe"):
        return False, None
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries",
                            "stream=color_transfer,color_primaries,pix_fmt",
                            "-of", "json", path],
                           capture_output=True, text=True, timeout=30)
        if p.returncode != 0 or not p.stdout:
            return False, None
        st = json.loads(p.stdout)["streams"][0]
    except Exception:
        return False, None
    trc = (st.get("color_transfer") or "").lower()
    prim = (st.get("color_primaries") or "").lower()
    if trc == "smpte2084":
        return True, "HDR10/PQ"
    if trc == "arib-std-b67":
        return True, "HLG"
    if prim == "bt2020" and "10" in (st.get("pix_fmt") or ""):
        return True, "BT.2020 10-bit"
    return False, None


_FILTER_CACHE = {}


def _ffmpeg_has(filter_name):
    if filter_name not in _FILTER_CACHE:
        try:
            p = subprocess.run(["ffmpeg", "-hide_banner", "-filters"],
                               capture_output=True, text=True, timeout=30)
            _FILTER_CACHE[filter_name] = f" {filter_name} " in p.stdout
        except Exception:
            _FILTER_CACHE[filter_name] = False
    return _FILTER_CACHE[filter_name]


# proper PQ/HLG -> BT.709 tone mapping (linearize, gamut-map, hable curve),
# instead of the flat washed-out colors a naive 8-bit decode produces
_TONEMAP_VF = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
               "tonemap=tonemap=hable:desat=0,"
               "zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


def _count_video_frames(path):
    """Exact decoded frame count (full decode via ffprobe), or None."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-count_frames",
             "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames",
             "-of", "csv=p=0", path],
            capture_output=True, text=True).stdout.strip()
        return int(out.split(",")[0]) if out else None
    except Exception:
        return None


def _scan_copy_matches(ref, copy, tol=2):
    """(ok, n_ref, n_copy) — a 1:1 (non-resampling) scan copy must carry
    exactly the source's frames: the scan reads it by frame INDEX, so a
    single dropped or duplicated frame silently shifts every detection
    made after it onto the wrong output frames (misplaced blur — seen on
    a real GPU box whose NVENC copy desynced). Counting requires a full
    decode of both files; that cost is nothing next to the scan itself
    and it is the only check that catches the failure."""
    n_ref, n_cp = _count_video_frames(ref), _count_video_frames(copy)
    if n_ref is None or n_cp is None:
        return True, n_ref, n_cp        # can't measure — don't block
    return abs(n_ref - n_cp) <= tol, n_ref, n_cp


def normalize_vfr(args, cb):
    """Intake normalization: VFR input is transcoded to CFR (frame->time
    mapping assumes CFR); HDR input additionally gets a tone-mapped SDR
    BT.709 copy for SCANNING (detectors are 8-bit, and naive decode washes
    colors out). When the output should stay HDR (--hdr-output match, the
    default), a 10-bit CFR HDR source is kept for the render and
    args.hdr_source/hdr_encoder/hdr_tags are set. Reuses NVENC when
    available. No-op for CFR SDR input."""
    if getattr(args, "no_vfr_fix", False) or getattr(args, "vfr", "auto") == "ignore":
        return
    is_vfr, avg = probe_vfr(args.video)
    is_hdr, hdesc = probe_hdr(args.video)
    if is_hdr and not (_ffmpeg_has("zscale") and _ffmpeg_has("tonemap")):
        cb.log(f"      NOTE: input looks HDR ({hdesc}) but this ffmpeg build "
               "lacks the zscale/tonemap filters — processing without tone "
               "mapping; colors may look washed out in the output.")
        is_hdr = False
    if not is_vfr and not is_hdr:
        return
    target = int(round(avg)) if avg and 10 <= avg <= 120 else 30
    out_ref = args.output or os.path.splitext(args.video)[0] + "_redacted.mp4"
    base = os.path.join(os.path.dirname(os.path.abspath(out_ref)),
                        os.path.splitext(os.path.basename(args.video))[0])
    src0 = args.video

    def _cached(path):
        return (os.path.exists(path)
                and os.path.getmtime(path) > os.path.getmtime(src0))

    def _encode(inp, outp, cfr, tonemap, vargs, extra=None):
        tmargs = (["-vf", _TONEMAP_VF, "-color_primaries", "bt709",
                   "-color_trc", "bt709", "-colorspace", "bt709"]
                  if tonemap else [])
        attempts = ([["-fps_mode", "cfr", "-r", str(target)],
                     ["-vsync", "cfr", "-r", str(target)]] if cfr else [[]])
        stderr_tail = ""
        for cfrargs in attempts:
            # Popen + poll, NOT subprocess.run: these encodes (VFR->CFR
            # resample, HDR tonemap) run for MINUTES on 4K input, and a
            # blocking run() made the Cancel button dead for the whole
            # "preparing" stage — a real user clicked it ten times.
            # On cancel the partial output is DELETED so the mtime cache
            # can never adopt a truncated copy.
            p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error",
                                  "-i", inp, *cfrargs, *tmargs, *vargs,
                                  *(extra or []), "-c:a", "copy", outp],
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True)
            while True:
                try:
                    _, err = p.communicate(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if cb.cancelled():
                        p.terminate()
                        try:
                            p.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            p.kill()
                        try:
                            os.remove(outp)
                        except OSError:
                            pass
                        raise PipelineCancelled()
            if p.returncode == 0:
                return
            stderr_tail = (err or "").strip()[-300:]
        raise RuntimeError("input normalization failed: " + stderr_tail)

    codec = nvenc_available(getattr(args, "encoder", "auto"), cb)
    sdr_vargs = ((["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18"]
                  if codec == "h264_nvenc" else
                  ["-c:v", "h264_qsv", "-preset", "medium",
                   "-global_quality", "18"]
                  if codec == "h264_qsv" else
                  ["-c:v", "libx264", "-crf", "18", "-preset", "fast"])
                 + ["-pix_fmt", "yuv420p"])
    if is_vfr:
        cb.log(f"      input is VFR (avg {avg:.2f} fps) — normalizing to CFR "
               f"{target} fps first")

    if not is_hdr:
        fixed = base + ".cfr.mp4"
        if _cached(fixed):
            cb.log(f"      reusing existing {os.path.basename(fixed)}")
        else:
            _encode(src0, fixed, cfr=True, tonemap=False, vargs=sdr_vargs)
        args.original_video = src0
        args.hdr_tonemapped = False
        args.video = fixed
        return

    # ---- HDR input ----
    want_hdr = getattr(args, "hdr_output", "match") != "sdr"
    henc = hevc10_encoder(getattr(args, "encoder", "auto"), cb) if want_hdr \
        else None
    if want_hdr and henc is None:
        cb.log("      NOTE: no 10-bit HEVC encoder available (GPU NVENC/QSV or "
               "libx265) — HDR cannot be preserved; output will be "
               "tone-mapped SDR instead.")
        want_hdr = False

    # 1. the timeline the whole job runs on: CFR, still 10-bit HDR when the
    #    output should stay HDR (VFR HDR sources need this extra pass so the
    #    scan copy and the render source share exact frame times)
    hdr_src = src0
    if is_vfr:
        if want_hdr:
            hdr_src = base + ".cfr.hdr.mp4"
            if _cached(hdr_src):
                cb.log(f"      reusing existing {os.path.basename(hdr_src)}")
            else:
                hv = (["-c:v", "hevc_nvenc", "-preset", "p4", "-cq", "18",
                       "-profile:v", "main10", "-pix_fmt", "p010le"]
                      if henc == "hevc_nvenc" else
                      ["-c:v", "hevc_qsv", "-preset", "medium",
                       "-global_quality", "18", "-profile:v", "main10",
                       "-pix_fmt", "p010le"]
                      if henc == "hevc_qsv" else
                      ["-c:v", "libx265", "-crf", "18", "-preset",
                       "fast", "-pix_fmt", "yuv420p10le"])
                keep = [a for kv in color_tags(src0).items() for a in kv]
                _encode(src0, hdr_src, cfr=True, tonemap=False,
                        vargs=hv, extra=keep + ["-tag:v", "hvc1"])
        else:
            hdr_src = None   # no HDR render: single combined pass below

    # 2. tone-mapped SDR copy for scanning (and for the output when the
    #    user chose SDR / no 10-bit encoder exists)
    sdr = base + ".sdr.mp4"
    cb.log(f"      input is {hdesc} HDR — tone-mapping a copy to SDR "
           "(BT.709) for detection"
           + ("" if want_hdr else "; output will be SDR"))
    if _cached(sdr):
        cb.log(f"      reusing existing {os.path.basename(sdr)}")
    else:
        sdr_ref = hdr_src or src0
        sdr_cfr = is_vfr and hdr_src is None
        _encode(sdr_ref, sdr, cfr=sdr_cfr, tonemap=True, vargs=sdr_vargs)
        if not sdr_cfr:
            # fail closed: the scan trusts this copy's frame indexes as
            # timestamps. A GPU encode that drops or duplicates even a few
            # frames shifts every later detection onto the wrong output
            # frames — blur lands beside the subject with no error
            # anywhere. Verify the copy 1:1; redo on the CPU encoder if
            # it lies; refuse to scan if even that can't match.
            ok, n_ref, n_cp = _scan_copy_matches(sdr_ref, sdr)
            if not ok:
                cb.log(f"      NOTE: scan copy came out with {n_cp} frames "
                       f"but the source has {n_ref} — this encoder "
                       "desynced the timeline (detections would blur the "
                       "wrong moments). Re-encoding the copy with libx264 "
                       "(CPU).")
                try:
                    os.remove(sdr)      # never leave a lying copy for the
                except OSError:         # mtime cache to reuse
                    pass
                _encode(sdr_ref, sdr, cfr=False, tonemap=True,
                        vargs=["-c:v", "libx264", "-crf", "18",
                               "-preset", "fast", "-pix_fmt", "yuv420p"])
                ok, n_ref, n_cp = _scan_copy_matches(sdr_ref, sdr)
                if not ok:
                    try:
                        os.remove(sdr)
                    except OSError:
                        pass
                    raise RuntimeError(
                        "scan copy could not be created with a faithful "
                        f"timeline ({n_cp} vs {n_ref} frames) — refusing "
                        "to scan a desynced copy (blur would land at the "
                        "wrong times)")

    args.original_video = src0
    args.hdr_tonemapped = True
    args.video = sdr
    if want_hdr:
        args.hdr_source = hdr_src if hdr_src else src0
        args.hdr_encoder = henc
        args.hdr_tags = color_tags(args.hdr_source)
        cb.log(f"      HDR output: preserving {hdesc} — 10-bit HEVC "
               f"via {henc}")
        if henc == "libx265":
            cb.log("      NOTE: the GPU here can't encode 10-bit HEVC — "
                   "HDR will be processed on the CPU (libx265), which is "
                   "MUCH slower. Choose SDR output for full speed.")


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------

class _DefaultCategories(str):
    """Marks --categories as not given: the user took the default list."""


def build_parser():
    ap = argparse.ArgumentParser(description="Blur PII in videos and screen recordings (scroll-aware, no name list needed).")
    ap.add_argument("video", nargs="?", help="input video (omit only with --batch)")
    ap.add_argument("-o", "--output")
    ap.add_argument("--config", help="YAML config profile (CLI flags override it)")
    ap.add_argument("--allow-names", help="text file of provider/staff names to KEEP visible")
    ap.add_argument("--extra-names", help="text file of names to always blur")
    ap.add_argument("--engine", choices=["auto", "paddle", "onnx", "tesseract"],
                    default="auto")
    ap.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto",
                    help="PaddleOCR compute device (default: gpu if available)")
    ap.add_argument("--encoder", choices=["auto", "nvenc", "qsv", "x264"],
                    default="auto",
                    help="video encoder: auto = NVENC then QSV (GPU) if "
                         "available, else libx264 (CPU)")
    ap.add_argument("--no-ner", action="store_true", help="disable spaCy NER")
    ap.add_argument("--heuristic-names", choices=["auto", "on", "off"], default="auto",
                    help="capitalized-pair fallback: auto = on when NER unavailable")
    ap.add_argument("--sample-interval", type=float, default=0.5,
                    help="seconds between time-based OCR samples (default 0.5)")
    ap.add_argument("--scan-trigger", type=float, default=60,
                    help="also OCR after this many pixels of scroll (default 60)")
    ap.add_argument("--pad", "--blur-buffer", type=int, default=8, dest="pad",
                    help="blur buffer: pixels of blur beyond the tightly-"
                         "cropped word/face (default 8)")
    ap.add_argument("--no-vfr-fix", action="store_true",
                    help="skip automatic CFR normalization of VFR input")
    ap.add_argument("--out-quality", choices=["archival", "balanced", "share"],
                    default="archival",
                    help="output file quality/size: archival = visually "
                         "lossless (largest, the default), balanced = ~1/3 "
                         "the size, share = ~1/8 — still clean, sized for "
                         "messaging and upload")
    ap.add_argument("--codec", choices=["h264", "hevc"], default="h264",
                    help="video codec for the output: h264 (default, plays "
                         "everywhere) or hevc (H.265, smaller files). HDR "
                         "output always uses 10-bit HEVC regardless.")
    ap.add_argument("--hdr-output", choices=["match", "sdr"], default="match",
                    help="for HDR input: 'match' (default) keeps the output "
                         "HDR (10-bit HEVC, PQ/HLG preserved); 'sdr' "
                         "tone-maps the output to SDR BT.709. SDR input "
                         "always renders SDR — output matches the source.")
    ap.add_argument("--tile", choices=["auto", "on", "off"],
                    default="auto",
                    help="tiled detection for small objects on high-res "
                         "frames (auto: engages when the frame is >=2.6x "
                         "the model input)")
    ap.add_argument("--face-heads", action="store_true",
                    help="also cover TURNED heads: derive a head region "
                         "from every person detection (needs a person "
                         "model) and union it into the face category — "
                         "hair and head shape identify people too")
    ap.add_argument("--dense-faces", action="store_true",
                    help="run the face detector on EVERY frame (not just at "
                         "scan intervals) so fast-moving faces stay covered. "
                         "Restricted to face detection zones when zones are "
                         "set, which keeps it fast. Higher render time.")
    ap.add_argument("--dense-face-stride", type=int, default=1,
                    help="run the per-frame detectors (faces, plates, "
                         "person, QR, screens, all-text) on every Nth "
                         "frame; skipped frames are covered by "
                         "interpolating each track between samples. "
                         "1 = every frame (default). Prefer --scan-speed.")
    ap.add_argument("--scan-speed",
                    choices=["thorough", "balanced", "fast", "fastest"],
                    default="thorough",
                    help="speed/coverage preset. thorough (default) = "
                         "every frame, full resolution. balanced = every "
                         "2nd frame, gaps interpolated (~1.9x faster, "
                         "coverage ~unchanged). fast = every 3rd frame "
                         "(~2.6x; fast-moving faces and faces on screen "
                         "for under 3 frames can be missed). fastest = "
                         "every 3rd frame at half face-detection "
                         "resolution (~8x; misses many small/distant "
                         "faces — close-ups only). Never slower than "
                         "explicit --dense-face-stride/--detect-scale. "
                         "Always review the output.")
    ap.add_argument("--plate-model", default=None,
                    help="path to a YOLOv8 license-plate ONNX model. If omitted, "
                         "OpenScrub looks for models/plate_yolov8.onnx or the "
                         "$OPENSCRUB_PLATE_MODEL env var. Plate category is "
                         "inactive without a model.")
    ap.add_argument("--face-shape", choices=["ellipse", "rect"],
                    default="ellipse",
                    help="mask shape for face redaction: ellipse hugs the "
                         "face (no blurred background corners); rect is the "
                         "classic box. Text regions are always rectangular.")
    ap.add_argument("--face-model", default=None,
                    help="path to an optional face-detection ONNX model "
                         "(CenterFace or SCRFD, auto-recognized; see "
                         "face_models.json). Falls back to $OPENSCRUB_FACE_MODEL, "
                         "then to the built-in YuNet — face detection always "
                         "works without a model file.")
    ap.add_argument("--plate-threshold", type=float, default=0.35,
                    help="license-plate detector confidence cutoff (0-1). "
                         "Default 0.35.")
    ap.add_argument("--person-model", default=None,
                    help="path to a YOLO person-detection ONNX model (see "
                         "person_models.json). If omitted, OpenScrub looks "
                         "for models/person_yolov8.onnx or "
                         "$OPENSCRUB_PERSON_MODEL. The person (full-body "
                         "blur) category is inactive without a model.")
    ap.add_argument("--person-threshold", type=float,
                    default=PERSON_THRESH,
                    help="person/screen detector confidence cutoff (0-1). "
                         "Lower finds more people but risks false blurs. "
                         "Default 0.25.")
    ap.add_argument("--face-threshold", type=float, default=0.6,
                    help="face detector confidence cutoff (0-1). Lower catches "
                         "more faces but risks false positives; higher is "
                         "stricter. Default 0.6 (YuNet).")
    ap.add_argument("--draw-scores", action="store_true",
                    help="with --preview, draw each face's confidence score so "
                         "you can tune --face-threshold on your own footage")
    ap.add_argument("--detect-scale", type=float, default=1.0,
                    help="run FACE detection on a downscaled copy of each frame "
                         "for speed (0.2-1.0; e.g. 0.5 = half resolution). "
                         "Output quality is unaffected. Default 1.0 (off).")
    ap.add_argument("--face-expand", type=float, default=0.15,
                    help="expand detected face boxes by this fraction before "
                         "the blur buffer is applied (default 0.15). "
                         "Close-up faces get more automatically: the margin "
                         "ramps up to 0.45 as a face fills 15-30%% of the "
                         "frame (never below this value), so the neck and "
                         "collar under a close-up are covered too")
    ap.add_argument("--coverage", choices=["tight", "box", "concealed"],
                    default="tight",
                    help="person/tracked-object cover: tight = silhouette "
                         "(best looking), box = full detection box (hides "
                         "body shape), concealed = gliding oversized box "
                         "(witness-grade: also hides walking gait)")
    ap.add_argument("--mode", choices=["blur", "box", "mosaic",
                                       "inpaint"],
                    default="blur",
                    help="default redaction style: blur (reversible-ish), "
                         "box (solid black, irreversible), or mosaic "
                         "(pixelation — censored look, not recoverable)")
    ap.add_argument("--mode-map", default="",
                    help="per-category overrides, e.g. 'ssn=box,mrn=box' — "
                         "override style per category, e.g. 'ssn=box,face=mosaic'; a "
                         "risky while blurring the rest. Categories not listed "
                         "use --mode.")
    ap.add_argument("--mrn-regex", default="",
                    help="your own pattern for the 'mrn' ID-number category "
                         "(record/claim/account numbers — any identifier "
                         "format). EMPTY (the default) leaves the category "
                         "inactive: bring your own pattern, e.g. "
                         r"'\b\d{7}\b' or '%s'." % RE_MRN_DEFAULT)
    ap.add_argument("--scroll-track", choices=["auto", "on", "off"],
                    default="auto",
                    help="screen-scroll tracking + safety bands. 'auto' "
                         "(default) probes the footage: camera video "
                         "(continuous 2-axis motion) disables them — "
                         "detections stay screen-anchored and no unscanned-"
                         "strip bands are drawn. 'on'/'off' force it.")
    ap.add_argument("--adaptive", choices=["on", "off"], default="on",
                    help="self-tune scan pacing: stretch the sample "
                         "interval while the screen is static, tighten it "
                         "under heavy change, and scan sooner when "
                         "scrolling fast. 'off' uses the fixed values.")
    ap.add_argument("--phrase", action="append", default=[],
                    metavar="TEXT",
                    help="text to find and blur for the 'phrase' (specific "
                         "text) category, repeatable: --categories phrase "
                         "--phrase \"Acme Corp\". Case, spacing and "
                         "punctuation are ignored; 4+ characters also match "
                         "inside longer words")
    ap.add_argument("--phrases", metavar="FILE",
                    help="text file of phrases for the 'phrase' category, "
                         "one per line (same matching as --phrase)")
    ap.add_argument("--custom-regex", action="append", default=[],
                    metavar="ID=PATTERN",
                    help="user-defined regex category (repeatable), e.g. "
                         "--custom-regex claim=CLM-\\d+ . Matches are "
                         "detections in category ID: they appear in review, "
                         "reports, per-category modes, and detection zones "
                         "like any built-in category. Add ID to --categories "
                         "to enable it.")
    ap.add_argument("--bridge-gap", type=float, default=4.0,
                    help="max seconds to bridge blur across OCR misses when the "
                         "same PII reappears in the same region (default 4.0)")
    ap.add_argument("--no-memory", action="store_true",
                    help="disable PII text memory (recall of previously "
                         "confirmed strings)")
    ap.add_argument("--preview", action="store_true",
                    help="draw boxes (red=PII, orange=unscanned band) instead of blurring")
    ap.add_argument("--report", help="write JSON audit report with provenance "
                    "(contains PII text — protect it)")
    ap.add_argument("--detect-windows", default="",
                    help="scan ONLY these time ranges, e.g. '60-90,300-330' "
                         "— multiple detection windows; the video between "
                         "them is skipped entirely when possible. Empty = "
                         "whole video (minus --skip-start/--skip-end).")
    ap.add_argument("--detect-windows-frac", default="",
                    help="like --detect-windows but FRACTIONS of the video "
                         "duration (0-1), e.g. '0.25-0.4,0.8-0.9'. The web UI "
                         "sends these so the browser's reported length can "
                         "never desync from the server's measurement "
                         "(iPhone HEVC/VFR reported different durations). "
                         "Overrides --detect-windows when set.")
    ap.add_argument("--clip-frac", default="",
                    help="output trim as FRACTIONS of the duration: 'f0-f1' "
                         "(0-1). Overrides --clip-start/--clip-end. Same "
                         "duration-agnostic reason as --detect-windows-frac.")
    ap.add_argument("--mute-audio-tracks", default="",
                    help="audio tracks to remove from the output: comma "
                         "list of 1-based track numbers, or 'all'. "
                         "Multi-track sources (game + mic, camera + lav) "
                         "keep their other tracks. Numbers count every "
                         "track unless --audio-lane-count says otherwise.")
    ap.add_argument("--audio-lane-count", type=int, default=None,
                    help="how many audio lanes the web editor showed "
                         "(set by the web UI). Browsers list only playable "
                         "tracks, so --mute-audio-tracks numbers are "
                         "matched against all tracks or the decodable ones, "
                         "whichever this count fits; an ambiguous match "
                         "removes ALL audio (fail closed).")
    ap.add_argument("--clip-start", type=float, default=0.0,
                    help="output trim: drop everything before this second — "
                         "the redacted output starts here")
    ap.add_argument("--clip-end", type=float, default=0.0,
                    help="output trim: drop everything after this second "
                         "(0 = keep to the end)")
    ap.add_argument("--audio-pii", action="store_true",
                    help="transcribe the audio LOCALLY (faster-whisper) "
                         "and suggest mute spans for spoken PII in the "
                         "selected categories — suggestions appear in "
                         "review and the report; nothing leaves the "
                         "machine")
    ap.add_argument("--audio-pii-model", default="base",
                    help="whisper model size for --audio-pii "
                         "(tiny/base/small; larger = slower + better)")
    ap.add_argument("--audio-pii-apply", action="store_true",
                    help="apply the spoken-PII suggestions as MUTE spans "
                         "automatically instead of waiting for review")
    ap.add_argument("--audio-redact", default="",
                    help="time spans to silence in the OUTPUT's audio track, "
                         "e.g. '12.5-19.0,84-90'. Spoken names and numbers "
                         "leak PII too. See --audio-redact-mode.")
    ap.add_argument("--audio-redact-mode", choices=["mute", "bleep"],
                    default="mute",
                    help="mute = silence the spans; bleep = 1 kHz tone over "
                         "them (audible edit instead of a suspicious gap)")
    ap.add_argument("--from-report", help="skip scanning; re-render from an "
                    "(edited) audit report produced by --report")
    ap.add_argument("--batch", help="process every video in this folder; "
                    "files whose output already exists are skipped (resume)")
    ap.add_argument("--overwrite", action="store_true",
                    help="with --batch: reprocess even if output exists")
    ap.add_argument("--backtrack-window", type=float, default=2.5,
                    help="seconds of recent frames kept for onset "
                         "backtracking (RAM: ~1MB per frame at 1440p; "
                         "default 2.5)")
    ap.add_argument("--no-backtrack", action="store_true",
                    help="disable onset backtracking (finding the exact frame "
                         "where newly detected PII first appeared)")
    ap.add_argument("--skip-start", type=float, default=0.0,
                    help="don't detect anything during the first N seconds")
    ap.add_argument("--skip-end", type=float, default=0.0,
                    help="stop detecting N seconds before the end of the video")
    ap.add_argument("--zones", help="JSON file of per-category detection "
                    "zones (normalized 0-1 coords). Categories with zones "
                    "are ONLY detected inside them — detections outside are "
                    "dropped and counted as a warning. Categories without "
                    "zones remain full-frame.")
    ap.add_argument("--windows", help="JSON file describing per-time-window "
                    "detection scope from the unified editor: a list of "
                    "{\"t0\",\"t1\" (FRACTIONS 0-1 of duration), \"zones\": "
                    "{cat: [normrects]}}. Each window scans ONLY its time "
                    "range, and ONLY inside its own zones (a window with no "
                    "zones scans its whole frame). Supersedes --zones / "
                    "--detect-windows when present. The whole-clip default "
                    "is one window covering the video.")
    ap.add_argument("--ignore-region", action="append", default=[], metavar="X1,Y1,X2,Y2",
                    help="screen region to never blur (repeatable), e.g. taskbar clock")
    ap.add_argument("--ocr-upscale", choices=["auto", "on", "off"], default="auto",
                    help="re-OCR at 2x when text is small (default auto)")
    ap.add_argument("--paranoid", action="store_true",
                    help="maximum-recall preset: dense sampling, lenient "
                         "matching, forced upscale — more false positives, "
                         "clean them up in review")
    ap.add_argument("--vfr", choices=["auto", "ignore"], default="auto",
                    help="auto: detect variable frame rate and normalize to "
                         "CFR before processing (default); ignore: skip check")
    ap.add_argument("--categories", default=_DefaultCategories("name,dob,phone,ssn,email,address,card,apikey,ipaddr,plate,face,person,qrcode,screen"))
    return ap


# --scan-speed presets: (frame stride for EVERY per-frame detector, FACE
# detection resolution). Measured on a synthetic 1080p moving-face clip
# with exact ground truth (four face sizes, a fast mover, a 3-frame
# flash), scan time vs thorough / overall face-frame coverage:
#   thorough 1.0x 81% | balanced 1.9x 85% | fast 2.6x 84% (fast movers
#   92% vs 98%) | fastest 8.1x 72% (small faces 78% vs 87%).
# Stride gaps are interpolated by smooth_dense_tracks (the v1.0.86 fix —
# before it, stride 2 under-covered ~40% of moving-face frames), so
# balanced is near-free; fast can skip a face visible for fewer frames
# than the stride; fastest also halves face-detection resolution, which
# is what costs the small/distant faces. Presets only ever make a scan
# FASTER than the explicit flags: stride = max, scale = min.
SCAN_SPEEDS = {
    "thorough": (1, 1.0),
    "balanced": (2, 1.0),
    "fast": (3, 1.0),
    "fastest": (3, 0.5),
}


def _apply_scan_speed(args):
    stride, scale = SCAN_SPEEDS.get(getattr(args, "scan_speed", None)
                                    or "thorough", (1, 1.0))
    args.dense_face_stride = max(int(getattr(args, "dense_face_stride", 1)
                                     or 1), stride)
    args.detect_scale = min(float(getattr(args, "detect_scale", 1.0)
                                  or 1.0), scale)
    return args


def _prep_args(args, parser):
    args = apply_config(args, parser)
    args = _apply_scan_speed(args)
    regions = []
    for r in (args.ignore_region or []):
        if isinstance(r, str):
            regions.append(tuple(float(v) for v in r.split(",")))
        else:
            regions.append(tuple(r))
    args.ignore_regions = getattr(args, "ignore_regions", []) or regions
    mm = {}
    raw_mm = getattr(args, "mode_map", "") or ""
    if isinstance(raw_mm, dict):
        mm = {k: v for k, v in raw_mm.items() if v in ("blur", "box", "mosaic", "inpaint")}
    elif raw_mm:
        for pair in str(raw_mm).replace(";", ",").split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                k, v = k.strip().lower(), v.strip().lower()
                if v in ("blur", "box", "mosaic", "inpaint"):
                    mm[k] = v
    args.mode_map = mm
    args.zones_data = None
    if getattr(args, "zones", None):
        args.zones_data = load_zones(args.zones)
    args.windows_data = None
    if getattr(args, "windows", None):
        with open(args.windows, encoding="utf-8") as f:
            wd = json.load(f)
        # accept {"windows":[...], "ignore":[...]} or a bare list
        args.windows_data = wd.get("windows", wd) if isinstance(wd, dict) else wd
        if isinstance(wd, dict) and wd.get("ignore"):
            args.ignore_regions = list(args.ignore_regions or []) + [
                tuple(float(v) for v in r) for r in wd["ignore"]]
    if getattr(args, "paranoid", False):
        args.sample_interval = min(args.sample_interval, 0.25)
        args.scan_trigger = min(args.scan_trigger, 30)
        args.ocr_upscale = "on"
    return args


def backtrack_onset(det, buf, cx, cy, cur_small, scale=0.5,
                    ncc_min=0.6):
    """A detection first seen at scan time t may have APPEARED any time since
    the previous scan — up to a full sample interval of exposed PII. Walk
    backwards through the recent-frame buffer comparing the detection's
    region visually (no OCR needed: we know where it is and what it looks
    like) until it vanishes; return the earliest frame index where it is
    still present, or None if it wasn't present in any buffered frame."""
    x1 = int((det.cbox[0] + cx) * scale)
    y1 = int((det.cbox[1] + cy) * scale)
    x2 = int((det.cbox[2] + cx) * scale)
    y2 = int((det.cbox[3] + cy) * scale)
    h, w = cur_small.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 6 or y2 - y1 < 4:
        return None
    tmpl = cur_small[y1:y2, x1:x2]
    tstd = float(tmpl.std())
    if tstd < 4:
        return None                      # featureless: can't match reliably
    th, tw = tmpl.shape
    M = 8                                # local search margin (tolerates small
                                         # tracking error in buffered offsets)

    def present_at(small, ox_s, oy_s):
        bx1 = int((det.cbox[0]) * scale + ox_s) - M
        by1 = int((det.cbox[1]) * scale + oy_s) - M
        bx2 = bx1 + tw + 2 * M
        by2 = by1 + th + 2 * M
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(w, bx2), min(h, by2)
        if bx2 - bx1 < tw or by2 - by1 < th:
            return False
        region = small[by1:by2, bx1:bx2]
        if float(region.std()) < max(3.0, 0.30 * tstd):
            return False
        return float(cv2.matchTemplate(region, tmpl,
                                       cv2.TM_CCOEFF_NORMED).max()) >= ncc_min

    onset = None
    for fidx, fcx, fcy, small in reversed(buf):
        # two coordinate hypotheses per frame: the tracker's recorded offset,
        # and screen-static (offset at detection time). Page transitions feed
        # the tracker garbage offsets — content that never moved on screen
        # would otherwise be looked for in the wrong place and the walk would
        # stop, forfeiting the whole exposure window.
        if (present_at(small, fcx * scale, fcy * scale)
                or present_at(small, cx * scale, cy * scale)):
            onset = fidx
        else:
            break
    return onset


def reverse_pass(scans, memory, cats, namer, lenient=76):
    """After the scan, re-search every OCR'd word against remembered PII at
    a more lenient threshold. Catches near-misses (OCR misreads) of strings
    already confirmed elsewhere in the video; gating rules still apply so a
    one-off false positive can't spread."""
    from rapidfuzz import fuzz
    extra = []
    for t, cum, words in scans:
        for w, cbox, conf in _scan_words(words):
            n = PhiMemory.norm(w)
            if len(n) < 4 or n in STOPWORDS:
                continue
            if namer and namer._allowed(w):
                continue
            for k, cat in memory.items.items():
                if cat not in cats:
                    continue
                if memory._gated(k, cat) is None:
                    continue
                if k.isdigit() or n.isdigit():
                    hit = (k.isdigit() and n.isdigit() and len(k) == len(n)
                           and sum(a != b for a, b in zip(k, n)) <= 2)
                else:
                    hit = (abs(len(k) - len(n)) <= 2
                           and fuzz.ratio(k, n) >= lenient)
                if hit:
                    extra.append(Detection(t, t,
                                           tuple(int(v) for v in cbox),
                                           cat, w, round(float(conf), 3),
                                           tuple(cum)))
                    break
    return extra


def text_scan_stride(small, scan_small, step):
    """Self-tuning OCR cadence (frames between text scans). Heavy change
    tightens it (0.5x); a frame that has barely changed since the last
    scan stretches it (2x) — nothing new to read.

    BUT "barely changed" was judged by the WHOLE frame's mean difference,
    and a small piece of new text (an SSN popping up in a corner) moves a
    whole-frame mean by well under 1 gray level. The doubled interval then
    jumped right over text shown for under a second: a synthetic 0.8s SSN
    on a static screen was never scanned at all (fail-open). So before
    stretching, look for LOCAL change: 16x16-pixel cells (half-res frame)
    whose average moved >= 12 levels; two or more such cells mean
    something appeared — scan SOONER (0.5x). One cell alone is treated as
    a compression speck. Approach and finding credited to Tuomas Aho
    (tahv0, issue #22)."""
    diff = cv2.absdiff(small, scan_small)
    act = float(diff.mean())
    if act > 8.0:
        return max(2, step // 2)
    if act >= 1.0:
        return step
    cells = cv2.resize(diff, (max(1, diff.shape[1] // 16),
                              max(1, diff.shape[0] // 16)),
                       interpolation=cv2.INTER_AREA)
    if np.count_nonzero(cells >= 12) >= 2:
        return max(2, step // 2)
    return step * 2


def run_scan(args, cb=None):
    """Scan pass only: OCR + face detection + tracking. Returns a state dict
    consumed by run_render (and serialized into --report files)."""
    cb = cb or Callbacks()
    if not args.video or not os.path.exists(args.video):
        raise RuntimeError(f"input not found: {args.video}")
    # normalize attributes that may be absent when args come from an older
    # embedder (GUI/web) rather than _prep_args
    for attr, default in (("ignore_regions", []), ("config", None),
                          ("from_report", None), ("face_expand", 0.15),
                          ("no_vfr_fix", False)):
        if not hasattr(args, attr):
            setattr(args, attr, default)
    normalize_vfr(args, cb)
    cats = {c.strip() for c in args.categories.split(",")
            if c.strip() and c.strip() != "none"}
    # per-window categories (unified editor) extend the load set: a category
    # any window asks for must have its engines loaded, whatever --categories
    # says. Union only ever ADDS detection — fail closed.
    for _w in (getattr(args, "windows_data", None) or []):
        for _c in (_w.get("cats") or []):
            if _c and _c.strip():
                cats.add(_c.strip())
    if not cats:
        # manual-only job: no automatic detection at all. The scan still
        # runs (it produces the render_state/report the review needs) but
        # loads no engines; the user adds tracked objects / boxes in review.
        cb.log("      no detection categories selected — manual-only job: "
               "add tracked objects and boxes in review")
    # everything except the pixel detectors is text: it exists only to feed
    # OCR output into detect_phi. Load ONLY what the selected categories
    # actually need — a faces-only job must not pay for PaddleOCR (seconds
    # of startup + 2-3 GB of RAM) or spaCy.
    text_cats = cats - {"face", "plate", "person", "qrcode", "screen",
                        "anytext"}

    cb.log(f"[1/4] OCR engine   (openscrub v{VERSION})")
    if text_cats:
        ocr = make_ocr(args.engine, device=args.device)
        cb.log(f"      using {type(ocr).__name__}")
    else:
        ocr = None
        cb.log("      skipped — no text categories selected "
               f"({', '.join(sorted(cats))} only): detector-only scan")

    cb.log("[2/4] Detectors")
    if cuda_dnn_available():
        cb.log("      OpenCV DNN: CUDA (GPU-accelerated face detection "
               "+ identity grouping)")
    if "name" in cats:
        namer = NameDetector(allow_names=args.allow_names,
                             extra_names=args.extra_names,
                             use_ner=not args.no_ner,
                             heuristic=args.heuristic_names)
        modes = []
        if namer.nlp is not None:
            modes.append("spaCy NER")
        modes.append("label heuristic")
        if namer.heuristic:
            modes.append("capitalized-pair heuristic")
        cb.log(f"      names: {', '.join(modes)}"
               + (f" | allowlist: {len(namer.allow)} tokens" if namer.allow
                  else ""))
    else:
        namer = None
        cb.log("      names: skipped (name category not selected)")
    facer = (FaceDetector(cb, expand=args.face_expand,
                          thresh=getattr(args, "face_threshold", 0.6),
                          model_path=getattr(args, "face_model", None))
             if "face" in cats else None)
    plater = (PlateDetector(cb, model_path=getattr(args, "plate_model", None),
                            thresh=getattr(args, "plate_threshold", 0.35))
              if "plate" in cats else None)
    if plater is not None and getattr(args, "plate_threshold", 0.35) > 0.35:
        # raising the cutoff trades false plates (hands, labels, signs)
        # for missed ones — and a missed plate is never blurred. Say so.
        cb.log("      plate threshold %.2f (default 0.35): fewer false "
               "plates, but real plates the detector is less sure of are "
               "NOT blurred — check the output carefully"
               % args.plate_threshold)
    # Issue #18: a plate-only job on a fresh install ran with NO plate
    # model — the category was silently inert and the job "succeeded"
    # having looked for nothing. The recommended registry model is MIT
    # and sha256-pinned, so a missing plate model now self-heals exactly
    # like YuNet: fetched unattended on first use. (The Docker images
    # bake it in, so this normally fires only on pip/source installs.)
    # An explicitly chosen --plate-model is never substituted.
    if (plater is not None and not plater.available()
            and not getattr(args, "plate_model", None)
            and autofetch_plate_model(cb)):
        plater = PlateDetector(cb,
                               thresh=getattr(args, "plate_threshold", 0.35))
    need_person = ("person" in cats or "screen" in cats
                   or (getattr(args, "face_heads", False)
                       and "face" in cats))
    person_thr = getattr(args, "person_threshold", PERSON_THRESH)
    personer = (PersonDetector(cb,
                               model_path=getattr(args, "person_model", None),
                               thresh=person_thr) if need_person else None)
    # the recommended person model is Apache-2.0 and pinned, so it
    # self-heals like the plate model — but only when it was ASKED for: a
    # bare CLI run lists person/screen in its default categories, and must
    # not start blurring whole people because a download appeared
    if (personer is not None and not personer.available()
            and not getattr(args, "person_model", None)
            and (not isinstance(args.categories, _DefaultCategories)
                 or getattr(args, "face_heads", False))
            and autofetch_person_model(cb)):
        personer = PersonDetector(cb, thresh=person_thr)
    if personer is not None and person_thr > PERSON_THRESH:
        cb.log("      person threshold %.2f (default %.2f): fewer false "
               "blurs, but people and screens the detector is less sure of "
               "are NOT blurred — check the output carefully"
               % (person_thr, PERSON_THRESH))
    qrer = QRDetector(cb) if "qrcode" in cats else None
    texter = TextRegionDetector(cb) if "anytext" in cats else None
    detect_scale = float(getattr(args, "detect_scale", 1.0) or 1.0)
    if args.ignore_regions:
        cb.log(f"      ignore regions: {len(args.ignore_regions)}")

    # Empty --mrn-regex means the user brought no ID pattern: the category
    # is INACTIVE, and must be — re.compile("") matches every word, which
    # would blur everything. Log it loudly so nobody thinks IDs are covered.
    mrn_pat = getattr(args, "mrn_regex", "") or ""
    mrn_re = re.compile(mrn_pat) if mrn_pat.strip() else None
    if mrn_re is None and "mrn" in cats:
        cb.log("      mrn (ID numbers): no regex configured — category "
               "inactive. Set one in the Regex field (web) or --mrn-regex.")
    # user-defined categories: only those enabled in --categories run, and a
    # bad pattern fails the run loudly rather than silently detecting nothing
    custom_res = []
    for spec in getattr(args, "custom_regex", []) or []:
        cid, _, pat = spec.partition("=")
        cid = cid.strip().lower()
        if not cid or not pat:
            raise ValueError("--custom-regex needs ID=PATTERN, got %r" % spec)
        if cid in cats:
            custom_res.append((cid, re.compile(pat)))
    if custom_res:
        cb.log("      custom categories: "
               + ", ".join(c for c, _ in custom_res))
    # "specific text" — the user's own list of words/phrases to blur
    phrases = []
    if "phrase" in cats:
        phrases = load_phrases(getattr(args, "phrase", None) or (),
                               getattr(args, "phrases", None))
        if phrases:
            cb.log("      specific text: %d term(s) to find" % len(phrases))
        else:
            cb.log("      specific text: no text entered — category "
                   "inactive. Type the text to find (web) or pass "
                   "--phrase / --phrases.")

    # FAIL-CLOSED GUARD (issue #18): a selected category whose detector
    # has no model detects NOTHING. Say so LOUDLY per category — and when
    # EVERY selected category is in that state and no manual track boxes
    # exist, refuse the scan outright: a job that cannot possibly find
    # what it was asked for must not complete as if it had.
    inert = []
    if plater is not None and not plater.available():
        inert.append("plate")
    if personer is not None and not personer.available():
        inert += [c for c in ("person", "screen") if c in cats]
    if "mrn" in cats and mrn_re is None:
        inert.append("mrn")          # its own log line already fired above
    if "phrase" in cats and not phrases:
        inert.append("phrase")       # its own log line already fired above
    for c in inert:
        if c not in ("mrn", "phrase"):
            cb.log("      WARNING: the '%s' category is selected but has "
                   "no model — it will detect NOTHING this scan. Download "
                   "one in Settings → Detection models (one click)." % c)
    has_tracks = any(w.get("track")
                     for w in (getattr(args, "windows_data", None) or []))
    if cats and not [c for c in cats if c not in inert] and not has_tracks:
        raise RuntimeError(
            "nothing to detect: every selected category (%s) is inactive "
            "— each needs a detection model (or, for regex categories, a "
            "pattern; for specific text, the text to find) that is not "
            "installed or entered. Download a model in Settings "
            "→ Detection models (a quality tier installs one too), then "
            "Retry this job — the uploaded file is kept."
            % ", ".join(sorted(inert)))

    cb.log(f"[3/4] Scanning (every {args.sample_interval}s or {args.scan_trigger}px of scroll"
           + (", self-tuning to screen activity and scroll speed)"
              if getattr(args, "adaptive", "on") != "off" else ")"))
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps * args.sample_interval)))
    # ignore zones ride in the zones file under the "ignore" class:
    # normalized rects where NOTHING is ever detected or blurred. They are
    # not a detection category — pop before zone filtering. Normalized
    # --ignore-region values (all <= 1.0) scale to this video too.
    if getattr(args, "zones_data", None) and "ignore" in args.zones_data:
        args.ignore_regions = list(args.ignore_regions or []) + list(
            args.zones_data.pop("ignore"))
    if args.ignore_regions:
        args.ignore_regions = [
            (r[0] * vw, r[1] * vh, r[2] * vw, r[3] * vh)
            if max(r) <= 1.0 else tuple(r)
            for r in args.ignore_regions]
    global_zones_px = (zones_to_pixels(args.zones_data, vw, vh)
                       if getattr(args, "zones_data", None) else None)
    duration = total / fps if fps else 0
    win_start = max(0.0, float(getattr(args, "skip_start", 0) or 0))
    win_end = duration - max(0.0, float(getattr(args, "skip_end", 0) or 0))
    # Multiple detection windows ("a-b,c-d"): scan ONLY those ranges. The
    # web timeline's detection track sends these; --skip-start/--skip-end
    # remain the single-window form. Overlapping/touching ranges merge.
    dwin = []
    dwf = (getattr(args, "detect_windows_frac", "") or "").strip()
    if dwf:
        # fractions of duration (web UI) — resolved against the SERVER's
        # measured duration, immune to any client/server length mismatch
        for part in dwf.split(","):
            part = part.strip()
            if not part:
                continue
            a, _, b = part.partition("-")
            w0 = max(0.0, min(1.0, float(a))) * duration
            w1 = max(0.0, min(1.0, float(b))) * duration
            if w1 > w0:
                dwin.append((w0, w1))
    else:
        for part in (getattr(args, "detect_windows", "") or "").split(","):
            part = part.strip()
            if not part:
                continue
            a, _, b = part.partition("-")
            w0, w1 = max(0.0, float(a)), min(duration, float(b))
            if w1 > w0:
                dwin.append((w0, w1))
    dwin.sort()
    merged = []
    for w in dwin:
        if merged and w[0] <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], w[1]))
        else:
            merged.append(w)
    dwin = merged

    # Unified windows model: each detection window carries its own TIME
    # RANGE, its own CATEGORIES, and its own ZONES. Windows may OVERLAP
    # (stack): "blur faces 1.2-19.5s" and "also blur names 5-7s" are two
    # stacked windows. At any time t the effective scope is the UNION of
    # everything the covering windows ask for. windows_px = [(t0, t1,
    # cats_set_or_None, zones_px_or_None)]; cats None = all scan cats,
    # zones None = whole frame. Sources, in priority order:
    #   1. args.windows_data (editor): explicit windows with cats + zones.
    #   2. legacy detect_windows time ranges: global cats + global zones.
    #   3. no windows: one whole-clip window (today's exact behavior).
    windows_px = []
    track_jobs = []          # (t0, t1, box_px, t_ref) from the editor
    uwin = getattr(args, "windows_data", None)
    if uwin:
        for w in uwin:
            t0 = max(0.0, min(1.0, float(w.get("t0", 0.0)))) * duration
            t1 = max(0.0, min(1.0, float(w.get("t1", 1.0)))) * duration
            if t1 <= t0:
                continue
            wc = w.get("cats")
            wc = {c.strip() for c in wc if c and c.strip()} if wc else None
            wz = w.get("zones") or {}
            wz = {c: rs for c, rs in wz.items() if c != "ignore" and rs}
            zp = zones_to_pixels(wz, vw, vh) if wz else None
            windows_px.append((t0, t1, wc, zp))
            # pre-scan tracked objects: [nx1,ny1,nx2,ny2,tref_frac] boxes
            # drawn ON an object in the editor — template-tracked through
            # this window after the scan pass and blurred wherever they go
            for tb in (w.get("track") or []):
                try:
                    # clamp to the frame: the editor once let a drag run
                    # past the video's edge (ny2 of 1.82 on a real job) and
                    # the oversized seed box degraded tracking
                    bx = [min(vw, max(0.0, float(tb[0]) * vw)),
                          min(vh, max(0.0, float(tb[1]) * vh)),
                          min(vw, max(0.0, float(tb[2]) * vw)),
                          min(vh, max(0.0, float(tb[3]) * vh))]
                    tref = (float(tb[4]) * duration if len(tb) > 4
                            else (t0 + t1) / 2)
                    track_jobs.append((t0, t1, bx,
                                       min(max(tref, t0), t1)))
                except (TypeError, ValueError, IndexError):
                    continue
        windows_px.sort(key=lambda w: (w[0], w[1]))
    if windows_px:
        ivals = sorted((t0, t1) for t0, t1, _, _ in windows_px)
    elif dwin:
        windows_px = [(t0, t1, None, global_zones_px) for t0, t1 in dwin]
        ivals = list(dwin)
    else:
        windows_px = [(win_start, win_end, None, global_zones_px)]
        ivals = [(win_start, win_end)]
    # dwin = merged COVERAGE intervals (decode/scan gating + fast-skip);
    # windows_px stays unmerged so overlapping windows keep their identity
    dwin = []
    for w in ivals:
        if dwin and w[0] <= dwin[-1][1] + 0.05:
            dwin[-1] = (dwin[-1][0], max(dwin[-1][1], w[1]))
        else:
            dwin.append(tuple(w))
    win_start, win_end = dwin[0][0], dwin[-1][1]
    if len(windows_px) > 1 or win_start > 0 or win_end < duration:
        cb.log("      detection windows: "
               + ", ".join(
                   f"{a:.1f}-{b:.1f}s"
                   + (f" [{','.join(sorted(wc))}]" if wc else "")
                   for a, b, wc, _ in windows_px)
               + f" (of {duration:.1f}s) — nothing outside them is "
                 "detected or blurred")

    def _scope_at(t):
        """Effective detection scope at time t: {category: rects_or_None},
        the UNION across every window covering t. A category absent from
        the dict is not detected at t; rects None = unrestricted (any
        covering window that leaves the category unzoned wins)."""
        scope = {}
        for t0, t1, wc, zp in windows_px:
            if not (t0 <= t <= t1):
                continue
            for c in (wc if wc is not None else cats):
                rects = (zp or {}).get(c)
                if rects is None:
                    scope[c] = None
                elif c in scope:
                    if scope[c] is not None:
                        scope[c] = scope[c] + rects
                else:
                    scope[c] = list(rects)
        return scope

    any_zones = any(zp for _, _, _, zp in windows_px)
    scoped = bool(uwin) or any_zones
    zone_dropped = {}
    win_inactive = {}
    zdrop_raw = []
    if any_zones:
        per_win = [f"[{a:.0f}-{b:.0f}s: " + ", ".join(
            f"{c}({len(r)})" for c, r in zp.items()) + "]"
            for a, b, _, zp in windows_px if zp]
        cb.log("      detection zones active: " + " ".join(per_win))

    scroll_mode = getattr(args, "scroll_track", "auto")
    track_on = scroll_mode != "off"
    if track_on and not text_cats:
        # scroll tracking and safety bands exist to keep unscanned TEXT
        # covered as it scrolls into view. With no text categories they can
        # only hurt: on real-world video the tracker reads camera/subject
        # motion as scrolling — drifting boxes and smearing blur bands
        # along the frame edges (the boat-video failure).
        track_on = False
        cb.log("      scroll tracking + safety bands off (no text "
               "categories selected — they only protect text content)")
    elif scroll_mode == "auto":
        _cam, _movf, _mixf = probe_camera_motion(args.video)
        if _cam:
            track_on = False
            cb.log("      camera footage detected (continuous 2-axis "
                   "motion) — scroll tracking and safety bands off; "
                   "detections are screen-anchored. Force with "
                   "--scroll-track on if this is actually a screen "
                   "recording.")
    tracker = ScrollTracker()
    memory = None if (args.no_memory or not text_cats) else PhiMemory(
        threshold=78 if getattr(args, "paranoid", False) else 82)
    cum = []
    bands = []
    raw = []
    scans = []
    cx = cy = 0.0
    last_scan_idx = -10**9
    scan_cx = scan_cy = 0.0
    n_scans = 0
    n_recalled = 0
    recall_counts = {}
    from collections import deque
    BT_SCALE = 0.5
    bt_on = not getattr(args, "no_backtrack", False)
    bt_win = max(args.sample_interval + 0.6,
                 float(getattr(args, "backtrack_window", 2.5) or 2.5))
    bt_buf = deque(maxlen=max(3, int(round(fps * bt_win))))
    prev_keys = {}
    adapt = getattr(args, "adaptive", "on") != "off"
    scan_small = None            # gray half-res frame at the last OCR scan
    prev_fcx = prev_fcy = 0.0    # last frame's scroll offset (velocity)
    bt_count, bt_gain, bt_capped = 0, 0.0, 0
    bt_deep = []   # regions still visible at the buffer's oldest frame:
                   # their true onset is found after the scan by seeking
                   # the file itself (RAM buffer can stay small)
    face_tracks = []   # forward face tracking: detect once, hold every frame
    # faces are ALWAYS detected per-frame (dense): scan-cadence face adds
    # merged with the OCR hold union a moving person's positions into one
    # body-sized box (the boat-video failure). Per-frame re-detection +
    # track smoothing is strictly better on every kind of footage; the
    # --dense-faces flag remains for compatibility, --dense-face-stride
    # still tunes the cost.
    dense_faces = "face" in cats or bool(getattr(args, "dense_faces", False))
    args.dense_faces = dense_faces   # keep camera-mode/report paths in sync
    dense_stride = max(1, int(getattr(args, "dense_face_stride", 1) or 1))
    tile_mode = getattr(args, "tile", "auto") or "auto"
    if tile_mode != "off" and (plater or personer):
        _insz = max((det.tile_input for det in (plater, personer) if det),
                    default=640)
        if vw and max(vw, vh) / _insz >= 2.6 or tile_mode == "on":
            cb.log("      tiled detection: frame %dpx vs model input %d — "
                   "plates/person/screens also scan an overlapping tile "
                   "grid (small objects; full-frame pass still runs)"
                   % (max(vw, vh), _insz))
    if vw and texter is not None and tile_mode != "off" and (
            max(vw, vh) / 960.0 >= 2.6 or tile_mode == "on"):
        cb.log("      all-text: high-resolution frame, also searching in "
               "tiles for small text (slower, finds more)")
    # per-window zones: face/plate gating rects are looked up by time in the
    # frame loop via _zones_at(t_now), not fixed once here.
    any_face_zone = any(zp and zp.get("face") for _, _, _, zp in windows_px)
    if dense_faces:
        cb.log("      dense faces: detecting "
               + (f"every {dense_stride} frames" if dense_stride > 1
                  else "every frame")
               + (" inside face zone(s)" if any_face_zone
                  else " (whole frame — set a face zone to speed this up)"))
    _speed = getattr(args, "scan_speed", None) or "thorough"
    if _speed != "thorough" or dense_stride > 1 or detect_scale < 1.0:
        # anything short of thorough trades coverage for time — say so in
        # the log the reviewer reads, not just in a help tooltip
        cb.log(f"      scan speed: {_speed} — per-frame detectors run every "
               f"{dense_stride} frame(s), gaps interpolated"
               + (f"; faces detected at {detect_scale:.2f}x resolution "
                  "(small/distant faces can be missed)"
                  if detect_scale < 1.0 else "")
               + (". Brief or fast-moving subjects can be missed — "
                  "review the output carefully." if dense_stride > 2
                  or detect_scale < 1.0 else "."))
    idx = 0
    dense_now = []
    # Fast-skip: when scroll tracking is off (camera footage, face/plate/
    # manual jobs — exactly the "one person 16 minutes in" case), frames
    # before the detection window carry no information we need, so SEEK past
    # them instead of decoding them. cum/bands get zero rows for the skipped
    # indices (render min-guards its lookups). With tracking ON the frames
    # must be decoded sequentially — offsets accumulate — so no skip there.
    if win_start > 1.0 and not track_on:
        skip_n = max(0, int(win_start * fps) - 1)
        if _seek_cap(cap, skip_n, fps):
            cum.extend([(0.0, 0.0)] * skip_n)
            bands.extend([(0.0, 0.0)] * skip_n)
            idx = skip_n
            cb.log(f"      fast-skip: jumped straight to {win_start:.1f}s — "
                   f"{skip_n} frame(s) before the window are not decoded")
        else:
            cap.release()
            cap = cv2.VideoCapture(args.video)  # unseekable: decode it all
            cb.log("      fast-skip unavailable on this file — decoding "
                   "from the start")
    while True:
        if idx % 30 == 0 and cb.cancelled():
            cap.release()
            raise PipelineCancelled()
        ok, frame = cap.read()
        if not ok:
            break
        cx, cy = tracker.step(frame) if track_on else (0.0, 0.0)
        cum.append((cx, cy))

        t_now = idx / fps
        if not any(w0 <= t_now <= w1 for w0, w1 in dwin):
            # outside every detection window: no scans, no safety bands
            # (the user has declared these spans PII-free)
            if not track_on:
                nxt = next((w0 for w0, w1 in dwin if w0 > t_now), None)
                if nxt is None:
                    # past the last window: stop decoding the tail entirely
                    cb.log(f"      fast-stop: last window ended at "
                           f"{win_end:.1f}s — the rest of the video is "
                           "not decoded")
                    break
                if nxt - t_now > 1.5:
                    # gap between windows: seek instead of decoding it
                    # (verified — a lying seek would mislabel every
                    # detection after the jump; unseekable → keep
                    # decoding sequentially, just without scanning)
                    tgt = max(idx + 1, int(nxt * fps) - 1)
                    if _seek_cap(cap, tgt, fps):
                        bands.append((0.0, 0.0))
                        cum.extend([(0.0, 0.0)] * (tgt - len(cum)))
                        bands.extend([(0.0, 0.0)] * (tgt - len(bands)))
                        idx = tgt
                        cb.log(f"      fast-skip: jumped {t_now:.1f}s → "
                               f"{nxt:.1f}s (gap between windows not "
                               "decoded)")
                        continue
                    # jump failed and may have consumed frames: reopen at
                    # a KNOWN position and keep decoding sequentially
                    cap.release()
                    cap = cv2.VideoCapture(args.video)
                    if not _seek_cap(cap, idx + 1, fps):
                        break
            scan_cx, scan_cy = cx, cy
            bands.append((0.0, 0.0))
            idx += 1
            continue
        small = (cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None,
                            fx=BT_SCALE, fy=BT_SCALE) if bt_on else None)
        if idx % max(1, dense_stride) == 0:
            dense_now = []      # latest dense boxes, drawn on the preview
        face_now = []           # this frame's face boxes (head dedupe)
        person_rows = None      # person inference shared with head-blur
        # dense face detection: find faces on THIS frame at their true screen
        # position, independent of the OCR scan cadence — per-frame
        # re-detection (not tracking), so a face moving fast across the frame
        # stays covered because the detector re-finds it wherever it is.
        if (dense_faces and facer is not None and "face" in cats
                and idx % dense_stride == 0):
            dense_hold = 0.3 * dense_stride / fps
            _fsc = _scope_at(t_now)
            if "face" not in _fsc:
                _fzr = ()       # no covering window wants faces at this time
            else:
                _fzr = _fsc["face"]
            for (fx1, fy1, fx2, fy2, conf) in (
                    facer.find(frame, detect_scale) if "face" in _fsc else []):
                # zone-filter by the face's screen center, exactly like every
                # other category (robust; no cropped-background detector quirks)
                if _fzr and not in_any_zone((fx1, fy1, fx2, fy2), _fzr):
                    continue
                if in_ignore_region((fx1, fy1, fx2, fy2),
                                    args.ignore_regions):
                    continue
                raw.append(Detection(
                    t_now, t_now + dense_hold,
                    (int(fx1 - cx), int(fy1 - cy),
                     int(fx2 - cx), int(fy2 - cy)),
                    "face", "face", round(conf, 3), (cx, cy),
                    dense=True))
                dense_now.append((fx1, fy1, fx2, fy2))
                face_now.append((fx1, fy1, fx2, fy2))
        # per-frame license-plate detection: plates on dashcam/CCTV footage move
        # fast, so (like dense faces) we re-detect every frame at the true
        # position rather than tracking. Only runs if a plate model is loaded.
        if (plater is not None and plater.available() and "plate" in cats
                and idx % max(1, dense_stride) == 0):
            phold = 0.3 * max(1, dense_stride) / fps
            _psc = _scope_at(t_now)
            _pzr = _psc.get("plate")
            for (px1, py1, px2, py2, pconf) in (
                    _maybe_tiled(lambda f: plater.find(f, detect_scale),
                                 frame, plater.INPUT, tile_mode)
                    if "plate" in _psc else []):
                if _pzr and not in_any_zone((px1, py1, px2, py2), _pzr):
                    continue
                if in_ignore_region((px1, py1, px2, py2),
                                    args.ignore_regions):
                    continue
                raw.append(Detection(
                    t_now, t_now + phold,
                    (int(px1 - cx), int(py1 - cy),
                     int(px2 - cx), int(py2 - cy)),
                    "plate", "plate", round(pconf, 3), (cx, cy),
                    dense=True))
                dense_now.append((px1, py1, px2, py2))
        # per-frame full-body person detection: bodies move like faces do, so
        # (like dense faces/plates) re-detect every frame at the true
        # position. Only runs if a person model is loaded — INERT otherwise.
        if (personer is not None and personer.available()
                and "person" in cats and idx % max(1, dense_stride) == 0):
            bhold = 0.3 * max(1, dense_stride) / fps
            _bsc = _scope_at(t_now)
            _bzr = _bsc.get("person")
            person_rows = (_maybe_tiled(
                lambda fr_: personer.find(fr_, detect_scale),
                frame, personer.tile_input, tile_mode, weld=True)
                if "person" in _bsc else [])
            for det_row in person_rows:
                bx1, by1, bx2, by2, bconf = det_row[:5]
                bpoly = det_row[5] if len(det_row) > 5 else ()
                if _bzr and not in_any_zone((bx1, by1, bx2, by2), _bzr):
                    continue
                if in_ignore_region((bx1, by1, bx2, by2),
                                    args.ignore_regions):
                    continue
                raw.append(Detection(
                    t_now, t_now + bhold,
                    (int(bx1 - cx), int(by1 - cy),
                     int(bx2 - cx), int(by2 - cy)),
                    "person", "person", round(bconf, 3), (cx, cy),
                    dense=True, poly=bpoly))
                if bpoly and by2 - by1 >= LOOK_MIN_H:
                    # clothing colours, for tracking only (plain attribute:
                    # never written to the report)
                    look = _crop_hist(frame, (bx1, by1, bx2, by2), bpoly)
                    if look is not None:
                        raw[-1]._look = look.astype(np.float16)
                dense_now.append((bx1, by1, bx2, by2))
        # per-frame QR/barcode detection: the code region is blurred, the
        # payload is never decoded. Built into OpenCV — always available.
        if (qrer is not None and "qrcode" in cats
                and idx % max(1, dense_stride) == 0):
            qhold = 0.3 * max(1, dense_stride) / fps
            _qsc = _scope_at(t_now)
            _qzr = _qsc.get("qrcode")
            for (qx1, qy1, qx2, qy2, qconf) in (
                    qrer.find(frame, detect_scale) if "qrcode" in _qsc
                    else []):
                if _qzr and not in_any_zone((qx1, qy1, qx2, qy2), _qzr):
                    continue
                if in_ignore_region((qx1, qy1, qx2, qy2),
                                    args.ignore_regions):
                    continue
                raw.append(Detection(
                    t_now, t_now + qhold,
                    (int(qx1 - cx), int(qy1 - cy),
                     int(qx2 - cx), int(qy2 - cy)),
                    "qrcode", "qr/barcode", round(qconf, 3), (cx, cy),
                    dense=True))
                dense_now.append((qx1, qy1, qx2, qy2))
        # per-frame screen detection (tv/laptop/phone from the same COCO
        # person model): a filmed display leaks everything shown on it.
        # INERT without a person model, exactly like person/plates.
        if (personer is not None and personer.available()
                and "screen" in cats and idx % max(1, dense_stride) == 0):
            shold = 0.3 * max(1, dense_stride) / fps
            _ssc = _scope_at(t_now)
            _szr = _ssc.get("screen")
            for det_row in (
                    _maybe_tiled(
                        lambda fr_: personer.find_classes(fr_, detect_scale),
                        frame, personer.tile_input, tile_mode, weld=True)
                    if "screen" in _ssc else []):
                sx1, sy1, sx2, sy2, sconf = det_row[:5]
                spoly = det_row[5] if len(det_row) > 5 else ()
                if _szr and not in_any_zone((sx1, sy1, sx2, sy2), _szr):
                    continue
                if in_ignore_region((sx1, sy1, sx2, sy2),
                                    args.ignore_regions):
                    continue
                raw.append(Detection(
                    t_now, t_now + shold,
                    (int(sx1 - cx), int(sy1 - cy),
                     int(sx2 - cx), int(sy2 - cy)),
                    "screen", "screen", round(sconf, 3), (cx, cy),
                    dense=True, poly=spoly))
                dense_now.append((sx1, sy1, sx2, sy2))
        # per-frame ALL-TEXT detection: any readable text region in the
        # wild (signs, badges, papers, whiteboards, handwriting) is
        # blurred without being read. Dense like plates — scene text
        # moves with the camera.
        if (texter is not None and texter.available()
                and "anytext" in cats
                and idx % max(1, dense_stride) == 0):
            thold = 0.3 * max(1, dense_stride) / fps
            _tsc = _scope_at(t_now)
            _tzr = _tsc.get("anytext")
            for (tx1, ty1, tx2, ty2, tconf) in (
                    _maybe_tiled(texter.find, frame, 960, tile_mode)
                    if "anytext" in _tsc else []):
                if _tzr and not in_any_zone((tx1, ty1, tx2, ty2), _tzr):
                    continue
                if in_ignore_region((tx1, ty1, tx2, ty2),
                                    args.ignore_regions):
                    continue
                raw.append(Detection(
                    t_now, t_now + thold,
                    (int(tx1 - cx), int(ty1 - cy),
                     int(tx2 - cx), int(ty2 - cy)),
                    "anytext", "text region", round(tconf, 3),
                    (cx, cy), dense=True))
                dense_now.append((tx1, ty1, tx2, ty2))
        # head blur: face detectors can't see the BACK of a turned head,
        # but hair/ears/head-shape identify people anyway. With
        # --face-heads on and a person model loaded, derive a head
        # region from every person detection and add it to the face
        # category — skipping heads that already contain a live face
        # detection (no doubled cards). Union-only: can never LOSE a
        # face the detector found.
        if (getattr(args, "face_heads", False) and "face" in cats
                and personer is not None and personer.available()
                and idx % max(1, dense_stride) == 0):
            _hsc = _scope_at(t_now)
            if "face" in _hsc:
                _hzr = _hsc.get("face")
                if person_rows is None:
                    person_rows = _maybe_tiled(
                        lambda fr_: personer.find(fr_, detect_scale),
                        frame, personer.tile_input, tile_mode, weld=True)
                hhold = 0.3 * max(1, dense_stride) / fps
                for row in person_rows:
                    hb = _head_box(row)
                    if hb is None:
                        continue
                    hx1, hy1, hx2, hy2 = hb
                    if any(hx1 <= (f0 + f2) / 2 <= hx2
                           and hy1 <= (f1 + f3) / 2 <= hy2
                           for f0, f1, f2, f3 in face_now):
                        continue        # a real face already covers this
                    if _hzr and not in_any_zone((hx1, hy1, hx2, hy2),
                                                _hzr):
                        continue
                    if in_ignore_region((hx1, hy1, hx2, hy2),
                                        args.ignore_regions):
                        continue
                    raw.append(Detection(
                        t_now, t_now + hhold,
                        (int(hx1 - cx), int(hy1 - cy),
                         int(hx2 - cx), int(hy2 - cy)),
                        "face", "head", round(float(row[4]), 3),
                        (cx, cy), dense=True))
                    dense_now.append((hx1, hy1, hx2, hy2))
        moved = abs(cx - scan_cx) + abs(cy - scan_cy)
        step_eff, trig_eff = step, args.scan_trigger
        if adapt:
            # Self-tuning pace: when the screen has barely changed since the
            # last scan, stretch the interval (2x) — nothing new to read, and
            # memory/safety bands still backstop. Under heavy change, tighten
            # it (0.5x) so new content is read sooner. Fast scrolling lowers
            # the scroll trigger so scans fire earlier in the movement.
            if scan_small is not None and scan_small.shape == small.shape:
                step_eff = text_scan_stride(small, scan_small, step)
            speed = (abs(cx - prev_fcx) + abs(cy - prev_fcy)) * fps
            if speed > 300:
                trig_eff = max(20.0, args.scan_trigger * 0.5)
        prev_fcx, prev_fcy = cx, cy
        due = (idx - last_scan_idx >= step_eff) or (moved >= trig_eff)
        if due and idx - last_scan_idx >= 2:
            t = idx / fps
            scan_small = small
            if ocr is not None:
                words = read_adaptive(ocr, frame,
                                      getattr(args, "ocr_upscale", "auto"))
                lines = group_lines(words)
                found = detect_phi(words, lines, t, (cx, cy), namer, mrn_re,
                                   custom_res, phrases)
                found = keep_selected(found, cats)
                # alternative readings of the same frame (ambiguous word
                # breaks, clipped underscores): union only, issue #29
                for alt in words.alt:
                    add_reading(found, keep_selected(
                        detect_phi(alt, group_lines(alt), t, (cx, cy), namer,
                                   mrn_re, custom_res, phrases), cats))
            else:
                words, found = OcrWords(), []   # detector-only scan

            # in dense mode the frame loop already detects faces on EVERY
            # frame — adding scan-time copies only feeds merge_detections
            # unions that balloon across a moving face's path
            if facer is not None and not dense_faces:
                for (fx1, fy1, fx2, fy2, conf) in facer.find(frame, detect_scale):
                    found.append(Detection(t, t,
                                           (int(fx1 - cx), int(fy1 - cy),
                                            int(fx2 - cx), int(fy2 - cy)),
                                           "face", "face", round(conf, 3),
                                           (cx, cy)))

            if memory is not None:
                primary_found = list(found)
                flagged = {tuple(b) for _, b, _ in
                           ((d.text, (d.cbox[0] + cx, d.cbox[1] + cy,
                                      d.cbox[2] + cx, d.cbox[3] + cy), 0)
                            for d in found)}
                for w, box, conf in words + words.alt_only():
                    if tuple(box) in flagged:
                        continue
                    cat = memory.recall(w)
                    if cat and cat in cats and not (namer and namer._allowed(w)):
                        cbox = (int(box[0] - cx), int(box[1] - cy),
                                int(box[2] - cx), int(box[3] - cy))
                        found.append(Detection(t, t, cbox, cat, w,
                                               round(float(conf), 3), (cx, cy)))
                        n_recalled += 1
                        k = PhiMemory.norm(w)
                        recall_counts[k] = recall_counts.get(k, 0) + 1
                # only primary detections build memory (recalls must not
                # self-reinforce a false positive)
                for d in primary_found:
                    memory.add(d.text, d.category, primary=True)

            if args.ignore_regions:
                found = [d for d in found if not in_ignore_region(
                    (d.cbox[0] + cx, d.cbox[1] + cy,
                     d.cbox[2] + cx, d.cbox[3] + cy), args.ignore_regions)]

            if scoped:
                _st = _scope_at(t)
                kept = []
                for d in found:
                    if getattr(d, "dense", False):
                        kept.append(d)          # dense dets pre-filtered
                        continue
                    if d.category not in _st:
                        # no covering window asks for this category at t —
                        # deliberate time-scoping, dropped without warning
                        win_inactive[d.category] = \
                            win_inactive.get(d.category, 0) + 1
                        continue
                    rects = _st[d.category]
                    sb = (d.cbox[0] + cx, d.cbox[1] + cy,
                          d.cbox[2] + cx, d.cbox[3] + cy)
                    if rects and not in_any_zone(sb, rects):
                        zone_dropped[d.category] = zone_dropped.get(d.category, 0) + 1
                        zdrop_raw.append(d)
                    else:
                        kept.append(d)
                found = kept

            if bt_on:
                # "New" must be POSITIONAL: the same person's name can already
                # be on screen in a list row when it also appears in a chart
                # banner after a click — that banner is a new appearance and
                # needs backtracking even though the text isn't new.
                def _bt_key(d):
                    return (d.category,
                            PhiMemory.norm(d.text) if d.text else "")

                def _center(d):
                    return ((d.cbox[0] + d.cbox[2]) / 2,
                            (d.cbox[1] + d.cbox[3]) / 2)
                cur_keys = {}
                for d in found:
                    cur_keys.setdefault(_bt_key(d), []).append(_center(d))
                for d in found:
                    cx0, cy0 = _center(d)
                    seen_near = any(
                        abs(cx0 - px) < 120 and abs(cy0 - py) < 120
                        for px, py in prev_keys.get(_bt_key(d), []))
                    if seen_near:
                        continue
                    onset = backtrack_onset(d, bt_buf, cx, cy, small, BT_SCALE)
                    if onset is not None:
                        if bt_buf and onset == bt_buf[0][0]:
                            bt_capped += 1   # visible beyond the buffer —
                            # queue for the post-scan deep backtrack
                            tx1 = int((d.cbox[0] + cx) * BT_SCALE)
                            ty1 = int((d.cbox[1] + cy) * BT_SCALE)
                            tx2 = int((d.cbox[2] + cx) * BT_SCALE)
                            ty2 = int((d.cbox[3] + cy) * BT_SCALE)
                            sh_, sw_ = small.shape[:2]
                            tx1, ty1 = max(0, tx1), max(0, ty1)
                            tx2, ty2 = min(sw_, tx2), min(sh_, ty2)
                            if tx2 - tx1 >= 6 and ty2 - ty1 >= 4:
                                bt_deep.append(
                                    (d, cx, cy,
                                     small[ty1:ty2, tx1:tx2].copy()))
                        new_start = max(win_start, onset / fps - 0.12)
                        if new_start < d.t_start - 0.01:
                            bt_count += 1
                            bt_gain += d.t_start - new_start
                            d.t_start = new_start
                prev_keys = cur_keys
            if bt_on:
                for d in found:
                    if d.category == "face" and dense_faces:
                        continue   # dense mode re-detects faces every frame
                    if d.category != "face" and not (
                            d.text and len(PhiMemory.norm(d.text)) >= 3):
                        continue
                    sx1 = int((d.cbox[0] + cx) * BT_SCALE)
                    sy1 = int((d.cbox[1] + cy) * BT_SCALE)
                    sx2 = int((d.cbox[2] + cx) * BT_SCALE)
                    sy2 = int((d.cbox[3] + cy) * BT_SCALE)
                    hh, ww = small.shape[:2]
                    sx1, sy1 = max(0, sx1), max(0, sy1)
                    sx2, sy2 = min(ww, sx2), min(hh, sy2)
                    if sx2 - sx1 < 8 or sy2 - sy1 < 8:
                        continue
                    tmpl = small[sy1:sy2, sx1:sx2].copy()

                    dn = PhiMemory.norm(d.text) if d.text else ""
                    dcx = (d.cbox[0] + d.cbox[2]) / 2
                    dcy = (d.cbox[1] + d.cbox[3]) / 2
                    for tr in face_tracks:
                        if tr["cat"] != d.category:
                            continue
                        if tr["norm"] == dn:
                            same_text = True
                        elif dn and tr["norm"]:
                            from rapidfuzz import fuzz as _f
                            same_text = _f.ratio(dn, tr["norm"]) >= 85
                        else:
                            same_text = (not dn and not tr["norm"])
                        near = (abs(dcx - tr["c"][0]) < 100
                                and abs(dcy - tr["c"][1]) < 100)
                        if same_text and near:
                            tr.update(tmpl=tmpl, cbox=d.cbox, last_ok=t,
                                      conf=d.confidence, c=(dcx, dcy),
                                      text=d.text)
                            break
                    else:
                        if len(face_tracks) < 500:
                            face_tracks.append({
                                "tmpl": tmpl, "cbox": d.cbox, "cat": d.category,
                                "text": d.text, "norm": dn, "c": (dcx, dcy),
                                "last_ok": t, "last_emit": t,
                                "conf": d.confidence})
            raw.extend(found)
            if ocr is not None:
                scans.append((t, (cx, cy), OcrWords(words, [
                    words.alt_only()]).mapped(
                        lambda w: (w[0], (w[1][0] - cx, w[1][1] - cy,
                                          w[1][2] - cx, w[1][3] - cy),
                                   w[2]))))
            if ocr is not None and n_scans == 0 and len(words) < 3:
                # First-scan sanity: a text-dense frame that OCR read nothing
                # from means a broken OCR setup — say so in minute one, not
                # after a 40-minute render.
                _edges = cv2.Canny(small, 60, 180)
                if float((_edges > 0).mean()) > 0.02:
                    cb.log("      *** OCR SANITY WARNING: the first scan read "
                           "almost no text, but the frame looks text-dense. "
                           "If this recording contains text to redact, check "
                           "the OCR setup (run openscrub-setup, or install "
                           "PaddleOCR) before trusting this run.")
            n_scans += 1
            last_scan_idx = idx
            scan_cx, scan_cy = cx, cy
            tracker.anchor()
            if found:
                cb.log(f"  t={t:7.2f}s  {len(found)} PII region(s): "
                       + ", ".join(sorted({d.category for d in found})))
            if cb.wants_frames:
                shown = frame.copy()
                for d in found:
                    cv2.rectangle(shown,
                                  (int(d.cbox[0] + cx), int(d.cbox[1] + cy)),
                                  (int(d.cbox[2] + cx), int(d.cbox[3] + cy)),
                                  (0, 0, 255), 2)
                # dense faces/plates bypass `found`, so camera footage lost
                # its red boxes on the live preview — draw the current
                # frame's dense detections too (display only)
                for (dx1, dy1, dx2, dy2) in dense_now:
                    cv2.rectangle(shown, (int(dx1), int(dy1)),
                                  (int(dx2), int(dy2)), (0, 0, 255), 2)
                cb.scan_frame(shown, t, len(found) + len(dense_now))
            cb.progress("scan", idx, total)
        bands.append((cx - scan_cx, cy - scan_cy) if track_on
                     else (0.0, 0.0))
        if bt_on and face_tracks and not dense_faces:
            t_now2 = idx / fps
            hh, ww = small.shape[:2]
            MM = 6
            for tr in list(face_tracks):
                b = tr["cbox"]
                th_, tw_ = tr["tmpl"].shape
                bx1 = int((b[0] + cx) * BT_SCALE) - MM
                by1 = int((b[1] + cy) * BT_SCALE) - MM
                bx2 = bx1 + tw_ + 2 * MM
                by2 = by1 + th_ + 2 * MM
                bx1, by1 = max(0, bx1), max(0, by1)
                bx2, by2 = min(ww, bx2), min(hh, by2)
                ok = False
                if bx2 - bx1 >= tw_ and by2 - by1 >= th_:
                    region = small[by1:by2, bx1:bx2]
                    if float(region.std()) > 3:
                        # TM_CCOEFF_NORMED is invariant to uniform dimming:
                        # a Please-Wait overlay cannot break the track.
                        # Text needs a STRICTER bar than faces — two different
                        # short words in the same UI font correlate ~0.6, and
                        # a track that keeps matching after its word was
                        # replaced extends last_seen past the switch, pairing
                        # the region's text with frames of a different name.
                        thr = 0.58 if tr["cat"] == "face" else 0.74
                        ok = float(cv2.matchTemplate(
                            region, tr["tmpl"],
                            cv2.TM_CCOEFF_NORMED).max()) > thr
                        if not ok and tr["cat"] != "face" and tw_ >= 24:
                            # partial occlusion (a cursor parked on the word):
                            # either half still matching means the word is
                            # still there — keep covering ALL of it
                            for half in (tr["tmpl"][:, :tw_ // 2],
                                         tr["tmpl"][:, tw_ // 2:]):
                                if (float(half.std()) > 4 and float(
                                        cv2.matchTemplate(
                                            region, half,
                                            cv2.TM_CCOEFF_NORMED).max())
                                        > thr):
                                    ok = True
                                    break
                if ok:
                    tr["last_ok"] = t_now2
                    if (t_now2 - tr["last_emit"] >= 0.3
                            and win_start <= t_now2 <= win_end):
                        raw.append(Detection(t_now2, t_now2,
                                             tuple(tr["cbox"]), tr["cat"],
                                             tr["text"],
                                             round(tr["conf"], 3), (cx, cy)))
                        tr["last_emit"] = t_now2
                elif t_now2 - tr["last_ok"] > 0.8:
                    face_tracks[:] = [x for x in face_tracks if x is not tr]
        if bt_on:
            bt_buf.append((idx, cx, cy, small))
        idx += 1
    cap.release()

    if memory is not None:
        extra = reverse_pass(scans, memory, cats, namer,
                             lenient=72 if getattr(args, "paranoid", False) else 76)
        if args.ignore_regions:
            extra = [d for d in extra if not in_ignore_region(
                (d.cbox[0] + d.aoff[0], d.cbox[1] + d.aoff[1],
                 d.cbox[2] + d.aoff[0], d.cbox[3] + d.aoff[1]),
                args.ignore_regions)]
        if scoped:
            kept = []
            for d in extra:
                _st = _scope_at(d.t_start)
                if d.category not in _st:
                    win_inactive[d.category] = \
                        win_inactive.get(d.category, 0) + 1
                    continue
                rects = _st[d.category]
                sb = (d.cbox[0] + d.aoff[0], d.cbox[1] + d.aoff[1],
                      d.cbox[2] + d.aoff[0], d.cbox[3] + d.aoff[1])
                if rects and not in_any_zone(sb, rects):
                    zone_dropped[d.category] = zone_dropped.get(d.category, 0) + 1
                    zdrop_raw.append(d)
                else:
                    kept.append(d)
            extra = kept
        if extra:
            cb.log(f"      reverse pass: {len(extra)} additional near-miss "
                   "region(s) from remembered PII")
            raw.extend(extra)
    hold = args.sample_interval + 0.3
    from rapidfuzz import fuzz as _fuzz
    if bt_on and bt_deep:
        # Deep backtrack: the RAM buffer only reaches --backtrack-window
        # seconds back, but the video file reaches all the way to frame 0.
        # For each region still visible at the buffer's edge, seek the file
        # backwards (exponential probe, then binary search) with the same
        # visual match the buffered walk uses, until its true first frame
        # is found. No knobs to raise — it goes as far back as it needs to.
        cap2 = cv2.VideoCapture(args.video)
        deep_n, deep_gain = 0, 0.0
        for d, dcx, dcy, tmpl in bt_deep:
            if float(tmpl.std()) < 4:
                continue
            th_, tw_ = tmpl.shape
            M = 10

            def _visible(t, d=d, dcx=dcx, dcy=dcy, tmpl=tmpl,
                         th_=th_, tw_=tw_):
                fr = _grab_frame(cap2, t,
                                 cap2.get(cv2.CAP_PROP_FPS) or 30.0)
                if fr is None:
                    return False
                sm = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), None,
                                fx=BT_SCALE, fy=BT_SCALE)
                sh, sw = sm.shape[:2]
                bx1 = int((d.cbox[0] + dcx) * BT_SCALE) - M
                by1 = int((d.cbox[1] + dcy) * BT_SCALE) - M
                bx2, by2 = bx1 + tw_ + 2 * M, by1 + th_ + 2 * M
                bx1, by1 = max(0, bx1), max(0, by1)
                bx2, by2 = min(sw, bx2), min(sh, by2)
                if bx2 - bx1 < tw_ or by2 - by1 < th_:
                    return False
                reg = sm[by1:by2, bx1:bx2]
                if float(reg.std()) < max(3.0, 0.30 * float(tmpl.std())):
                    return False
                return float(cv2.matchTemplate(
                    reg, tmpl, cv2.TM_CCOEFF_NORMED).max()) >= 0.6

            hi, step, lo, at_start = d.t_start, 1.0, None, False
            for _ in range(11):          # doubling covers ~34 min of video
                t = hi - step
                if t <= win_start + 0.01:
                    at_start = _visible(win_start)
                    lo = win_start
                    break
                if _visible(t):
                    hi, step = t, step * 2
                else:
                    lo = t
                    break
            if lo is None:
                lo = max(win_start, hi - step)
            if not at_start:
                for _ in range(6):       # binary search to ~0.15s
                    if hi - lo <= 0.15:
                        break
                    mid = (lo + hi) / 2
                    if _visible(mid):
                        hi = mid
                    else:
                        lo = mid
            new_start = max(win_start,
                            (win_start if at_start else hi) - 0.12)
            if new_start < d.t_start - 0.05:
                deep_n += 1
                deep_gain += d.t_start - new_start
                d.t_start = new_start
        cap2.release()
        if deep_n:
            cb.log(f"      deep backtrack: found the true onset of {deep_n} "
                   f"region(s) beyond the buffer, closing another "
                   f"{deep_gain:.2f}s of would-be exposure")

    _gap_stats = {"checked": 0, "bridged": 0}
    _gap_cap = {"cap": None}

    def _gap_check(m, t_from, t_to):
        """Visual gap verification: template-match the region at points
        inside [t_from, t_to]. True only if the content is present at ALL
        sampled points — then the dropout was an OCR miss and the blur may
        bridge it, however long the gap. Any point where it's absent or
        changed means the content genuinely went away: refuse. Dense
        detections never reach here (they never merge)."""
        if _gap_cap["cap"] is None:
            _gap_cap["cap"] = cv2.VideoCapture(args.video)
        cap3 = _gap_cap["cap"]

        def _frame_small(t):
            fr = _grab_frame(cap3, t,
                             cap3.get(cv2.CAP_PROP_FPS) or 30.0)
            if fr is None:
                return None
            return cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), None,
                              fx=BT_SCALE, fy=BT_SCALE)
        ref = _frame_small(t_from)
        if ref is None:
            return False
        ox, oy = m.aoff
        x1 = int((m.cbox[0] + ox) * BT_SCALE)
        y1 = int((m.cbox[1] + oy) * BT_SCALE)
        x2 = int((m.cbox[2] + ox) * BT_SCALE)
        y2 = int((m.cbox[3] + oy) * BT_SCALE)
        rh, rw = ref.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(rw, x2), min(rh, y2)
        if x2 - x1 < 6 or y2 - y1 < 4:
            return False
        tmpl = ref[y1:y2, x1:x2]
        if float(tmpl.std()) < 4:
            return False                 # featureless: cannot verify
        th_, tw_ = tmpl.shape
        M = 10
        n_pts = min(5, max(2, int(t_to - t_from)))
        _gap_stats["checked"] += 1
        for i in range(1, n_pts + 1):
            t = t_from + (t_to - t_from) * i / (n_pts + 1)
            sm = _frame_small(t)
            if sm is None:
                return False
            bx1, by1 = max(0, x1 - M), max(0, y1 - M)
            bx2, by2 = min(rw, x1 + tw_ + M), min(rh, y1 + th_ + M)
            if bx2 - bx1 < tw_ or by2 - by1 < th_:
                return False
            reg = sm[by1:by2, bx1:bx2]
            if float(cv2.matchTemplate(reg, tmpl,
                                       cv2.TM_CCOEFF_NORMED).max()) < 0.6:
                return False             # absent or changed: do not bridge
        _gap_stats["bridged"] += 1
        return True

    detections = merge_detections(raw, hold=hold, scans=scans,
                                  bridge_gap=args.bridge_gap, fuzz=_fuzz,
                                  gap_check=_gap_check)
    zdropped = merge_detections(zdrop_raw, hold=hold, scans=scans,
                                bridge_gap=args.bridge_gap, fuzz=_fuzz,
                                gap_check=_gap_check) if zdrop_raw else []
    if _gap_cap["cap"] is not None:
        _gap_cap["cap"].release()
    n_trim, trim_s = trim_held_tails(detections, scans, args.video, fps,
                                     _fuzz, cum if track_on else None)
    if n_trim:
        cb.log(f"      screen changes: {n_trim} text region(s) ended where "
               f"new content was confirmed, {trim_s:.2f}s of leftover "
               "cover removed")
    n_tracks = assign_dense_tracks(detections)
    if n_tracks:
        cb.log(f"      dense tracking: {sum(1 for d in detections if d.dense)}"
               f" per-frame samples grouped into {n_tracks} track(s) "
               "for review")
        body_cards, n_cards = {}, {}
        if personer is not None and any(d.category == "person" and d.poly
                                        for d in detections):
            try:
                body_cards, n_cards = person_cards(
                    detections, (vw, vh),
                    _second_look(personer, args.video, fps, cb))
            except PipelineCancelled:
                raise
            except Exception as e:
                cb.log(f"      person cards: could not be sorted ({e}) — "
                       "review shows one card per track instead")
        cb.log(f"      dense continuity: smoothing {n_tracks} track(s) — "
               "interpolating flicker gaps and walking each onset back "
               "through the video (the slow part of a dense scan)…")
        n_gaps, n_lead, lead_s = smooth_dense_tracks(
            detections, fps, args.video, cum=cum, win_start=win_start,
            cb=cb)
        if n_gaps or n_lead or lead_s:
            cb.log(f"      dense continuity: {n_gaps} flicker gap(s) "
                   f"interpolated; onsets walked back {lead_s:.2f}s total "
                   f"({n_lead} pre-detection sample(s) matched in the file)")
        for d in detections:
            if d.category == "person" and d.track in body_cards:
                d.card, d.group = body_cards[d.track]
        if body_cards:
            cb.log("      person cards: %d to review one by one, %d small, "
                   "distant or brief and %d doubtful one(s) grouped — all "
                   "of them are blurred unless you change that in review"
                   % (n_cards["cards"], n_cards["small"],
                      n_cards["unsure"]))
        try:
            n_emb, n_people = group_persons(detections, args.video, cb)
            if n_people:
                cb.log(f"      person grouping: {n_emb} face track(s) "
                       f"identity-matched into {n_people} person(s) — "
                       "review shows one card per person")
        except Exception as e:
            cb.log(f"      person grouping unavailable ({e}) — review "
                   "shows per-track cards instead")
    if track_jobs:
        # user-marked objects from the Scan Setup editor: template-track
        # each drawn box through its window (both directions from the frame
        # it was drawn on) and add the path as a dense manual track — one
        # review card per object, blurred wherever it went. Same recipe as
        # the review-stage "Track object" tool.
        cb.log(f"      tracked objects: following {len(track_jobs)} "
               "user-drawn box(es) through their window(s)…")
        # a person model turns drawn-box tracking into body-tight person
        # tracking (silhouettes and all) — reuse the scan's detector, or
        # load one just for tracking when the category wasn't selected
        track_det = personer
        if track_det is None:
            try:
                track_det = PersonDetector(
                    cb, model_path=getattr(args, "person_model", None),
                    thresh=0.2)    # drawn box = strong prior: seed low
            except Exception:
                track_det = None
        if track_det is not None and track_det.net is None \
                and track_det.ort is None:
            track_det = None
        if track_det is None:
            cb.log("      NOTE: no person/object model is installed on "
                   "this machine, so tracked objects fall back to the "
                   "generic tracker — the blur will be a plain BOX that "
                   "follows the region, not a body-shaped silhouette. "
                   "For silhouette tracking, open Settings (gear) → "
                   "Detection models → Person and download a model "
                   "(e.g. RF-DETR Seg Nano), then re-run the scan.")
        tid = max([d.track for d in detections] + [n_tracks - 1]) + 1
        step_t = 2.0 / max(fps, 1.0)
        for (tt0, tt1, tbox, tref) in track_jobs:
            samples = track_manual_region(args.video, tbox, tref, tt0, tt1,
                                          cb=cb, person_det=track_det)
            if not samples:
                cb.log("      tracked object: could not lock onto the "
                       f"region at {tref:.1f}s — draw a larger box or pick "
                       "a frame where the object is clearer")
                continue
            new = []
            tcls = samples[0][4] if len(samples[0]) > 4 else None
            label = ("tracked %s" % COCO_NAMES[tcls]
                     if tcls is not None and 0 <= tcls < len(COCO_NAMES)
                     else "tracked object")
            for s in samples:
                t, b, score = s[0], s[1], s[2]
                poly = tuple(s[3]) if len(s) > 3 and s[3] else ()
                fidx = min(int(t * fps), len(cum) - 1) if cum else 0
                ox, oy = cum[fidx] if cum else (0.0, 0.0)
                new.append(Detection(
                    t, t + step_t * 1.2,
                    (int(b[0] - ox), int(b[1] - oy),
                     int(b[2] - ox), int(b[3] - oy)),
                    "manual", label, round(float(score), 3),
                    (ox, oy), last_seen=t, dense=True, track=tid,
                    poly=poly))
            # grace pads: cover the sub-sample sliver at both ends
            new[0].t_start = max(0.0, new[0].t_start - 0.25)
            new[-1].t_end += 0.25
            detections.extend(new)
            cb.log(f"      tracked object: {len(new)} position(s), "
                   f"{new[0].t_start:.1f}-{new[-1].t_end:.1f}s "
                   "(one review card)")
            tid += 1
    if _gap_stats["checked"]:
        cb.log(f"      gap verification: {_gap_stats['checked']} long gap(s) "
               f"checked against the file, {_gap_stats['bridged']} verified "
               "and bridged")
    mem_note = (f" | {n_recalled} memory recalls, "
                f"{len(memory.items)} strings remembered" if memory else "")
    cb.log(f"      {n_scans} {'OCR' if ocr is not None else 'detector'} "
           f"scans | {len(raw)} raw hits -> "
           f"{len(detections)} merged regions{mem_note}")
    if bt_count:
        cb.log(f"      backtrack: {bt_count} region(s) start moved earlier "
               f"(avg {bt_gain / bt_count:.2f}s of would-be exposure closed)")
    if bt_capped and not bt_deep:
        cb.log(f"      note: {bt_capped} region(s) were visible beyond the "
               "backtrack buffer and could not be deep-searched "
               "(featureless region) — earlier coverage relies on "
               "gap bridging")
    if zone_dropped:
        cb.log("      *** ZONE WARNING: "
               + ", ".join(f"{c} x{n}" for c, n in sorted(zone_dropped.items()))
               + " detection(s) fell OUTSIDE their category's zones and were "
                 "NOT blurred. Verify your zones actually cover all PII. ***")
    if win_inactive:
        cb.log("      window scoping: "
               + ", ".join(f"{c} x{n}" for c, n in sorted(win_inactive.items()))
               + " detection(s) at times where no window asks for that "
                 "category — dropped by design")
    if recall_counts:
        top = sorted(recall_counts.items(), key=lambda kv: -kv[1])[:8]
        cb.log("      top recalled strings (check for false positives): "
               + ", ".join(f"'{k}'x{v}" for k, v in top))

    bands, _bsup = _suppress_textless_bands(bands, len(raw))
    if _bsup:
        cb.log("      safety bands: suppressed — the scan found no text "
               "anywhere, so edge bands (which exist to cover unscanned "
               "text) could only be camera-motion artifacts")

    audio_sugg, audio_tx = [], []
    if getattr(args, "audio_pii", False):
        # spoken names/numbers/addresses leak PII no matter how good the
        # visual blur is — transcribe locally and suggest mute spans
        audio_sugg, audio_tx = transcribe_audio_pii(
            getattr(args, "original_video", None) or args.video, cats, cb,
            model_size=getattr(args, "audio_pii_model", "base") or "base",
            nlp=getattr(namer, "nlp", None) if namer else None,
            custom_res=custom_res, phrases=phrases)

    return {"fps": fps, "cum": cum, "bands": bands, "detections": detections,
            "zdropped": zdropped, "audio_suggestions": audio_sugg,
            "audio_transcript": audio_tx,
            "input_sha256": sha256_file(args.video),
            "stats": {"scans": n_scans, "raw_hits": len(raw),
                      "regions": len(detections), "recalls": n_recalled,
                      "remembered": len(memory.items) if memory else 0,
                      "zone_dropped": zone_dropped}}


def run_render(args, state, cb=None):
    cb = cb or Callbacks()
    dst = args.output or os.path.splitext(args.video)[0] + (
        "_preview.mp4" if args.preview else "_redacted.mp4")
    cb.log(f"[4/4] Rendering -> {dst}")
    aspans = getattr(args, "audio_spans", None)
    if getattr(args, "audio_pii_apply", False):
        sugg = state.get("audio_suggestions") or []
        if sugg:
            aspans = list(aspans or []) + [
                (s["t0"], s["t1"], "mute") for s in sugg]
            cb.log("      spoken-PII: %d suggested span(s) applied as "
                   "mute (--audio-pii-apply)" % len(sugg))
            args.audio_spans = aspans
    mt = (getattr(args, "mute_audio_tracks", "") or "").strip()
    mute_tracks = ("all" if mt == "all"
                   else tuple(int(x) for x in mt.split(",") if x.strip()))
    cf = (getattr(args, "clip_frac", "") or "").strip()
    if cf:
        # fractions of duration (web UI) — resolve against the server's own
        # measurement so an iPhone's reported length can't shift the trim
        _dur = _probe_duration(args.video) or (
            len(state.get("cum", [])) / (state.get("fps") or 30.0))
        a, _, b = cf.partition("-")
        cs = max(0.0, min(1.0, float(a))) * _dur
        bf = float(b)
        ce = (bf * _dur) if bf < 0.999 else 0.0    # ~1.0 == to end
    else:
        cs = float(getattr(args, "clip_start", 0) or 0)
        ce = float(getattr(args, "clip_end", 0) or 0)
    clip = ((cs, ce if ce > 0 else None)
            if (cs > 0 or ce > 0) else None)
    if clip and getattr(args, "hdr_source", None) and not args.preview:
        cb.log("      NOTE: output trim is not yet supported on HDR output — "
               "rendering full length. Use --hdr-output sdr to trim.")
        clip = None
    dets_r = apply_coverage(state["detections"],
                            getattr(args, "coverage", "tight"), cb)
    out_q = getattr(args, "out_quality", "archival") or "archival"
    if out_q != "archival":
        cb.log(f"      output quality: {out_q} (smaller file; archival is "
               "the visually-lossless default)")
    if getattr(args, "hdr_source", None) and not args.preview:
        render_hdr(args.hdr_source, dst, dets_r, state["cum"],
                   state["bands"], state["fps"], pad=args.pad, mode=args.mode,
                   encoder=args.hdr_encoder,
                   tags=getattr(args, "hdr_tags", {}),
                   face_shape=getattr(args, "face_shape", "ellipse"),
                   mode_map=getattr(args, "mode_map", None),
                   audio_spans=aspans, mute_tracks=mute_tracks, cb=cb,
                   out_quality=out_q,
                   audio_lanes=getattr(args, "audio_lane_count", None))
    else:
        render(args.video, dst, dets_r, state["cum"],
               state["bands"],
               state["fps"], pad=args.pad, mode=args.mode, preview=args.preview,
               mode_map=getattr(args, "mode_map", None),
               draw_scores=bool(getattr(args, "draw_scores", False)),
               vcodec=getattr(args, "codec", "h264"),
               face_shape=getattr(args, "face_shape", "ellipse"),
               encoder=args.encoder, audio_spans=aspans, clip=clip,
               mute_tracks=mute_tracks, cb=cb, out_quality=out_q,
               audio_lanes=getattr(args, "audio_lane_count", None))
    if args.report:
        write_report(args.report, args, state, output_path=dst)
        cb.log(f"      audit report: {args.report} (contains PII text — protect it)")
    cb.log("done.")
    return dict(state["stats"], output=dst)


def run_pipeline(args, cb=None):
    """Scan + render (or render-only with --from-report). Returns a summary
    dict; raises PipelineCancelled if cb cancels."""
    cb = cb or Callbacks()
    if getattr(args, "audio_redact", ""):
        args.audio_spans = parse_audio_spans(args.audio_redact,
                                             args.audio_redact_mode)
    if getattr(args, "from_report", None):
        cb.log(f"[1/2] Loading detections from {args.from_report}")
        dets, rstate, prov = load_report(args.from_report)
        report_rows = None
        try:
            with open(args.from_report, encoding="utf-8") as _f:
                _adoc = json.load(_f)
                # every row, disabled ones included, so the render-end
                # report rewrite preserves the review (load_report keeps
                # only the enabled detections — right for RENDERING only)
                report_rows = (_adoc if isinstance(_adoc, list)
                               else _adoc.get("detections", []))
                rstate["audio_suggestions"] = (
                    _adoc.get("audio_suggestions") or [])
                # keep the transcript through the render-end report
                # rewrite — load_report drops unknown fields
                rstate["audio_transcript"] = (
                    _adoc.get("audio_transcript") or [])
        except Exception:
            pass
        # audio redactions ride in the report (the web review writes them
        # there); CLI --audio-redact, when given, wins
        if not getattr(args, "audio_spans", None):
            try:
                with open(args.from_report, encoding="utf-8") as f:
                    _doc = json.load(f)
                args.audio_spans = [
                    (float(s["t0"]), float(s["t1"]), s.get("mode", "mute"))
                    for s in _doc.get("audio_redactions", [])]
            except Exception:
                pass
        orig = prov.get("original_input")
        if orig and os.path.exists(orig) \
                and os.path.abspath(orig) != os.path.abspath(args.video):
            # re-renders must start from the TRUE original so intake can
            # re-derive the HDR/CFR context (cached intermediates are
            # reused). Rendering straight from the tone-mapped scan copy
            # silently downgraded HDR jobs to SDR output.
            args.video = orig
        normalize_vfr(args, cb)
        if rstate is None:
            raise RuntimeError("report has no render_state — re-run a scan "
                               "with --report using openscrub v4+")
        cb.log(f"      {len(dets)} enabled detections")
        in_sha = sha256_file(args.video)
        if prov.get("input_sha256") and prov["input_sha256"] != in_sha:
            cb.log("      WARNING: input file differs from the one this report "
                   "was made from (sha256 mismatch) — blur positions may be wrong")
        state = {"fps": rstate["fps"],
                 "cum": [tuple(v) for v in rstate["cum"]],
                 "bands": [tuple(v) for v in rstate["bands"]],
                 "detections": dets, "input_sha256": in_sha,
                 "report_rows": report_rows,
                 "stats": {"scans": 0, "raw_hits": 0, "regions": len(dets),
                           "recalls": 0, "remembered": 0}}
        return run_render(args, state, cb)
    state = run_scan(args, cb)
    return run_render(args, state, cb)


def _batch(args, parser):
    exts = (".mp4", ".mkv", ".mov", ".avi", ".webm")
    files = sorted(f for f in os.listdir(args.batch)
                   if f.lower().endswith(exts)
                   and "_redacted" not in f and "_preview" not in f)
    if not files:
        raise RuntimeError(f"no videos found in {args.batch}")
    print(f"Batch: {len(files)} video(s) in {args.batch}")
    summary = []
    for i, name in enumerate(files, 1):
        path = os.path.join(args.batch, name)
        base = os.path.splitext(path)[0]
        print(f"\n=== [{i}/{len(files)}] {name} ===")
        a = argparse.Namespace(**vars(args))
        a.video = path
        a.output = base + "_redacted.mp4"
        a.report = base + "_audit.json"
        a.batch = None
        if os.path.exists(a.output) and not args.overwrite:
            print("skipping (output exists — use --overwrite to redo)")
            summary.append({"file": name, "ok": True, "skipped": True})
            continue
        try:
            res = run_pipeline(a)
            summary.append(dict(res, file=name, ok=True))
        except Exception as e:
            print(f"FAILED: {e}")
            summary.append({"file": name, "ok": False, "error": str(e)})
    out = os.path.join(args.batch, "batch_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"tool": "openscrub", "version": VERSION,
                   "timestamp": datetime.datetime.now().astimezone().isoformat(),
                   "results": summary}, f, indent=2)
    ok = sum(1 for s in summary if s.get("ok"))
    print(f"\nBatch complete: {ok}/{len(files)} succeeded. Summary: {out}")


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        args = _prep_args(args, parser)
        if args.batch:
            _batch(args, parser)
        elif not args.video:
            parser.error("provide a video file or --batch FOLDER")
        else:
            run_pipeline(args)
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
