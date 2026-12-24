# CLAUDE.md — OpenScrub

OpenScrub is a local, GPU-accelerated video redaction tool: it detects and
blurs PII (faces, names, SSNs, addresses, license plates, full-body person blur, QR/barcodes, screens — 14 default categories) in
videos and screen recordings, with a human-review step before anything is
trusted. Apache-2.0. Python 3.10+. Runs on Windows/Linux; primary dev/deploy
target is Windows 10 + NVIDIA RTX 3060.

## File map

| File | Role |
|---|---|
| `openscrub.py` | The engine. CLI + all detection/render logic. Single file, ~2400 lines. |
| `openscrub_web.py` | Flask web app. The entire UI is one embedded `PAGE` string (HTML/CSS/JS). Serves via cheroot (production WSGI, TLS) with Flask-dev fallback. |
| `zones_ui.py` | The app SHELL (`ZONES_PAGE`): dark theme, header (gear → settings), and the Scan Setup editor — load a video, stack detection windows on a timeline (one lane per window, overlap allowed), per-window categories + zones, copy/paste zones, audio mute lanes, clip bookends, Start scan. Contains `%%MARKER%%` slots that openscrub_web.py fills at import to build the single-page app. |
| `openscrub_gui.py` | Legacy Tk GUI. Frozen; ships but is not actively developed. |
| `openscrub_setup.py` | `openscrub-setup` command: detects/installs Tesseract + FFmpeg (winget/apt), optional spaCy model + plate model, Windows Start Menu shortcuts. Ships in the wheel. |
| `windows/` | Native Windows packaging: `openscrub.spec` (PyInstaller, two branded exes), `installer.iss` (Inno Setup → Program Files), `build_installer.bat` (runs both; attach output exe to the GitHub release). Build on Windows only. |
| `install.py` | Windows-friendly installer (deps, GPU OCR, shortcut, `--with-plates`). |
| `docker/` | `Dockerfile.opencv-cuda` builds the CUDA-OpenCV base image (rare, via opencv-cuda-base.yml); `Dockerfile.cuda` FROMs it (base published to ghcr; bump the FROM tag only when the base is rebuilt). `prefetch_models.py`: standalone (NO openscrub import) model prefetch run in its OWN Docker layer ABOVE the app copy in all three images, so releases don't re-download unchanged models; its (url,sha256,filename) table is pinned to the engine constants by test_docker_prefetch_matches_engine_pins — update BOTH when a model changes. |
| `Dockerfile.intel` | `:intel` image (amd64): Debian non-free iHD media driver + libmfx/libvpl for QSV encode, `onnxruntime-openvino` replacing stock onnxruntime (build asserts the provider registered). Needs `--device /dev/dri`; everything falls back loudly to CPU without it. |
| `plate_models.json` | Curated license-plate model registry (see PLATES.md). |
| `face_models.json` | Curated optional face-model registry (CenterFace/SCRFD); built-in YuNet needs no file. Ships everywhere plate_models.json does (wheel, sdist, Dockerfiles, PyInstaller spec, updater pin-carry). |
| `person_models.json` | Curated person-model registry: RF-DETR Seg Nano (Apache-2.0, recommended, baked into the Docker images and auto-fetched elsewhere) + YOLO-seg models (AGPL — download-only, never bundled). Hashes PRE-pinned, validated at authoring. Ships everywhere plate_models.json does. |
| `fetch_plate_models.py` | Alt path to fetch plate models via the open-image-models pip package. |
| `THIRD_PARTY_NOTICES.md` | License + copyright notice + full license text for every third-party MODEL FILE OpenScrub uses — required because the Docker images REDISTRIBUTE the prefetched models (MIT/Apache-2.0 both require shipping the notice). Copyright lines are VERIFIED from upstream license files (2026-11-05); where an upstream names no holder (SFace, VitTrack) it says so instead of inventing one, and the plate model's training data is stated as unpublished (an earlier, untraceable "Roboflow CC BY 4.0" registry claim was removed). Ships in all three images (/src), the sdist, the wheel (as `openscrub_THIRD_PARTY_NOTICES.md`) and the Windows spec. test_third_party_notices_cover_every_baked_model ties each prefetch entry to a notice by filename + sha256 — adding a model to docker/prefetch_models.py REQUIRES a notice. Per-user registry copies refresh descriptive fields (`_REGISTRY_DOC_FIELDS`) from the shipped registry, never pins/URLs/recommended. |
| `openscrub_update.py` | `openscrub-update` command + web self-update backend: PyPI version check, sha256-verified sdist download, data-preserving folder update (PRESERVE set), TOFU pin carry-forward. Ships in the wheel. |
| `openscrub_vault.py` | At-rest encryption for the job store: scrypt keystore, chunked AES-256-GCM files (`.osvault`), lock/unlock tree walkers. NO password reset by design. Ships in the wheel. Lock-on-shutdown lives in openscrub_web: a SIGTERM handler (docker stop; locks then os._exit — sys.exit is swallowed by cheroot) + an atexit hook (Ctrl+C; uses the import-time `_HERE` constant because `__file__` is gone during interpreter teardown — both failure modes were real and verified). Encryption must finish inside the container stop grace period (`docker stop -t 120`). |
| `test_openscrub.py` | Main pytest suite (136 tests). Must stay green. |
| `tests/` | Focused pytest files, mostly contributed by Tuomas Aho: `test_hdr_decoder_cleanup.py` (3 — real FFmpeg on a synthetic 64x64 10-bit PQ clip, skips without ffmpeg/libx265), `test_scan_options.py` (40 — /api/jobs intake), `test_nano_crypto.py` (3 — PR #28 by dhyabi2: Nano checksum, synthetic addresses from an independent spec encoder cross-checked against the network's burn account), `test_ocr_readings_and_holds.py` (14 — issues #29/#30), `test_ocr_high_resolution.py` (7 — 4K text, long lines, all-text tiling), `test_person_rfdetr.py` (11 — RF-DETR decode, GPU check, auto-fetch gates, person threshold), `test_person_cards.py` (15 — welding covers every pixel, people never mixed, card groups, second look), `test_export_save_as.py` (26 — runs the REAL embedded Save As JS under Node.js 18+, sliced out of APP_JS by marker strings: `function shellHtml(j)`/`async function refresh()`/`let EXPORT_NAMES`/`function exportDownloadStarted` — renaming those breaks the tests; Node must be on PATH). Run the WHOLE suite with `python -m pytest -q` (255 tests) — `pytest test_openscrub.py` alone skips this folder. Shipped in the sdist only, never the wheel. |
| `deploy/` | App-store submission kit: winget/CasaOS/Runtipi/TrueNAS/Umbrel/Portainer/CapRover/Coolify manifests + a novice-friendly submission guide (deploy/README.md). Platforms with their own reverse proxy get `--http` in the command; direct-port platforms keep default TLS. Bump pinned versions at submission time. |
| `tools/make_icons.py` | Regenerates every icon/logo asset from `assets/badge_master.png`. |
| `tools/make_wordmark.py` | Regenerates the typeset Poppins wordmarks (navy + white). |
| `assets/` | Brand assets. `badge_master.png` (canonical, mosaic+brackets style) and `badge_master_blurbox_alt.png` (alternate) are the sources; everything else is generated. |

## Engine architecture (openscrub.py)

Pipeline: `run_pipeline` → `run_scan` (OCR sampling + detectors, builds
`Detection` list) → `merge_detections` → review or render (`blur_region`
with modes blur/box/mosaic/inpaint, per-category via `--mode-map`).
Mode strength hierarchy (README documents it): box > inpaint (Telea
reconstruction via `_inpaint_fill`, works on 8-bit BGR AND 10-bit
planes — synthetic content, so the in-region 8-bit round-trip is
harmless) > mosaic (tile floor 6px — 2px tiles are the depixelation
attack's favourite input) > blur (kernel scales with region; kernels
>63 render via `_gauss_big`: downscale→small blur→upscale — the
INTER_AREA downscale destroys detail BEFORE the blur so it is never
weaker, and it turned a 1.7s/frame giant-kernel pass on 4K tracked-person
regions into ~28ms; a real 26s 4K render went from a 56-minute estimate
to ~1 minute. Masked compositing uses cv2.copyTo, ~28x faster than
boolean indexing, byte-identical). Bands treat inpaint as box (never
weaker).

Key classes/functions (locate with grep, line numbers drift):
- `Detection` dataclass — has `dense: bool`. **Dense detections are per-frame
  position samples and must NEVER be merged** (see `merge_detections`), or
  boxes balloon across a moving object's path.
- `FaceDetector` — three tiers: optional ONNX model (CenterFace or SCRFD,
  auto-recognized by output-layer count: 4 → centerface, 6/9 → scrfd;
  decoders validated against reference output) → YuNet DNN
  (auto-downloaded ~230KB, zero-setup default) → Haar fallback.
  EDGE ASSIST: find() mirror-pads the frame (BORDER_REFLECT_101,
  `_edge_pad` = max(48, 8% long side)) before every backend — a face
  half out of the frame border reflects into a symmetric full face the
  detectors score normally (a real border subject went entirely
  undetected on benchmark footage while 20 interior faces were found).
  Boxes map back by subtracting the pad; detections <25% inside the
  real frame are mirror phantoms of interior faces and are dropped.
  Union-only on real footage (819 faces vs 795 pre-assist, same clip). Model
  resolution: `--face-model` → `$OPENSCRUB_FACE_MODEL` → built-in. A model
  that fails to load falls back LOUDLY to YuNet. An optional model runs
  ALONGSIDE YuNet and detections are UNIONED (nms-merged) — a model
  upgrade can only add faces, never lose the baseline's (SCRFD through a
  squeezed 640 input detected FEWER faces than YuNet; SCRFD input is now
  letterboxed up to 1280 long-side, aspect preserved). `face_models.json`
  is the curated registry (CenterFace pinned/MIT; SCRFD
  pinned/non-commercial — never bundle it). Registry plumbing is shared with plates:
  `model_registry_path/load_model_registry/download_model(kind)` with
  plate-named wrappers kept for compatibility.
  BACKEND ROUTING (`self.ort` vs `self.net`): the optional ONNX model runs
  on onnxruntime (`_ort_session`, GPU) when THAT reaches a GPU here but
  OpenCV's DNN would not — i.e. `not cuda_dnn_available() and
  _ort_gpu_available()`, which is the INTEL image (OpenVINO on the
  iGPU/Arc) AND the Windows installer (DirectML on any DX12 GPU —
  onnxruntime-directml swapped in by build_installer.bat). The CUDA image
  already has the GPU through the CUDA-built OpenCV, so it stays on the
  OpenCV path UNCHANGED; CPU/Linux reach no GPU either way and also stay
  on OpenCV. `_forward(blob)` abstracts the
  two engines — the pure-Python centerface/scrfd decode is byte-identical
  for both (SCRFD outputs proved numerically equal cv2.dnn vs onnxruntime,
  same order). A self-test gates it: the Star-Clouds CenterFace ONNX
  declares a FIXED input shape onnxruntime rejects but OpenCV reshapes, so
  it falls back to OpenCV DNN (never lost) — SCRFD (the strongest model,
  fully dynamic) GPU-accelerates on Intel and Windows; CenterFace keeps
  its CPU path.
  `--face-model`/registry SELECTION is unchanged — only the execution
  engine of the chosen model changes, chosen per-platform.
- `PlateDetector` — YOLO ONNX, NO torch dependency. **Two backends tried per
  model:** (1) cv2.dnn (fast, honours the CUDA target; handles raw YOLO heads),
  (2) **onnxruntime** fallback for "end2end" exports. cv2.dnn CANNOT build the
  baked-in ONNX `NonMaxSuppression` node — `readNetFromONNX` raises `Can't
  create layer ... NonMaxSuppression` on EVERY open-image-models YOLOv9 model
  in the registry, so before onnxruntime the plate category was silently inert
  (a fail-OPEN hole; plates never blurred). The cv2 probe is wrapped in
  `cv2.setLogLevel(0)`/restore so its expected red ERROR doesn't scare users.
  onnxruntime is a hard dep (requirements + pyproject); the CUDA image installs
  `onnxruntime-gpu --no-deps` so plates run on the GPU (CUDAExecutionProvider,
  CPU listed as runtime fallback; `OPENSCRUB_CPU_DNN=1` forces CPU). Frozen
  Windows build bundles it via `collect_all("onnxruntime")` in the spec.
  `_decode` (pure, unit-tested) auto-detects THREE output layouts by shape:
  raw YOLO head `(1,5,8400)`, 6-col end2end `(N,6)=x1,y1,x2,y2,score,class`,
  and **7-col end2end `(N,7)=batch,x1,y1,x2,y2,class,score`** — the layout the
  CURRENT open-image-models export emits (their `postprocess` reads cols
  1:5/5/6). The old code only knew 6-col and IndexError-crashed the whole scan
  on 7-col output. INERT without a model file (or if neither backend loads it).
  Model resolution: `--plate-model` arg → `$OPENSCRUB_PLATE_MODEL`
  → `models/plate_yolov8.onnx` → `models/<registry-id>.onnx` (recommended
  first, adopts registry `input_size`) → the `_model_dir()` cache
  (~/.openscrub/models, searched LAST — where Docker bakes models). The
  ladder lives in the `resolve_model` classmethod (shared with the web's
  /api/model_status). PLATE SELF-HEALS (#18): run_scan calls
  `autofetch_plate_model` when plates are selected and nothing resolves —
  unattended fetch is gated on recommended + permissive license
  (MIT/Apache/BSD) + a PINNED sha256 (never TOFU, never AGPL). Docker images bake the recommended plate model
  (prefetch key `plate_t640`, pinned to the registry by the sync test).
  run_scan's INERT-CATEGORY GUARD then warns loudly per selected
  category whose detector has no model, and REFUSES the scan when EVERY
  selected category is inert and no manual track boxes exist — a job
  that can't find what it was asked for must not "succeed".
- `PersonDetector(PlateDetector)` — full-BODY person masking ("person"
  category): a face blur hides the face but clothing/build/gait still
  identify someone. Same dual-backend YOLO ONNX machinery as plates with
  `WANT_CLASS=0` (multi-class COCO outputs filtered to person; end2end
  6/7-col rows carry class in col 5, raw v8 heads put class-0 score at
  row[4] — the SAME channel single-class models use, so plate decode is
  byte-identical). SILHOUETTES, not boxes: a YOLO -seg model (detected by
  its second (1,32,160,160) prototype output) makes find() return a 6th
  element — body contour polygons normalized to the box
  (`_decode_seg`: sigmoid(coeffs @ protos), crop, threshold 0.5,
  approxPolyDP) — stored on `Detection.poly` (report-additive) and
  rendered by `blur_silhouette` which masks ONLY inside the contours.
  The seg mask is cropped to the EXPANDED detection region, not the
  tight box — the tight crop clipped body parts the mask knew about (a
  real dog's snout stayed unblurred at the box edge during an
  occlusion pass).
  Seg models ALWAYS run on onnxruntime: OpenCV DNN's layer fusion
  asserts AT INFERENCE TIME on multi-output graphs on some builds
  (fuseLayers, 4.10 CUDA) — the load probe can't catch it and it killed
  a whole scan once; a residual cv2 forward failure degrades LOUDLY to
  box masks instead of crashing. Silhouettes are masked in BOTH renders
  — `blur_silhouette` (SDR) and `_blur_silhouette_yuv10` (HDR: mask
  rasterized at luma res, resized NEAREST for the half-res chroma
  planes; untouched pixels never leave the native YUV domain); pad
  becomes an outward mask dilation and degenerate masks fall back to
  the full box, fail closed.
  Detection-only models still work and blur the box. ALWAYS dense
  (per-frame, like faces), feeds the same assign/smooth track pipeline —
  smoothing's `_mk` copies `poly` from the ref sample so interpolated/
  onset samples keep their silhouette — → ONE review card per tracked
  body ("person (full body)"; SFace grouping stays face-only). INERT
  without a model (exactly like plates); `--person-model` →
  `$OPENSCRUB_PERSON_MODEL` → `models/person_yolov8.onnx` → registry
  ids. `--person-threshold` default 0.25 (PERSON_THRESH; 0.5 before
  v1.0.102). The YOLO registry models are YOLO11
  n/s/m-seg + YOLOv8n-seg ONNX (HF mirrors, PRE-pinned sha256, validated
  on real footage at authoring; n is the Fast quality tier; Balanced and
  Accurate use RF-DETR since v1.0.102) — AGPL-3.0, registry-download only, never
  bundled.
- RF-DETR PERSON MODEL (v1.0.102, `rf-detr-seg-nano`, Apache-2.0): the
  recommended person model. `_is_rfdetr_seg` recognizes the file by its
  output names; `_load_special` (hook on PlateDetector) loads it on
  onnxruntime only. Differences from YOLO-seg: input squeezed to a
  312 px SQUARE (not letterboxed), ImageNet normalization, scores on
  COCO's 91 original ids (`COCO91_IDS` maps to the 80-class ids used
  everywhere else), whole-picture mask logits, NMS only for duplicates
  (RF_NMS 0.6 — 0.45 lost people standing behind someone).
  `_mask_row` is the shared mask->polygon tail (YOLO output verified
  byte-identical after the refactor). ALWAYS pass `det.tile_input` (640
  for RF-DETR), never `det.INPUT`, to `_maybe_tiled` — 312 would mean ten
  passes per 1080p frame. GPU CHECK: on any non-CPU provider
  `_rf_same_answer` compares one test picture with the CPU at load and
  drops to CPU loudly on disagreement (only OpenVINO's CPU device was
  testable here; CUDA/DirectML/Intel GPU were not). The file is a
  third-party conversion (Younicorn on HF, URL pinned to a commit) whose
  outputs were verified against Roboflow's weights.
  AUTO-FETCH: `autofetch_model(kind)`/`autofetchable_model(kind)` serve
  plates and persons; the person fetch is skipped when --categories was
  not given (`_DefaultCategories` marker) — a bare CLI run must not start
  blurring whole bodies because a download appeared.
  Measured, people missed (coverage < 60% of the torso area): 70 frames
  of 7 MOT17 1080p scenes, tiled: YOLO11n@0.5 (old default) 34.5%,
  YOLO11n@0.25 14.0%, YOLO11s 14.0%, YOLO11m 12.3%, RF-DETR@0.25 5.6%
  (@0.35 13.3%); stray blurs/frame 0.1 / 0.5 / 0.5 / 0.4 / 2.3 (0.7); CPU
  time 1x / 1x / 1.7x / 3.6x / 1.7x. 300 COCO photos (713 people): old
  default 34% missed, RF-DETR 6%. Screens: 84 -> 30 of 147 missed.
  Dropping tracks whose confidence never peaks was tried to cut review
  cards and REJECTED (missed people 4.8 -> 6.8%).
- PERSON REVIEW CARDS (v1.0.102): RF-DETR gave 100 cards on a 1.5 s mall
  clip. Measured cause: 43 cards for 10 labelled people (tile halves +
  overlap mix-ups) and 57 unlabelled, mostly REAL people 15-45 px tall
  flickering in and out. Raising the threshold drops people and keeps the
  duplicates. Four steps, NONE of which may uncover a pixel or turn a
  blur off:
  (1) `_weld_views` (via `_maybe_tiled(weld=True)`, person + screen):
  rows from different views are one body when their outlines agree over
  the area BOTH views saw, or one lies inside the other; rows separated
  within one view are cannot-linked, also transitively. The welded row
  carries every member's polygons (test: no pixel lost). Overlapping
  polygons must be filled ONE fillPoly CALL EACH — one call over several
  leaves even-odd HOLES (both renderers already do this; keep it).
  (2) `_assign_body_tracks`: person silhouettes match on box + outline
  overlap at the predicted position, with a torso-colour veto (`_look`, a
  plain attribute set at scan time, never in the report). Doubt SPLITS a
  track: a mixed card would uncover two people with one Keep. Other dense
  categories keep the old box-distance association.
  (3) `person_cards`: links tracks across absences <= 2.5 s
  (`Detection.card`) and sorts cards (`Detection.group`: "", "small",
  "unsure"). Runs BEFORE smoothing, applied after; tracks are never
  merged, so every one keeps its own onset walk and grace pads.
  (4) `_second_look`: doubtful (< 0.5) cards are re-detected in a 1.4x
  crop, plain and mirrored; not found -> "unsure". It only SORTS, never un-blurs: on COCO
  photos (scores 0.25-0.5, 135 real / 51 false) it found 98% of the real
  people again and 51% of the false ones (AUC 0.88; the model's own score
  0.62) — 2% of real people fail it.
  card/group are additive report fields; old reports show per-track cards.
  Review shows each group as one folded `<details class="grpbox">`.
  Measured on six 45-frame MOT17 clips: see the release notes of v1.0.102;
  clips 11/04 were used for tuning, 09/13/10/02 were not.
- `detect_phi` — text-category detection over OCR line dicts. Word-loop
  order matters: card (Luhn-gated) before apikey before SSN. The `mrn`
  ID-number category is BRING-YOUR-OWN-REGEX: `--mrn-regex` defaults to
  EMPTY and the category is inactive without a pattern (empty must map to
  `mrn_re=None`, never `re.compile("")` — that matches every word).
  `RE_MRN_DEFAULT` survives only as the documented example.
- Structured recognizers (Presidio-style, CHECKSUM-gated, selectable
  but NOT in the CLI default list): `bank` = IBAN (mod-97 + ISO country
  gate) / US ABA routing (weight checksum, leading-digit gate, not-SSN
  guard) / SWIFT-BIC (real ISO-3166 country code + a digit required);
  `crypto` = BTC legacy (FULL Base58Check double-sha256) / bech32 / ETH /
  Nano (XNO, Blake2b-40 checksum);
  `passport` = MRZ lines (unspaced uppercase runs with >=4 '<'
  fillers). Word-loop order: card -> bank -> crypto -> passport ->
  apikey (most wallet addresses match the generic apikey pattern, so the
  structured checks must run FIRST to get the precise label; IBANs,
  routing numbers, BICs and MRZ lines do NOT match it — too short, or
  contain '<' — so bank/passport have no apikey fallback). detect_phi emits them always; run_scan's
  `keep_selected(found, cats)` keeps them inert unless selected — EXCEPT
  (v1.0.99) when "apikey" IS selected and the text matches RE_APIKEY/
  RE_APIKEY_GENERIC: then the detection is kept, relabelled "apikey".
  Taking a string away from apikey must never un-blur it — with the CLI
  defaults (apikey on, crypto off) a valid ETH/BTC address on screen was
  NOT blurred at all (e2e-confirmed on a synthetic clip; the bare
  `d.category in cats` filter dropped it). Never filter detect_phi output
  by category directly; test_unselected_structured_category_still_blurs_
  as_apikey pins it. Nano (PR #28) rides the same rule. GLiNER
  NER was evaluated and DEFERRED: a faithful no-torch ONNX pipeline for
  its span/prompt scheme is high-risk to hand-roll; spaCy + heuristics
  stay, revisit when an official ONNX runtime exists.
- "Specific text" category (id `phrase`, UI "specific text"; NOT in the
  CLI default list — inert without terms, like mrn): `load_phrases`
  (--phrase TEXT repeatable + --phrases FILE; web writes the editor's
  textarea to `phrases.txt` in the job dir — never argv) -> `phrase_spans`
  (pure, unit-tested) per OCR LINE in detect_phi: casefold, keep only
  alnum, possessive 's dropped, OCR confusions folded (0->o, 1/i/|->l),
  words JOINED so phrases span words and OCR split/weld still match;
  keys >= 4 chars match anywhere (inside longer words, fail closed),
  shorter keys must align to whole words. Box = union of matched words.
  IMMEDIATE in PhiMemory; selected-with-no-terms joins the inert guard
  (refuses a phrase-only scan); the same matcher runs on the whisper
  transcript in _speech_suggestions.
- Custom regex categories match per OCR WORD (original behaviour) AND per
  OCR LINE (`ln["text"]`, words joined by single spaces; char spans map
  back to words via the entries' start/end) since v1.0.91 — before that
  a regex containing a space never fired. Line matches blur the union of
  touched words; a single-word line match already caught per-word is not
  added twice; empty matches are skipped. Consequence: `.*` now runs to
  the end of the LINE (over-blur, accepted). /api/custom_cats rejects
  patterns that can match empty text (`\d*`, `x|`, `\b`), which would
  blur every word; the editor shows the server's reason. That check is
  STATIC (`_regex_min_width`: parse tree min width, re._parser /
  sre_parse) — NEVER execute a request-supplied regex in a web route
  (code-scanning #22, py/regex-injection / ReDoS: the v1.0.91 version
  test-ran it with finditer; fixed v1.0.95, pinned by the custom-category
  test). re.compile for syntax checking is fine.
- OCR SEPARATOR NORMALIZATION (v1.0.94, issue #22 — found by Tuomas
  Aho): `read_adaptive` is the ONE entry point for every engine's OCR
  text and maps look-alike dashes (U+2010-2015, minus, fullwidth, small,
  two/three-em; runs collapse to one "-") and slashes (fraction,
  division, fullwidth) to ASCII via `normalize_ocr_text` (also applied in
  Tesseract's low-confidence rescue and to whisper tokens). Before this,
  "123–45–6789" beat SSN/phone/DOB/card AND custom regex. Never let OCR
  text reach detect_phi without going through read_adaptive. Note the
  fork's first attempt (d6e9efc5) double-escaped the class in a raw
  string and rewrote every digit/capital to "-".
- MULTIPLE OCR READINGS (v1.0.100, issue #29 — found by yuancheng-ux):
  `OnnxOcrBackend.read` returns `OcrWords`, a list (the primary reading,
  identical to v1.0.99) plus `.alt`, full-frame alternative readings.
  Two real defects behind it: (1) CTC space recovery at 0.01 also fires
  INSIDE words ("jane doe@example .com" — an email went out UNBLURRED);
  no single threshold separates the two (within-word up to ~0.1, real
  gaps down to 0.013), so one inference is decoded at SPACE_THRESHOLDS
  (0.01 / 0.1 / argmax only); (2) DB line boxes cut underscores off, so
  `_tall_bottom` re-reads a 30% taller crop, only when ink is drawn below
  the line and never into the next line (the taller crop ALONE lost phone
  numbers — it may only add). run_scan runs detect_phi on every reading
  and unions with `add_reading`; memory recall, reverse_pass, tail
  extension and `contradicted` see the alternatives too. NEVER replace
  the primary reading with an alternative or pick a "best" one: the union
  is what makes it lossless. A new consumer of scan words must use
  `_scan_words()`. detect_phi also rejoins an email split at "@" or a dot.
  Synthetic A/B (5 fonts, 2 sizes, light/dark): email 6->37/40, API key
  0->17/20, date 27->39/40, address 6->13/20, IP 14->20/20, no category
  lower, 0 false positives on 200 benign lines, OCR+matching time +18%.
  Tesseract unaffected.
- PADDLE READINGS + WORD BOXES (v1.0.100): Paddle (CUDA image) doesn't
  shred words, but had two leaks. (1) It drops underscores too, so
  `_reread` sends the `_tall_bottom` crops (shared, on `OcrBackend`)
  through the pipeline's own recognizer
  (`ocr.paddlex_pipeline.text_rec_model`) as ONE batch and returns them
  as an `OcrWords.alt`. (2) Words were boxed by character COUNT, which
  drifts up to 0.74 of the font size in proportional fonts — the end of
  a surname stayed readable. `_split_line` now uses Paddle's
  `return_word_box` positions; without them it widens the estimate by
  0.6 of a line height. Both are optional extras that switch off LOUDLY
  (`_no_reread`; 2.x has neither) and never fail a scan. A/B on real
  Paddle (CPU, 5 fonts, 2 sizes): API key 6->10/10, names with an exposed
  edge 4->0 of 20, misplaced word boxes 20->0 of 318, 0 false positives,
  OCR time +9%. Not measured on a GPU. Word boxes may now OVERLAP
  slightly — don't assume gaps between neighbours are >= 0.
- HIGH-RES TEXT + LONG LINES (v1.0.101): three misses on the ONNX
  engine. (1) `_detect` looks at the frame shrunk to 960 px, so 14 px text
  on 4K was never found; frames >= 2.6x that get a SECOND, finer line
  search (`side` = 1920, or half the long side above 4K). It only adds:
  missed lines join the primary reading, lines it boxed differently become
  `.alt` readings. (2) `_recognize` squeezed any line wider than ~41x its
  height into MAX_REC_W=2000 until it was illegible (an email + SSN at the
  end of a full-width 14 px line on 1080p leaked); longer lines are now cut
  at the widest ink-free gap (`_cut_points`) and the logits joined, so
  positions still map linearly; a space is put back at each word gap cut.
  (3) "anytext" had the same 960 px shrink and now goes through
  `_maybe_tiled` (honours --tile). PaddleBackend searches at up to 4000 px,
  so (1) doesn't apply to the CUDA image; (3) does.
  A/B vs v1.0.100 (CPU, 5 fonts, light/dark): 4K 12 px text 20->109/120,
  16 px 94->116, 20 px 112->120; long lines 1080p 88->120/120, 4K 8->60/60;
  false positives 2->4 of 300 lines; OCR of a small-text 4K frame ~2x slower.
- HELD TAILS (v1.0.100, issue #30 — yuancheng-ux): `trim_held_tails` runs
  right after merge_detections and ends a text span's `hold` at a
  CONFIRMED screen change, so the mask doesn't sit on new content. Needs
  BOTH witnesses: the next scan is inside the hold, reads different text
  there at >= 0.8 and no reading sees the old text anywhere on screen;
  AND the pixels settled on the new content (`_settled_from`) at the
  scroll-tracked AND the screen-fixed position (a hard cut registers as a
  phantom scroll — a "no scrolling" gate blocked the very case reported).
  Old content returning inside the hold vetoes. Any doubt keeps the full
  hold; it never touches dense tracks. Stress-tested on cut/fade/slide/
  scroll/cursor/popup/typing/flashback clips: 0 exposed frames.
- OCR CADENCE: `text_scan_stride` (v1.0.94, issue #22) — static frames
  still stretch the interval 2x, UNLESS >= 2 half-res 16px cells changed
  by >= 12 levels (small new text moves the whole-frame mean < 1 level);
  then it tightens 0.5x. Before, an SSN shown 0.8s on a static screen was
  never scanned (test_brief_text_on_static_screen_is_scanned).
- `PhiMemory.recall` is INDEXED (length buckets — contributed by Tuomas
  Aho, tahv0 fork — split alpha/digit) and each bucket is matched in ONE
  rapidfuzz `process.extract` batch (ratio for words, Hamming<=1 for
  digits); the lowest insertion serial among hits wins, exactly like the
  old linear scan's first-match. 9-38x faster at 20k remembered strings;
  test_batched_memory_recall_matches_reference_scan diffs it against a
  verbatim copy of the old algorithm — keep it byte-identical.
- `PhiMemory`, `detect_phi` and other `phi`-named INTERNAL identifiers
  keep their names (report/API compatibility — do not rename). But ALL
  user-facing text — UI labels, tooltips, log lines, CLI help, README —
  says **"PII"** or generic wording, never "PHI": the tool is no longer
  healthcare-branded. Don't reintroduce healthcare terms in UI strings.
- `load_plate_registry` / `download_plate_model` — TOFU hash pinning: empty
  `sha256` in the registry → first download computes and PINS the hash back
  into `plate_models.json`; later downloads must match or are rejected and
  deleted. Registry reads/writes must always pass `encoding="utf-8"`
  (Windows defaults to cp1252 and mojibakes labels).
- CLOSE-UP FACE MARGIN (v1.0.96): `face_expand_for(base, bw, bh, W, H)`
  ramps the face expansion from the user's `--face-expand` (faces <= 15%
  of frame height/width) linearly to max(base, CLOSEUP_EXPAND=0.45) at
  30%+; applied in FaceDetector.find, so every downstream box (tracks,
  review, both renders) carries it. Never below the user's value. Why:
  the re-id benchmark re-identified one fully-blurred close-up (0.63)
  from the neck + uniform insignia under the blur, and `--coverage
  concealed` can't help — close-ups produce no PERSON detection.
  test_closeup_faces_get_a_larger_blur_margin pins it. The benchmark's
  ATTACKER detectors pass `closeup_margin=False` (flat margin) so crop
  geometry never moves with the defence. Re-measured (benchmark/README
  "Close-up margin"): the flagged crop 0.630 -> 0.484, full run max
  0.463 -> 0.437, still-detectable 2.5% -> 0%.
- Faces are ALWAYS dense (per-frame detection) whenever the face
  category is selected — on every kind of footage. Scan-cadence face
  adds merged with the OCR hold union a moving person's positions into
  one body-sized box (the boat-video failure); scan-time face adds are
  skipped whenever dense_faces is on. Face masks render as ELLIPSES by
  default (`--face-shape`, deface-style; blur_region/_blur_yuv10 take
  shape=), and `mosaic` is a real pixelation now (region-relative tiles),
  not a silent alias of blur.
- `TextRegionDetector` — "anytext" category ("all text" in the UI,
  NOT in the CLI default list — it blurs EVERY text region, opt-in per
  job): PP-OCRv6 small det, OFFICIAL PaddlePaddle ONNX from HF
  (Apache-2.0, ~10MB; v5 mobile before v1.0.101), auto-downloaded + sha256-pinned (PPDET_URL/
  PPDET_SHA256) like YuNet, prefetched in all three Docker images.
  Finds text REGIONS in the wild (signs, badges, papers, handwriting)
  without reading them — works where OCR can't. `_decode_db` is pure/
  unit-tested: prob map -> contours scored by MEAN prob (>=0.5) ->
  boundingRect + 55%-of-short-side unclip pad (DB trains on SHRUNK
  kernels; the pad restores glyph coverage, fail closed). Dense like
  plates; IMMEDIATE; runs at 960px long side, /32-aligned.
- Tiled detection (`_maybe_tiled`, `--tile auto|on|off`): when the
  frame long side >= 2.6x the YOLO input (4K vs 640), plates/person/
  screen ALSO scan an overlapping 2x2 (3x3 at >=5.2x) tile grid; boxes
  offset back, tail-preserving NMS (polys are box-normalized so they
  survive). Full-frame pass always runs — tiling only ADDS. Faces skip
  it (YuNet runs at native res). Person tracking (`_track_person_dense`)
  does NOT tile — per-frame cost.
- Head blur (`--face-heads`, web Advanced "cover turned heads"):
  `_head_box(row)` derives a head region from every person detection —
  silhouette top-32% bbox when a -seg poly exists, top-centre box slice
  otherwise — and emits it as a dense FACE-category sample (text
  "head"), skipping heads that already contain a live face detection.
  Union-only (can never lose a real face), needs a person model
  (personer loads for face_heads too), rides the normal dense-face
  track machinery. Validated e2e on real footage (204 head samples
  beside 339 face samples on turned-away subjects).
- Scroll tracking + safety bands require TEXT categories: they exist to
  cover unscanned text, and on real-world video the tracker reads camera/
  subject motion as scrolling (edge-band smears, drifting boxes). Face/
  plate-only jobs force track_on off. For text jobs, camera vs screen:
  `probe_camera_motion` (--scroll-track auto) detects continuous 2-axis
  motion and disables scroll tracking + safety bands on camera footage.
  Second gate (`_suppress_textless_bands`, run_scan tail): a scan whose
  OCR found ZERO text hits drops its bands entirely (loud log) — a
  steady handheld selfie reads as static to the probe, camera bob fakes
  scroll offsets, and a real address-only selfie job shipped a thin
  phantom blur bar at the bottom edge. Zero text anywhere ⇒ nothing for
  bands to protect; any hit keeps them (fail closed). `assign_dense_tracks` groups the
  per-frame dense samples into tracks (`Detection.track`, additive report
  field) so review shows ONE card per physical object with a fan-out
  toggle (web `TRKMEM`), not hundreds of frames. Association hardening
  (boat-video bug): a track absorbs at most ONE sample per timestamp
  (co-temporal detections are different objects — same cannot-link idea
  as face grouping), and person tracks associate within 0.5x box size
  (1.6x is face-calibrated; on a full-body box it spanned the frame and
  merged different people into one card). Dense samples keep their
  sub-frame hold through `merge_detections` — stamping them with the OCR
  hold left a trail of stale boxes along the motion path (v1.0.21 bug).
  `smooth_dense_tracks` then makes each track leak-free: interpolates the
  box across detector-flicker gaps (≤0.75s) so the blur moves WITH the
  object — every in-between frame gets the UNION of the interpolated
  positions bracketing it, ≥2 sub-steps even for a 2-frame gap (v1.0.86:
  the old code stretched the earlier sample's stale box over the first
  sub-step, so at stride 2 every other frame lagged a moving face —
  ~40% of moving-face frames under-covered; test_stride_gap_frames_get_
  interpolated_cover pins it). SCAN SPEED (`--scan-speed thorough|
  balanced|fast|fastest`, `SCAN_SPEEDS`, applied in `_prep_args` via
  `_apply_scan_speed`; web: the selector above Start scan) maps to
  (`--dense-face-stride` for EVERY per-frame detector, face
  `--detect-scale`) = (1,1.0)/(2,1.0)/(3,1.0)/(3,0.5); presets only ever
  go FASTER than explicit flags (stride max, scale min); unknown web
  values fall back to thorough. Measured on a synthetic 1080p clip with
  exact ground truth (scratch benchmark: astronaut face at 4 sizes + fast
  mover + 3-frame flash): 1.0x/1.9x/2.6x/8.1x, coverage 81/85/84/72% —
  balanced ≈ free, fast costs fast movers + sub-stride appearances,
  fastest costs small faces (half-res detection). SFace grouping stays on
  at every preset (~6% of scan time, affects review only, not coverage).
  Non-thorough scans log a loud "scan speed:" line. Smoothing also
  template-matches each track's first sample BACKWARD through the
  file to the object's true first visible frame (closes the onset leak
  before the detector's first hit), and adds 0.25s grace pads at both
  ends. Matching happens on 3x3-smoothed half-scale frames — sub-pixel
  motion decorrelates raw fine texture. `group_persons` then clusters
  face tracks by IDENTITY (SFace embeddings, auto-downloaded ~38MB like
  YuNet + baked into Docker images; YuNet landmarks for alignment).
  Three defenses against WRONG merges (validated on real crowd footage
  where single-link at 0.40 collapsed 83% of samples into ONE card):
  temporal cannot-link (tracks co-visible >0.5s never merge — different
  people by definition), centroid-linkage (match the cluster AVERAGE,
  no single-link chaining), embeddings only from re-detected faces
  ≥32px. Cosine 0.55 (same person ≈0.9; similar-age children measure
  0.4-0.6 apart, so 0.40 merged different kids):
  `Detection.person` (additive report field, survives load_report) —
  review shows ONE card per person, best-confidence thumbnail, one
  decision for all appearances. Ungrouped tracks stay person=-1 with
  per-track cards.
- `QRDetector` — "qrcode" category: cv2 QRCodeDetector + BarcodeDetector,
  built-in/zero-setup, dense per-frame like plates; detects the REGION
  and never decodes the payload (E2E test renders a moving QR
  undecodable). `screen` category: tv/laptop/phone (COCO 62/63/67) via
  `PersonDetector.find_classes` on the SAME loaded person model
  (want_any toggle + class filter, person-only restored) — INERT
  without a person model. Both IMMEDIATE; `text_cats` subtracts
  face/plate/person/qrcode/screen/anytext so visual-only jobs load no
  OCR.
- Intake normalization (`normalize_vfr`): VFR input → CFR (`probe_vfr`);
  HDR input (`probe_hdr`: PQ/HLG transfer or BT.2020 10-bit) → tone-mapped
  SDR copy (zscale/tonemap, loud NOTE if ffmpeg lacks them) that the SCAN
  runs on. The 1:1 (non-CFR-resampling) tonemap copy is VERIFIED after
  creation (`_scan_copy_matches`: full-decode frame counts, tol 2) — the
  scan reads it by frame INDEX, and a GPU encode that drops frames
  silently shifts every later detection onto the wrong output frames
  (misplaced blur beside the subject; a real P2000/Unraid NVENC copy did
  this while the render's own timeline stayed perfect). Mismatch → the
  lying copy is DELETED (never left for the mtime cache), redone with
  libx264, re-verified; still off → RuntimeError, refuse to scan.
  Unmeasurable counts never block (guard acts only on a measured lie). With `--hdr-output match` (default) a 10-bit CFR HDR source is
  kept (`args.hdr_source`/`hdr_encoder`/`hdr_tags`) and `run_render`
  dispatches to `render_hdr`: raw yuv420p10le pipe in/out, planar blur
  (`_blur_yuv10` — no colorspace conversion ever touches unblurred
  pixels), 10-bit HEVC out (`hevc10_encoder` ladder: hevc_nvenc →
  libx265 with a loud CPU-slowness NOTE → SDR fallback), source color
  tags + `hvc1`. SDR input NEVER produces HDR output. The `--from-report`
  path resets `args.video` to provenance `original_input` before
  normalize — rendering from the scan copy silently downgraded HDR jobs
  to SDR (the web render phase does exactly this). Dolby Vision RPUs are
  dropped by design (proprietary; HLG/HDR10 base layer survives). Report
  provenance records `hdr_tonemapped` + `hdr_output`.
- Pre-scan scoping: all scoping lives in the Scan Setup editor (below);
  the timeline has WHITE clip bookends (`--clip-start/--clip-end`; dims
  outside, full height) and detection windows.
  The web sends windows/trim as FRACTIONS of duration
  (`--detect-windows-frac`, `--clip-frac`; the server resolves them
  against its OWN ffprobe duration — iPhone HEVC/VFR reported a
  different length in-browser than the server measured, desyncing
  absolute seconds). CLI keeps `--detect-windows`/`--clip-start/end`
  (seconds). Windows still override skip fields;
  windows clamp inside the bookends, and bookends pushed inward DRAG
  window edges with them, and one lane per audio track with an M button
  (`--mute-audio-tracks "1,2"|"all"` — muted tracks are REMOVED from the
  output; audio_ffmpeg_args now carries ALL source tracks, not just the
  first, and span redaction applies per kept track). Dragging any handle
  scrubs the preview live (throttled 80ms). run_scan FAST-SKIPS decode
  outside the windows (seek past head, seek across gaps >1.5s, break
  after the last) but ONLY when scroll tracking is off — sequential
  offsets otherwise. Trim is SDR-only for now (HDR logs a NOTE and renders full
  length). Category ids are a compat surface; legacy "mrn" detections
  DISPLAY as "regex" in review (CATDN map).
- Unified Scan Setup editor (`/zones`, zones_ui.py): the ONLY intake
  path — and the editor IS the homepage: one page with the editor on
  top, Jobs + job detail/review below it (`#appzone`), settings behind
  the header gear (`#settings` hash; incl. the Learned safe words
  card). One editor: video preview (local
  file objectURL or `/api/server_video?path=` — Range-aware send_file
  behind server_path_error), STACKED detection windows each on its OWN
  timeline lane (windows may overlap: faces 1.2–19.5s AND names 5–7s),
  and each window carries its OWN categories + zones (drawn on the
  frame; whole-frame when a checked category has no zones). Copy/paste
  zones between windows, clip bookends drag window edges inward
  (`clampWins`; windows <0.2s drop; the last window resets to
  whole-clip), audio lanes with M mute buttons — thick blue bars with a
  WAVEFORM through them (local files: in-browser WebAudio decode, 600MB size
  cap; `buildWave` retries the WHOLE construct+decode at each rate of an
  8k→48k ladder — pre-2024 iOS Safari throws CONSTRUCTING below 22050,
  newer WebKit constructs 8k fine but can fail the DECODE into it, and
  decodeAudioData detaches its buffer so each try gets a `buf.slice(0)`;
  `decodeBuf` feeds both callback and promise decodeAudioData forms
  (old-Safari error callback may pass null). iOS Safari refuses to demux
  VIDEO containers in decodeAudioData entirely (audio files only — every
  ladder rate fails on an iPhone .mov even though `<video>` plays it), so
  Plan B kicks in: `demuxMp4Aac` walks the MP4/QuickTime boxes in JS
  (moov→trak soun→stsd mp4a, esds byte-scan for the ASC, stsz/stsc/stco+
  co64/stts sample table walk — byte-exact vs ffprobe on moov-at-end AND
  faststart layouts), then `wavePlanB` tries `waveViaWebCodecs` (WebCodecs
  AudioDecoder, per-chunk peaks binned to 2000) and, because real iPhones
  ship WITHOUT AudioDecoder, falls back to `adtsFromAac`: rewrap the raw
  AAC frames as an ADTS stream (7-byte headers from the ASC) — a pure
  AUDIO payload decodeAudioData DOES accept — and run the rate ladder on
  that (ffmpeg round-trip-validated; WebKit e2e with iPhone-exact mocks).
  Non-AAC audio tracks are skipped (spatial-audio APAC first track on
  newer iPhones) and fail with a loud "unsupported audio codec (xxxx)"
  if no AAC track exists. Failures are NOT silent:
  `S.waveBusy`/`S.waveErr` render "analyzing audio…" / the error name on
  the lane (light text, vertically centered) + console.warn — a flat bar
  with no message means genuinely silent audio; browsers demux only the
  default track, extra local lanes stay flat. Server paths: per-track
  /api/waveform, ffmpeg s16le 1kHz → 2000 normalized peaks, same inline
  containment guard as server_video) — a timeline ZOOM bar
  (−/slider/+ to 40×, log scale, plus a pan slider; `tx` clamps for
  drawing while `txr` is the raw mapping used for handle hit tests so an
  off-view handle can't be grabbed at the clamped edge; ruler ticks
  adapt to the visible span down to 0.5s), iOS prime + seek-queue
  live scrubbing. Preview modes: ▶ Play (DEFAULT — the zone overlay gets
  pointer-events:none so the native video controls work; the old
  draw-by-default swallowed every click and read as "draw tool stuck",
  issue #17) / Draw / Select; Esc returns to Play, and picking any zone
  class (category swatch / ignore / trackobj) auto-enters Draw. The
  review box editor has the same idea: ▶ streams
  /api/jobs/<id>/video (Range-aware send_file of the scan video) with
  boxes repainted live (rAF playhead + throttled boxes_at polls,
  pointer edits frozen while playing; pause → crisp frame_at + edits).
  Categories default ALL OFF (every new window too —
  nothing is detected until the user checks a category or draws a zone;
  the summary line under Start shows an amber "nothing will be detected"
  warning while empty, and startScan confirms manual-only). Serialization:
  startScan POSTs the normal /api/jobs
  FormData with `options.windows` = [{t0,t1 (FRACTIONS of duration),
  cats:[ids], zones:{cat:[normrects]}}] + `options.ignore_zones`;
  build_args writes them to `windows.json` in the job dir and passes
  `--windows`. Engine (`_prep_args` → run_scan): windows_px + `_scope_at(t)`
  computes the per-category UNION of covering windows — any unzoned
  covering window ⇒ unrestricted for that category; a category in NO
  covering window is dropped silently (win_inactive counter); window
  cats union into the engine load set, and merged window coverage feeds
  the fast-skip gating. Report provenance records `windows`. Upload uses
  XHR for progress %; `out_format` and every option the old homepage
  form carried lives in the editor's Advanced accordion. PAGE keeps
  `const CATS`/`CATDN` (review rendering + the alignment rule) even
  though the homepage checkbox grid is gone.
- Targeted redaction: `track_manual_region` tracks a user-drawn box
  through a chosen time window (both directions from t_ref). DETECTOR
  path first: when a person model is available (both callers resolve
  one — run_scan reuses `personer` or loads a dedicated det at
  thresh=0.2, the drawn box being a strong prior; the web track_object
  endpoint resolves the panel selection), `_track_person_dense` decodes
  EVERY COCO class (`det.want_any=True` — the "person" registry models
  are 80-class COCO: bird=14, sports ball=32…; `_decode`/`_decode_seg`
  gain argmax-class mode + class-aware NMS via the coordinate-offset
  trick so a ball held by a person isn't suppressed; rows grow (poly,
  cls) tails, `COCO_NAMES` maps ids), seeds on the detection best
  overlapping the drawn box (IoU + covered-fraction >= 0.15; no match →
  generic tracker) and follows THAT object with per-frame detections of
  the SAME class only: detector-tight boxes + silhouette polys (5-tuple
  samples (t,box,score,poly,cls) vs the generic 3-tuples; review text
  "tracked <classname>"; Detection.poly → blur_silhouette — validated
  frame-by-frame on real footage where it never jumped to an adjacent
  person). Association is PROPAGATE-AND-REFINE (the MaskAnyone
  principle sized to our no-torch stack: their SAM2 propagate_in_video
  carries identity by propagation, not per-frame matching; here a
  VitTrack PROPAGATION ANCHOR at half scale carries identity while
  detections REFINE with tight silhouettes — detections stay the mask
  source, the anchor never is). Identity chains to the LAST CONFIDENT
  DETECTION: a same-class detection is accepted only with IoU >= 0.10
  vs the current box AND area within 0.33-3.0x of `ref_a`, a slow-shrink
  size EMA (grow α=0.5, shrink α=0.05 — an occlusion sliver must not
  drag it down or the full-size re-appearance gets rejected; ended a
  real track mid-window). SIZE-JUMP HANDOFF guard: a same-class
  detection much LARGER than our object (>1.8x — measured vs BOTH the
  current box AND ref_a, since ref_a grows while the subject is close
  and later understates the jump) is a size handoff at ANY overlap: a
  look-alike sliding past at weak overlap, OR a larger FOREGROUND person
  whose box ENGULFS the small tracked subject at moderate overlap. The
  end-of-clip swap the user hit: a pink-suit child stepped in front, her
  detection was 2.67x the tracked box in ONE frame at IoU 0.37 (just
  past the old IoU<0.30 gate), and her skin-heavy torso scraped PAST the
  0.65 appearance veto at 0.71. A subject can't triple in size in
  1/30s, so a jump that big needs POSITIVE proof it is still ours. For a
  PERSON that proof is a same-PERSON-grade torso match (>=0.80 — the gap
  between the subject's own 0.94+ and the look-alike's 0.71); the anchor
  is NOT allowed to authorize it because VitTrack DRIFTS onto the larger
  look-alike and would rubber-stamp the handoff (it confirmed the pink
  child). Only for non-person tracks (no fingerprint) does the anchor
  decide (vscore>=0.35 ∧ IoU(det,vbox)>=0.25). Fail-closed: no proof ⇒
  refuse the pick and freeze on the last true position. The dormant
  re-acquisition applies the same rule — a >1.8x-larger candidate needs
  0.80, not the base 0.55. test_track_person_size_jump_handoff pins it
  (a 2.7x look-alike torso-tuned to 0.70: passes the veto, fails 0.80).
  The anchor is ALSO SANITY-CHECKED: a
  vbox outside the same 0.33-3.0x size band has DRIFTED and is
  discarded (on real footage it ballooned to a near-frame box over the
  second dog after the subject left and "confirmed" the wrong handoff).
  On a detection hit: emit the detector-tight box + poly EXACTLY as
  detected (blur only what is visible — an earlier predicted-union
  produced frame-spanning boxes and floating ghosts), update ref_a,
  RE-ANCHOR VitTrack on the detection (drift can never accumulate past
  one blink). On a detector miss with the anchor still AGREEING
  (vscore>=0.35 ∧ IoU(vbox,cur)>=0.20): ride the anchor — but only
  while the detector gap <= 0.8s (rides bridge BLINKS; an unbounded
  ride carried a box around the frame long after the subject left —
  the floating-blur failure). Rides paint the LAST live silhouette
  stretched over the ridden box (+6% for staleness), not a bare
  rectangle — the object is visible, the detector just blinked, and a
  block blur over a visible subject reads as "gave up". FRAGMENTS: a
  small same-class detection (<0.33x ref_a) mostly inside the held box
  (covered-fraction >= 0.5) is the object PEEKING past an occluder —
  it never touches identity/ref_a/anchor, but it IS masked: the sample
  becomes union(held box, fragment) with the fragment's silhouette
  plus the held box as mask regions (snug on the visible part, covered
  on the uncertain part), and it resets the loss timers because the
  object is visibly there. Both blind, or past a blink's length:
  FREEZE the last box CLAMPED to the frame (score 0, NO stale poly —
  full-box blur) for a 0.8s grace, then go DORMANT (not end): stop
  emitting samples (nothing visible → nothing to blur) but keep
  scanning the window for the subject's re-emergence. Re-acquisition
  needs a same-class detection in the 0.33-3.0x size band that (for
  PEOPLE) passes the torso-band appearance check below AND is not a
  BYSTANDER — every same-class object visible at the moment ours went
  hidden is tracked forward by per-step best-IoU and can never inherit
  the track (cannot-link: co-visible ⇒ different object; this is what
  keeps the second dog out — on the real footage the dormant track
  ignored the foreground dog for 1.5s then re-acquired the returning
  seeded dog at 19.1s with boxes matching the known-good W2 track to
  0px). Frame exits go DORMANT too — the frame edge is just another
  occluder (a real subject walked out of frame and returned unblurred;
  validated on that footage: coverage resumed on her return while the
  bystanders, one walking right up to the camera, stayed unblurred).
  APPEARANCE IDENTITY (PERSON-ONLY, `appid = tcls == 0`): geometry
  alone let a live crossing steal a PERSON track — a child in blue was
  tracked, a child in a pink two-piece walked in front, and because her
  detection overlapped the frozen box with high IoU the blur jumped to
  her (the reported swap; each mixed accept also re-painted the
  fingerprint toward the thief, so it happened GRADUALLY with no single
  hand-off frame to catch). Fix: `_crop_hist(frame, box, polys)` is a
  TORSO-BAND HSV histogram — the silhouette mask ∩ 15-55% of box height,
  i.e. the clothing zone. Full-box and even full-silhouette histograms
  fail on skin-dominated swimwear subjects (two children measured
  0.66-0.87 CROSS-person); the torso band separates them (same person
  0.88+, different children 0.46-0.62). Every accept must match the
  seeded fingerprint (HISTCMP_CORREL ≥ 0.55, tightened to 0.65 when the
  accept is discontinuous/contested/weak/a sudden size jump), and it
  fires WHILE HELD too (the theft's decisive moment is the frozen
  recovery, when the real subject is occluded and the look-alike is the
  only overlapping candidate). The fingerprint is a SLOW EMA
  (0.9·ref + 0.1·new, re-normalized) so a ~1s crossing cannot repaint
  identity memory. It is PERSON-ONLY because a torso-clothing histogram
  is not a stable cue for animals/objects — a dog has no clothing, its
  band is fur that shifts with pose and scale and dips below the veto
  threshold on a legitimate partial occlusion or a walk up to the lens
  (the veto once wrongly froze the SAME dog's recovery). For non-person
  classes `ref_hist` stays None, every appearance guard skips, and
  recovery is judged purely by the size band + IoU + suspicious-handoff
  + bystander cannot-link — the byte-identical validated geometry path
  (dog W1/EXT/W2 sample counts unchanged; the 7s occlusion re-acquisition
  even improved 16→21 live dets). test_track_person_lookalike_veto pins
  the person swap (blue subject, red look-alike crossing).
  Detector-path tracks end only at window edges now; the GENERIC
  (no-model) tracker still ends at frame exits. NO anticipation
  or occluder modeling — waiting beats predicting (prediction caused
  two real regressions); this is SAM2's occlusion recipe sized to our
  stack: remember appearance, re-identify on re-appearance.
  test_track_dormant_reacquisition pins gap-silence + bystander
  exclusion + resumption. NO nearest-distance
  fallback and NO velocity prediction, ever (both caused real
  wrong-object/floating regressions). Two near-identical subjects: association
  stays on the SEEDED one; an unselected look-alike is never grabbed
  (validated frame-by-frame on two-street-dog footage: full-window
  coverage through a person-occlusion at ~7s, zero wrong-dog samples,
  track ends at the frame exit instead of inheriting the other dog). Seeding
  survives bad frames: detection is retried at
  t_ref±(0.33..1.0)s inside the window, and ALL tracker frame fetches go
  through `_grab_frame` (module-level), which NEVER TRUSTS A SEEK: after
  every cap.set the decoded packet's own PTS (CAP_PROP_POS_MSEC after
  read — from the bitstream, can't lie) is compared to the request; an
  early landing is repaired by decoding forward, a late one by seeking
  earlier, ultimately frame 0 + sequential — the render's access
  pattern, correct on any decodable file. TWO real seek pathologies
  demanded this: (1) deep POS_MSEC seeks FAIL outright on some builds
  (h264_nvenc HDR copies in the CUDA image returned nothing near 19.9s
  — silently failed a window's seed); (2) on another real box seeks
  SUCCEED but land at an earlier keyframe — a 20.3s seek landed ~16s
  early, the tracker followed the wrong moment of the video with full
  confidence, and the rendered blur "flew away" off the subject (report
  samples matched the clean run's boxes at t−16.3s to 0-2px — the
  smoking gun). `_seek_cap` (positions a cap so the NEXT read is frame
  N, same verification) guards run_scan's fast-skip jumps, the trimmed
  render's clip-start seek, and every other cap.set site (SFace embed
  grabs, onset walk-back `_gray`, recall `_visible`, gap-bridge
  `_frame_small`). test_grab_frame_survives_broken_random_seek +
  test_grab_frame_repairs_keyframe_snapped_seek pin both pathologies. The
  detector path samples EVERY frame (step_frames=1): masks repainted at
  a 2-frame cadence visibly STEP/flicker at 15Hz on real footage.
  Renders (SDR + HDR) apply `_dedupe_dense` per frame: dense-track
  snapshot spans carry a 1.2x grace overlap, so every other frame was
  covered by TWO snapshots of one track and got double-blurred — a
  15Hz intensity pulse (the user-visible flicker); only the
  latest-started snapshot per track may apply. LIVE-
  FRACTION GATE: if the detector saw the object in <50% of steps (a
  marginal class at 0.2 conf flickers), the whole attempt is DISCARDED
  for the generic tracker — frozen coverage must not beat live pixel
  tracking (a synthetic ball hit exactly this).
  GENERIC path (unrecognized objects, no person model): cv2.TrackerVit
  (OpenCV >= 4.9) + the opencv_zoo vittrack model
  (~0.7MB, Apache-2.0, auto-downloaded via `_fetch_model` with pinned
  VITTRACK_SHA256, baked into both Docker images) — survives scale
  change/turning/appearance drift that killed the old template matcher
  in ~1s on real footage (subject walking toward the camera; VitTrack
  held the full 26s clip). Forward direction reads frames SEQUENTIALLY
  (no per-step seeks; 33s→5s on that clip). Score gates: >=0.30 accept;
  0.15-0.30 emit the UNION of tracker box and last confident box (loose
  OR drifting — cover both); <0.15 FREEZE the box. Coverage ends early
  only when the box CENTER leaves the frame (a mid-dip box can balloon
  to touch every edge while the object is still centered — real
  footage). FALLBACK engine (old OpenCV/offline): multi-scale template
  matching (0.93/1.0/1.075 per step, cumulative scale clamped 0.4-3.0x,
  1.5x search margin, refresh gated >0.80). BOTH engines FAIL CLOSED on
  loss: the box freezes and coverage continues to the window edge with
  score 0.0 (the old stop-on-loss silently UN-blurred the subject
  mid-clip — a real user hit this); regression test
  test_track_fail_closed_hold. TWO entry points share it: PRE-SCAN — the editor's `trackobj`
  pseudo-class (yellow; own rail row like ignore; skip both in the
  renderCats loop) stores [nx1,ny1,nx2,ny2,tref_frac] per window
  (`finishRect` captures vd.currentTime as tref; select/move preserves
  the 5th element via `listFor`+slice(4)), rides `--windows` JSON as the
  window's `track` key, and run_scan's tail runs the tracker per box
  after assign/smooth (fresh track ids past n_tracks, dense "manual"
  samples, 0.25s grace pads — same recipe as the review endpoint).
  POST-SCAN — review's "Track object" (below). The web review's box editor has a TIMELINE (canvas `beTL`):
  detection lanes, draggable orange window handles (BE.win), playhead,
  and an audio lane. "Track object" POSTs /api/jobs/<id>/track_object
  (background thread, poll /track_status) which appends dense samples on
  a fresh track id, category "manual" — one review card with fan-out.
  `--categories none` = manual-only job (no engines load; report still
  gets render_state so review works).
- Coverage levels (`apply_coverage`, render-time, `--coverage
  tight|box|concealed`, web Advanced "Person cover"): dense person +
  manual (tracked) samples only. tight = silhouettes (default); box =
  polys dropped, full detection box; concealed = WITNESS-GRADE: polys
  dropped AND each track's box becomes the ±0.6s neighbour union +12%
  pad so the cover GLIDES instead of bobbing — body outline, build and
  step cadence destroyed (gait recognizers consume exactly the
  silhouette sequences tight produces — a tight blur hands them a
  pre-segmented input). Works on COPIES: the report always keeps tight
  samples so a re-render can change coverage. Recommend mode box with
  concealed for identity protection.
- Spoken-PII (`--audio-pii`, web Advanced "detect spoken PII"):
  `transcribe_audio_pii` extracts mono 16k audio, transcribes with
  faster-whisper (OPTIONAL pip dep, baked into all three Docker images;
  word timestamps + VAD, whisper model cached under
  _model_dir()/whisper, size via --audio-pii-model default "base") and
  `_speech_suggestions` (pure, unit-tested) runs the text engine's
  checksum/regex patterns + spaCy PERSON ents over the transcript,
  restricted to the job's selected cats. Address checks are speech-aware:
  RE_SPOKEN_STREET (digit AND word-number house numbers — whisper writes
  "one thirteen Main Street" on some builds) + RE_CITYSTATEZIP +
  RE_SPOKEN_STATEZIP (full state name, no comma — "Springfield Illinois
  62704", the form speech actually takes; its _ZIP_ASR tolerates
  "72,211" thousands-commas and spaced digits, both real whisper
  outputs that leaked an address; address was once missing from
  _SPEECH_CHECKS entirely and an address-only job suggested nothing).
  Matches map to word times ±0.5s (whisper timings drift across builds —
  0.35 let a house number's first digit escape a mute); same-category
  spans within 0.6s merge — 2.0s for address, so the natural pause
  between street line and city/state/ZIP still yields ONE span, never a
  half-address. Output is
  SUGGESTIONS: state/report-additive `audio_suggestions`
  [{t0,t1,category,text}], surfaced in the review box-editor's audio
  section (renderAudioSugg/applyAudioSugg — Add per item or Add all →
  normal audio_redactions save path); `--audio-pii-apply` merges them
  as mute spans without review (CLI/batch). transcribe_audio_pii
  returns (sugg, transcript): `audio_transcript` [[t0,t1,word],…] is
  report-additive beside audio_suggestions (write_report persists it;
  run_pipeline's from-report path reloads BOTH so the render-end
  rewrite keeps them) and feeds the review TRANSCRIPT VIEW
  (renderTranscript/txWordClick in APP_JS, `#beATx`): the full
  transcript with will-be-muted words red/struck and un-added
  suggestion words amber — the fail-closed check for ASR misses; click
  a start word then an end word to mute that range (±0.5s pad, same
  BE.audio save path). Highlighting re-renders on every span change
  (apply/remove/timeline drag-add). Nothing leaves the
  machine; missing faster-whisper logs a loud install hint. Validated
  on real news footage (accurate transcript; correctly zero
  suggestions when nothing sensitive is spoken).
- REVIEW SURVIVES RENDERS (v1.0.98, issue #27): the web renders FROM
  report.json and run_render's write_report goes back INTO report.json.
  load_report keeps only ENABLED rows (correct for rendering), so the
  rewrite used to rebuild the rows from that set — every "Keep" row and
  zone-dropped row was DELETED the moment a render finished, and the
  reopened review showed everything as Blur. run_pipeline's from-report
  path now stashes the source report's raw rows as state["report_rows"]
  and write_report writes them back VERBATIM (flags, box/time edits,
  unknown fields, ORDER — job_save_edits addresses rows by index); only
  provenance (output hash, timestamp, settings) is refreshed. Scan-time
  reports are unchanged. test_render_preserves_review_decisions_in_report
  renders twice in place. Never rebuild report rows from a render set.
- Audio redaction: report-additive `audio_redactions` [{t0,t1,mode}]
  (mode mute|bleep), written by review save and PRESERVED by
  write_report (the render-end rewrite must not drop them). CLI:
  `--audio-redact "a-b,c-d"` + `--audio-redact-mode`. `audio_ffmpeg_args`
  builds the ffmpeg args: no spans or no audio stream → stream copy;
  mute → gated volume filter + aac; bleep → filter_complex mixing a
  1 kHz tone (amix normalize=0). Both render() and render_hdr take
  `audio_spans`. Empty --mrn-regex style rule applies: spans only ever
  SILENCE, never guess. DECODABLE TRACKS ONLY (v1.0.88): iPhone
  spatial-audio tracks (APAC, tag `apac`, ffprobe codec `unknown`) can be
  neither decoded nor muxed into MP4 — copying every track made ffmpeg
  quit at the first frame ("[Errno 32] Broken pipe" on a real iPhone
  job). `probe_audio_tracks` + `_audio_track_usable` gate every track;
  undecodable ones are DROPPED loudly and NEVER passed through (a copied
  track would carry speech the spans mute). Kept tracks stream-copy only
  if `_AUDIO_COPY_OK[container]` allows the codec, else re-encode to AAC.
  MUTE LANES: the editor numbers lanes from the browser's audioTracks
  (which hides undecodable tracks) and sends `audio_lanes` →
  `--audio-lane-count`; mute numbers map onto all tracks or the
  decodable ones, whichever the count matches, and ANY ambiguity removes
  all audio (fail closed). Transcription maps the first decodable track
  explicitly. Both renders capture ffmpeg stderr to a temp file and
  raise `_ffmpeg_failure` with its tail — never a bare broken pipe.
  test_render_survives_iphone_spatial_audio_track builds a synthetic
  APAC track (mp4a→apac retag + hidden esds) in both track orders.
- Install-location rules: `install_is_readonly()` (site-packages OR
  `sys.frozen`) switches every write path to `user_data_dir()`
  (%LOCALAPPDATA%/OpenScrub or ~/.local/share/OpenScrub): plate-model
  downloads, the TOFU-pinned registry (per-user copy seeded from the
  packaged one; new release models merge in, pins never overwritten),
  web jobs/certs/zones. Folder deploys keep writing next to the code.

Output size: `--out-quality archival|balanced|share` (web Advanced
"Output quality") maps to per-encoder constant-quality values
(`_OUT_QUALITY`/`_out_q`) in BOTH output renders (render + render_hdr).
archival = the historical visually-lossless setting (a 12s 1080x1920/60
HDR clip was 142MB — users re-compressed externally, mangling fps/HDR);
balanced ~1/3 size; share ~1/8. On NVENC the balanced/share tiers ALSO
get a resolution/fps-scaled VBR ceiling (`_rate_cap_args`/`_TIER_BPP`)
— constant-quality NVENC has no size anchor and a 12s 4K "share" render
came out 123MB; CPU CRF and QSV stay uncapped (they track size
predictably). Tier changes BITRATE only — never
timeline, fps, HDR, or redaction strength. Scan copies + HDR
intermediates stay near-lossless (they feed detection and re-renders).

Encoders are a pre-flight-tested LADDER (`nvenc_available`: h264_nvenc
→ h264_qsv → libx264; `hevc10_encoder`: hevc_nvenc → hevc_qsv →
libx265; `--encoder auto|nvenc|qsv|x264`) — every GPU rung must pass a
tiny real test encode before being trusted, so a missing driver
degrades loudly to CPU. All four vargs sites (render, render_hdr,
normalize_vfr sdr copy + VFR-HDR intermediate) carry qsv branches.
onnxruntime sessions come from `_ort_session`: CUDA > OpenVINO
(AUTO:GPU,CPU device, with a plain-provider retry for option-name
drift) > DirectML (the Windows installer — `DmlExecutionProvider` on any
DirectX 12 GPU, NVIDIA/AMD/Intel; the session gets mem-pattern off +
sequential exec, which DirectML requires) > CPU; `OPENSCRUB_CPU_DNN=1`
forces CPU. The Windows PyInstaller build swaps stock onnxruntime for
`onnxruntime-directml` (`windows/build_installer.bat`; module name is
still `onnxruntime`, so the spec's `collect_all` bundles it +
DirectML.dll); `install.py`'s `step_directml` does the same swap for
from-source Windows installs. This GPU-accelerates every ONNX detector
on Windows — plates, person/seg, ONNX OCR, and the SCRFD face model —
with per-node CPU fallback. The tiny default YuNet face model + SFace
grouping stay on OpenCV DNN CPU (fast already; not worth a hand-rolled
decode). The two Docker images are UNCHANGED (CUDA uses onnxruntime-gpu,
Intel uses onnxruntime-openvino).

OpenCV DNN device: the stock opencv-python wheel is CPU-only, so YuNet
(the zero-setup default) + CenterFace + SFace grouping run on OpenCV DNN
CPU. `cuda_dnn_available()` (gated on
`cv2.cuda.getCudaEnabledDeviceCount()>0`, overridable via
`OPENSCRUB_CPU_DNN=1`) drives `_make_yunet`/`_make_sface`/
`_apply_cuda_dnn`, which push those nets to `DNN_TARGET_CUDA` when a
CUDA-built OpenCV + GPU are present (the CUDA Docker image, once it FROMs
the opencv-cuda base). CPU builds are byte-identical to before — the GPU
path is purely additive. Video frame DECODE stays on the CPU either way.
EXCEPTION — the optional **SCRFD** ONNX face model: when the runtime has
no CUDA-built OpenCV but DOES have an onnxruntime GPU provider
(`_ort_gpu_available()`: OpenVINO on Intel, CUDA, or **DirectML** on the
Windows installer), `FaceDetector` loads SCRFD through `_ort_session`
instead of OpenCV DNN, so the strongest face model GPU-accelerates on
Intel iGPUs/Arc via OpenVINO AND on any DirectX 12 GPU (NVIDIA/AMD/Intel)
on Windows via DirectML — the same path that already gives Intel GPU
plates/person/OCR. The
routing is per-model and self-testing: `self.ort` (onnxruntime) vs
`self.net` (OpenCV DNN) is chosen at load; a fixed-input-shape model
(CenterFace rejects onnxruntime's arbitrary blob dims) fails the
zero-blob self-test and falls back LOUDLY to OpenCV DNN, never losing
the model. `_forward(blob)` hides which backend ran; the CenterFace/
SCRFD decoders are byte-identical downstream. The CUDA image is
UNCHANGED (it has CUDA-built OpenCV, so `cuda_dnn_available()` short-
circuits the onnxruntime route), and model SELECTION is unchanged —
Intel users still pick any registered face model (SCRFD included).

Lazy loading: `run_scan` loads ONLY what the selected categories need —
`text_cats = cats - {face, plate}`. No text cats → no OCR engine, no
PhiMemory, detector-only scan (loud log line, plus the scan-count log
says "detector scans"); no `name` → no NameDetector/spaCy (`namer` is
None; `detect_phi` and the recall path guard for it). Keep new
text-pipeline features behind these gates.

OCR engine (`make_ocr(engine, device)`, `--engine auto|paddle|onnx|
tesseract`, default `auto`) — reads text so `detect_phi` can classify
PII (SSN/name/email/…). THREE backends under `OcrBackend`
(returns `[(text,(x1,y1,x2,y2),conf),…]`):
- `PaddleBackend` — the `paddleocr` package; GPU only via
  `paddlepaddle-gpu` (CUDA). Installed ONLY in the CUDA image.
- `OnnxOcrBackend` — PP-OCRv6 small **det+rec** (v5 mobile before
  v1.0.101) as ONNX through `_ort_session`
  (CUDA→OpenVINO→CPU). Same model FAMILY as PaddleBackend (which picks
  the larger v6 medium), but NO paddlepaddle dep, so it **GPU-accelerates on Intel
  iGPUs/Arc via OpenVINO** (and NVIDIA via CUDA). (The CUDA image leaves
  paddleocr unpinned, so a new build can carry newer models: 3.8.0 picks
  PP-OCRv6.) Det reuses the
  `TextRegionDetector` preprocessing + `_decode_db` (with a TIGHT
  `pad_frac=0.12` — rec wants the line, not a blur margin); rec resizes
  the crop to H=48, normalizes BGR to [-1,1], and greedy-CTC-decodes
  (`_ctc_greedy_decode`, pure/unit-tested) against the 18710-class vocab
  (blank@0 + 18708 dict chars@1..18708 + space@18709; dict parsed from
  the pinned `inference.yml`). Output shape is IDENTICAL to
  PaddleBackend (line detect → per-word boxes), so
  `detect_phi` is unchanged downstream. Models `PPREC_URL`/`_SHA256` +
  `PPREC_YML_URL`/`_SHA256`, auto-downloaded + sha256-pinned like YuNet,
  prefetched in the CPU + Intel images.
- `TesseractBackend` — CPU, the always-available fallback.
`auto` order: PaddleBackend first (so the CUDA image keeps GPU
PaddleOCR — it's the only build that installs `paddleocr`), else
`OnnxOcrBackend` (the default on Intel/CPU/Windows — better than
Tesseract AND GPU-accelerated on Intel), else Tesseract. Every step
`_ocr_selftest`s and degrades LOUDLY, so a broken GPU/OpenVINO path
never crashes a scan — worst case is CPU OCR, ultimately Tesseract.
NVIDIA keeps `paddlepaddle-gpu`: it runs the larger v6 medium models,
which their authors score ~2 points above small. YOLO26-OCR was evaluated
(2026-12) and NOT adopted: most accurate on clean text, but it needs torch +
the AGPL ultralytics package (no ONNX export), split API keys at
underscores (1/30 caught) and took ~17 s/frame on CPU.

Per-frame detection blocks (dense faces, plates) live inside the frame loop
in `run_scan`, AFTER the frame read and the detection-window check. The zone
lookups (`plate_zone_px`, `face_zone_px`) must stay AFTER `zones_px` is
defined — there was a real UnboundLocalError from ordering once.

## Web app (openscrub_web.py)

- Mobile fit rule: the page must NEVER scroll horizontally. Every CSS
  grid track is `minmax(0,1fr)` (never bare `1fr` — the implicit `auto`
  minimum lets one wide child, e.g. a `white-space:pre` select in the
  Advanced grid, blow the track past a phone viewport; this was a real
  56px overflow on iPhone), `select{max-width:100%}`, and
  `html,body{overflow-x:clip}` as the regression guard. Verified at
  320/375/390/430px across editor + advanced + settings views.
- ONE page: `PAGE` is COMPOSED at import time — `zones_ui.ZONES_PAGE` is
  the shell (Scan Setup editor on top) and openscrub_web.py fills its
  `%%MARKER%%` slots: `APP_CSS` (dark restyle of the app sections),
  `JOBS_HTML` (jobs list + `#detail`), `SETTINGS_HTML` (settings view,
  shown via `#settings` hash + header gear), `FOOT_HTML`, and `APP_JS`
  (jobs/review/settings JS as a SECOND `<script>` — both scripts share
  the global lexical scope, so top-level `const` names must be unique
  across the two; the box editor's timeline painter is `beTLDraw`
  because the editor owns `tlDraw`). `/zones` redirects to `/`. The
  header logo/favicon are **base64-embedded** (`LOGO_URI`/`WORDMARK_URI`/
  `FAVICON_URI` constants) so they can never 404. `assets/` still ships
  for GitHub/social use. The app sections are wrapped in `#appzone`/
  `#settingsview` — APP_CSS scopes its button/input/h2 overrides to
  those ids so editor styling stays untouched.
- JOB WORKER (one thread, `worker()`): NOTHING may end its loop. A real
  iPhone job froze at "scanning" with an empty log, Cancel ignored, every
  later job queued forever: iOS Safari reported the engine `<select>` as
  value "", `--engine ''` is an invalid argparse choice, argparse called
  sys.exit, and the SystemExit silently killed the worker THREAD (threads
  swallow SystemExit — no traceback). v1.0.89 defenses, all pinned by
  tests: `_sanitize_argv` repairs every single-value option against the
  engine parser's OWN choices/types (invalid choice or non-finite number →
  parser default + a "NOTE: setting … is not valid" log line);
  build_args overrides `parser.error`/`exit` to raise ValueError (job
  fails, loudly); `_run_job` catches BaseException; `check_worker`
  watchdog (5s) fails the orphaned job and restarts a dead worker.
  Queue entries are (jid, action, gen) via `enqueue()` — Cancel of a job
  the worker is NOT running (queued or orphaned) marks it cancelled at
  once and bumps `qgen`, so the stale entry is skipped and a Retry runs
  exactly once. Job options persist as `options.json` in the job dir so a
  report-less job rehydrates with its ORIGINAL settings for Retry.
  Client half: startScan resets any select with selectedIndex<0 to its
  defaultSelected option. Never add a sys.exit path reachable from a job.
- REQUEST PATHS (CodeQL py/path-injection): every route that turns a
  request value into a filesystem path calls `server_path_error` AND
  repeats its single-`startswith` containment guard INLINE before the
  first filesystem call — CodeQL's barrier analysis is function-local and
  only credits that exact shape. Today: `server_video`, `waveform`,
  `create_job` (its server-path `getsize`, code-scanning #21, fixed
  v1.0.88; test_server_path_intake_guard_precedes_size_lookup pins the
  ordering). A new route that touches a request path must do the same.
- `ASSET_DIR` = `<script dir>/assets`; `SCRIPT_DIR` = script dir (LICENSE
  lives there).
- Jobs live in `openscrub_jobs/` next to the script. On startup there is a
  ONE-TIME migration renaming a legacy `phi_blur_jobs/` dir if present —
  **the literal string "phi_blur_jobs" is deliberate; do not "fix" it.**
- Detection models panel (face + plate): `/api/models/<kind>` (+
  `/<mid>/download`, `/download_status`, `/select`). Selection persists in
  `model_select.json` (data root); build_args passes the selected file as
  `--face-model`/`--plate-model` (missing file → engine default ladder).
  Old `/api/plate_models*` routes remain as aliases. A model shows a
  Download button only if its registry `download_url` is real. New models
  are picked up on the next job (detector instantiated per run).
- Detection-quality tiers (`QUALITY_TIERS` + `/api/quality_tier`,
  Settings card ABOVE the models panel): one click maps to per-kind
  model selections — fast = built-in YuNet + yolo11n-seg + t-640 plate;
  balanced = centerface + rf-detr-seg-nano + t-640; accurate = centerface
  + rf-detr-seg-nano + s-608. Apply runs in a background thread that downloads
  any missing model FIRST and only then writes that kind's selection
  (fail closed — a failed download leaves the previous selection
  pointing at a file that exists). UI shows scan-time multiples +
  accuracy staging beside each tier and "Custom" when manual picks
  match no tier; SCRFD is NEVER auto-selected (non-commercial license —
  manual pick only, noted in the card footer).
  test_quality_tiers_align_with_registries pins every tier id to a real
  registry entry with a real download_url.
- Plate threshold (Advanced "Plate threshold", `pthr` -> options
  `plate_threshold`, empty -> null): build_args clamps it via
  `_plate_threshold` to 0.05-0.95 (>=1 detects nothing = silent
  fail-open), garbage -> 0.35; run_scan logs a loud trade-off NOTE when
  it's above the 0.35 default. Added after a fork user saw hands/labels
  flagged as plates with no web control (issue #21).
- Person threshold (Advanced "Person threshold", `psthr` ->
  `person_threshold`, v1.0.102): same clamp via `_threshold`; it also
  drives screens and turned heads.
- HELP TIPS: every Advanced control has a `<span class="qm" data-tip=…>?`
  (test_every_advanced_setting_has_a_help_tip enforces it — a new
  Advanced setting needs one). data-tip text must contain no double
  quotes. `qmPlace` (APP_JS) keeps the bubble on screen via --qw/--qx
  and flips it below (`.below`) near the viewport top; the click handler
  preventDefault()s so a "?" inside a checkbox label opens the tip
  instead of ticking the box. The old "dense faces" checkbox was REMOVED
  in v1.0.93 (a no-op: faces are always per-frame when selected);
  build_args still honours `dense_faces` in old saved job options and
  the CLI keeps `--dense-faces`.
- SCAN OPTIONS INTAKE (PR #25, Tuomas Aho, v1.0.97): create_job parses
  the multipart `options` field and answers JSON 400 "Scan options must
  be a JSON object." for malformed JSON, over-deep nesting / oversized
  ints (ValueError/RecursionError) and any non-object value — BEFORE a
  job dir, input copy or queue entry exists. Omitted options still mean
  {}; unknown keys pass through (build_args ignores them).
- EXPORTS / SAVE AS (PR #24, Tuomas Aho, v1.0.97): `export_filenames(job)`
  is the ONE source of the download names (real container extension) for
  /download, /report and job_public's `download_name`/`report_name`.
  Where `showSaveFilePicker` exists (Chromium, secure origin) the done
  view offers "Save … as…" (picker opened synchronously in the click,
  fetch streamed into the FileSystemWritable with backpressure, progress/
  rate/ETA, Content-Length mismatch = failure, bound to the clicked job
  id) plus a small direct-download link. WITHOUT the picker (Safari,
  Firefox, every iPhone) Download MUST stay a full button — it is the
  only way out (maintainer follow-up; the PR had shrunk it to a 12px link;
  test_download_stays_a_button_without_save_picker). The "Ask where to
  save each file" hint is hidden on iOS/iPadOS (`IOS_LIKE`; no such
  setting there). The best-effort reminder stays under the exports.
- HDR render cleanup (`render_hdr` → `cleanup_partial`, PR #23 by Tuomas
  Aho, v1.0.97): on cancel or an encoder failure it closes BOTH pipes
  (decoder stdout and encoder stdin) before terminate+wait — the decoder
  pipe used to stay open while the exception traceback held it, leaking
  a pipe per cancelled/failed HDR render in the long-running server.
  NOTE tests/test_hdr_decoder_cleanup.py's success test locates the
  `enc.stdin.write` line by parsing render_hdr's source: restructuring
  that call means updating the test.
- test_track_person_size_jump_handoff asserts GEOMETRY (post-occlusion
  samples exist and never adopt the 2.7x look-alike box), not the
  "refused a … size jump" log line — that line is only emitted when the
  track is not `held`, so it is frame-timing dependent (PR #23).
- Progress ETA is computed SERVER-side per STAGE
  (`WebCallbacks.progress`): whole-stage average rate + a light EMA on
  the published seconds (`eta` in the job JSON; cleared on stage change,
  finish, cancel and error — a dead job must not show "~N left"). Each
  stage runs at its own real speed, so the old client extrapolation
  across the stitched progress bar lurched at every phase boundary. The
  client prefers `j.eta` and keeps bar-movement extrapolation only as a
  fallback for rehydrated jobs, with its history reset on phase change.
  Progress rounds to 5 decimals — 3 quantized the bar frozen for 30s+
  stretches on long scans, which also blanked the old ETA entirely.
- Server: cheroot with `BuiltinSSLAdapter` (self-signed or user cert), Flask
  dev server fallback if cheroot missing. `ssl_ctx` is a `(cert, key)` tuple.
  `RedirectingTLS` peeks the first byte to 301 plain-HTTP → https, but the
  peek MUST be non-blocking (`select` 0.1s) and the handshake bounded
  (`settimeout(4)`): cheroot calls `ssl_adapter.wrap` on its SINGLE accept
  thread, so a blocking peek there wedges ALL new connections — normal
  Safari's speculative preconnects starved the pool and the page reload-
  looped (Private mode has no preconnect, so it worked). numthreads=64 for
  headroom past one browser's ~6 connections. HTML is served `no-store`
  (not just `no-cache`) so iOS Safari can't run stale inlined JS after an
  update — a fix that only worked in Private mode was the tell.
- Self-update: `/api/update_check` (6h-cached PyPI poll, offline-silent),
  `/api/update_run` (409 while any job is queued/running), `/api/update_status`.
  IN CONTAINERS (`_in_container()`: OPENSCRUB_IN_DOCKER env — set by all
  three Dockerfiles — or /.dockerenv or /run/.containerenv) the notice is
  INFORM-ONLY: update_check returns can_update=false, the footer shows
  "pull the new image to update" as plain text, and update_run refuses
  with the pull instruction — the in-place updater would write into the
  ephemeral container and silently vanish on recreate.
  Footer shows the version via the `%%VERSION%%` placeholder replaced at
  serve time in `index()` — never hardcode a version in PAGE again (the
  v4.2.0 footer went stale once already). Updates need a server restart.

## The 14-category alignment rule (easy to break!)

The category list (14 now) exists in TWO places that must stay identical:
1. `openscrub.py` — argparse default `"name,dob,phone,ssn,email,address,card,apikey,ipaddr,plate,face,person,qrcode,screen"`
   ("mrn" is RETIRED from the defaults and from the whole UI — regex
   detection is custom-categories only now. The engine machinery stays:
   CLI `--categories ...,mrn --mrn-regex PAT` still works, review CATDN
   still displays legacy "mrn" detections as "regex", and BUILTIN_CATS
   still reserves the id so a custom category can't claim it.)
2. `zones_ui.py` — `const CATS={...}` color map in ZONES_PAGE (the app's
   only JS category list since the homepage checkbox grid was retired;
   `CATDN` in APP_JS keeps display names for review headings)

When adding a category, update both + the `IMMEDIATE` set if it needs
no confirmation delay. Verify alignment:
`grep -o 'name,dob[^"]*' openscrub.py` vs the CATS map keys. In the
CATS map `person`/`qrcode`/`screen` sit BEFORE the `face:"#ec4899"` anchor — customs still
land right after face.

USER-DEFINED categories (custom_categories.json in the data root) are
separate from this rule: managed on the Scan Setup page (add/remove via
/api/custom_cats; adding reloads the page because colors are injected
server-side, anchored on `face:"#ec4899"` in ZONES_PAGE — keep that
literal stable; customs land between it and the `ignore` pseudo-class).
They ride every job argv as `--custom-regex id=pattern`; the engine
activates only ids present in --categories.

The zones page also has an `ignore` pseudo-class (never-blur zones,
color #334155): NOT a detection category. Ignore zones are GLOBAL (not
per-window) and win any overlap with detection zones at the engine
level: `--windows` JSON carries them in its `ignore` key →
args.ignore_regions (always applied — independent of use_zones), and
in_ignore_region also gates dense faces/plates.

## Verification workflow (do this after every change)

```
python -c "import ast; ast.parse(open('openscrub.py').read())"   # each edited .py
# JS check: extract the <script> from the EVALUATED page, not the file text —
# PAGE is a normal (non-raw) Python string, so \n in source JS becomes a real
# newline when served and can break string literals (the v1.0.6 jobs bug):
#   PAGE now holds TWO <script> blocks (editor + app) sharing one global
#   scope — join them so duplicate top-level declarations are caught too:
#   python -c "import openscrub_web as w, re; open('/tmp/p.js','w').write('\n'.join(re.findall(r'<script>(.*?)</script>', w.PAGE, re.S)))" && node --check /tmp/p.js
python -m pytest -q          # 255 tests (test_openscrub.py + tests/), all green
python -m build          # FULL build (sdist->wheel), NEVER just `-w`:
                         # the wheel is built FROM the sdist in CI, so any
                         # file the wheel force-includes must be in the
                         # sdist include list too (v1.0.2 failed on this)
```
For engine changes, also run a real render on a small synthetic video and
check the report JSON. For web changes, boot the server and hit the routes.
After multi-part string replaces, `grep` to confirm every edit actually
landed — partial silent misses have happened repeatedly.

## Brand / assets

- Canonical badge: `assets/badge_master.png` (hexagon, bucket-hat figure,
  mosaic face + red corner brackets), cut from the full-bleed key art in
  `assets/social_preview_master.png` (navy background keyed to alpha),
  then Real-ESRGAN x4-upscaled to 1628x1848 so every icon size is a
  downscale. When new key art arrives: re-cut the badge, AI-upscale it
  ~4x, replace both masters, re-run make_icons, and re-embed the web
  header/favicon base64 (icon-32 → the `<link rel="icon">` data URI,
  icon-128 → the `<header>` img data URI in openscrub_web.py).
  Alternate blur+box style preserved.
- `social_preview.png` is `social_preview_master.png` resized to 1280x640
  by make_icons; the composited badge+wordmark layout is only a fallback
  when no master exists.
- Wordmark: typeset Poppins Bold (fonts in `assets/fonts/`, OFL). "Open"+"ub"
  sharp, "Scr" Gaussian-blurred at alpha 168, red corner brackets.
  **Never ask an image generator for wordmark text — it reliably mangles
  letterforms. Badge art = AI; wordmark = typesetting.**
- Regenerate everything: `python tools/make_icons.py` and
  `python tools/make_wordmark.py`.
- All icon sizes (including 512/1024) are now downscales of the 1628px
  AI-upscaled badge master — no soft upscaling remains in the pipeline.

## Releasing

1. Bump `VERSION` in `openscrub.py` (pyproject reads it dynamically).
2. Commit, `git tag vX.Y.Z`, push the tag.
3. GitHub → Releases → draft release on that tag → Publish.
4. `.github/workflows/publish.yml` builds and publishes to PyPI via Trusted
   Publishing (environment name `pypi` — must exist in repo settings and
   match the PyPI pending publisher exactly). First publish claims the name.
5. `.github/workflows/windows-installer.yml` builds the native installer on
   a Windows runner (same `windows\build_installer.bat` as a local build)
   and attaches `OpenScrub-Setup-<version>.exe` to the release automatically
   — no manual exe build or upload needed. It also uploads a version-less
   `OpenScrub-Setup.exe` copy so the permanent URL
   `.../releases/latest/download/OpenScrub-Setup.exe` always serves the
   newest installer (the openscrub.app Download button points at it).

## Hard rules

- This is a privacy tool: **fail closed.** Over-blur beats under-blur;
  unverified models are rejected loudly, never run silently.
- No real personal data, names, or client/organization-identifying
  examples in any committed file. Test data is synthetic.
- Keep the human-review step prominent in any UX change; "best-effort
  redaction — always review output" is a product principle, not a disclaimer.
- Report JSON format is a compatibility surface (review UI + rehydration
  read it); extend, don't break.
- If `CLAUDE.local.md` exists in the working directory, read it — it holds
  private deployment context that must not be committed.
