# Session context — synthetic face-shape images (read this first)

Last updated: 2026-10-17 (evening; paused by the user, continue next day). Handoff note for a new Claude session: read this file, then the skill
`.claude/skills/generate-face-images/SKILL.md` (repo root), and continue from **Next steps**.
The user talks in Vietnamese; reply in Vietnamese.

## Goal
Make synthetic training images for the face-shape model in `ml/face-shape/` with Gemini web:
1. **Fill DIAMOND** — the real dataset has 155 DIAMOND images (117 train) vs ~950 for every other
   class (`ml/face-shape/reports/dataset/dataset_card.md`).
2. **Add men to every class** — the real data has no men outside DIAMOND (see Findings), so the
   model is not trained for male customers.

Target (user decision): **150 synthetic men per class for all 6 classes**, plus women in DIAMOND.

## Folder
`tool-generate-image/` at the repo root, copied from `~/mpact/tool-generate-image` (soccer
headshot tool) and adapted. The user git-ignores this folder. Do not move it into `ml/`.
- `generate.py` — CSV → one Gemini image per row → `output/synthetic/<CLASS>/<id>.jpg`
  (+ `sources/<id>.png`, `images.json` manifest, `<csv>.images.csv`). Skips images whose prompt
  is unchanged. Options: `--dry-run`, `--headless`, `--regen id1,id2`, `--force`,
  `--accept-current` (after a prompt change, keep existing images; no Gemini call).
- `make_faces_csv.py` — seeded generator of varied fictional people per shape:
  `--shape OVAL --count 150 --men 150 --out faces/oval.csv`. Extends an existing CSV, never
  changes existing rows. Men always "clean-shaven with no beard or moustache"; hair colour
  matches the ethnicity; no skin-tone words; no loose shoulder-length hair.
- `faces/*.csv` — one CSV per class (see State).
- `checks/check_faces.py` — quality check of generated images (run with the ml venv, see below).
- `checks/gender_check.py` + `checks/gender_2026-10-16.csv` — gender of every real dataset image.
- `login.py` — multi-account (user asked for it 2026-10-17, replacing the earlier "no"): each run
  saves one Google account as `.gemini-profiles/profile-N` (next free N; `--profile N` re-logs one).
  Cookies — never print/commit/copy. `generate.py` rotates through the profiles: on quota
  exhaustion it writes the time to `.gemini-profiles/quota.json` and moves to the next profile;
  a profile that ran out < 2 h ago is skipped, after that it is probed again (cheap). `--wait`:
  when every profile is out, sleep until the first cooldown ends and go round again until all
  images are made (user request 2026-10-17). Login check waits 30 s for the prompt box (some
  accounts render >10 s); a profile whose page is not recognised is skipped, not fatal. The old
  `.gemini-profile/` was moved to `profile-1` (marked out of quota 2026-10-17 10:24 UTC).

## State (2026-10-17)
| CSV | rows | made | to make |
|---|---|---|---|
| `faces/diamond.csv` | 150 men + 122 women | **272 — done**, all reviewed | 0 |
| `faces/oval.csv` | 150 men | **150 — done**, all reviewed | 0 |
| `faces/round.csv` | 150 men | **150 — done**, all reviewed | 0 |
| `faces/square.csv` | 150 men | **150 — done** (fs3), all reviewed | 0 |
| `faces/heart.csv` | 150 men | **150 — done** (look variant A), all reviewed | 0 |
| `faces/oblong.csv` | 150 men | **150 — done**, all reviewed | 0 |

Total to make: **0** — all 6 classes done (HEART: 26 images still > 2.2 from the HEART median, see notes). Gemini quota ≈ **43–55 images per account per day** (runs: 55, 52, 51, 43).
- The 49 DIAMOND images were made with prompt `fs1` and accepted under `fs2` (`accepted_from`
  in `images.json`). All pass the pipeline filters.
- Deleted as weak (looked OVAL/OBLONG, or hair hid the jaw): diamond-010, 025, 026, 027, 047,
  048. Those ids were reused for new rows.
- `PROMPT_VERSION = "fs5"` (2026-10-17): HEART wording made stronger in fs4 and fs5 (wide forehead,
  widow's peak, V chin, "not a long face"). It barely moved the geometry: the same rows give
  almost the same man each version, lw_ratio 1.36–1.42 (real HEART median 1.32), forehead_cheek
  0.71–0.74, nearest median DIAMOND/OBLONG, never HEART. By eye heart-002/003 have a wide forehead
  and narrow chin; heart-001 looks long/OBLONG. Real HEART/DIAMOND/OVAL medians are very close,
  so nearest-median is weak here. User decision: change the CSV looks. Every `heart.csv` row's
  `look` now also has "a broad, high forehead with the hair swept back off it, a slim, delicate
  lower face with slightly hollow cheeks, a small narrow pointed chin, slim build" — test on
  001–003: clearer inverted triangle by eye, jaw_cheek 0.765–0.775 (was ~0.78), forehead_cheek
  ≈ real HEART median; nearest median still DIAMOND (HEART 2nd). Then all 150 run.
- fs3 (2026-10-17): SQUARE wording made stronger than the checklist — with
  fs2 the first 3 SQUARE men were long and lean (lw_ratio 1.35–1.38, nearest median OBLONG/OVAL).
  fs3 square-001/002: wider jaw (jaw_cheek 0.835 vs 0.815), squarer jaw angle (~130°), nearest
  median = SQUARE; length still ~1.36 (men measure ~1.3+ even for ROUND). All DIAMOND/OVAL/ROUND
  images were kept with `--accept-current`. square-003 was also accepted by mistake: next run use
  `--regen square-003` once, and check the first few fs3 SQUARE images again.
- fs2: the DIAMOND wording is stronger than the labeling checklist on
  purpose (with fs1, ~11% came out oval/oblong-like, mostly women over 50). Other shapes still use
  the checklist wording; OVAL men tested 2026-10-17 (146 made over 3 accounts, all pass filters, all look OVAL by
  eye). check_faces flags many men WEAK because their chin_angle is high (squarer chin) vs the
  female-only real medians — expected for men, not a reason to delete. ROUND: 3-image check passed 2026-10-17
  (lw_ratio 1.26–1.31 ≈ real ROUND median; SVM says SQUARE first — same male-chin effect).
  All ROUND pass the filters and look ROUND by eye. SQUARE fs3: 150/150 pass, 141 nearest median
  SQUARE (9 OBLONG/DIAMOND: 033 049 056 057 059 087 092 131 134 — kept, angular jaw by eye).
  OBLONG is still
  **never tested**.

## How a generate run works (what the user expects)
```bash
cd tool-generate-image
.venv/bin/python generate.py faces/oval.csv --out output/synthetic --dry-run    # check prompts
.venv/bin/python generate.py faces/oval.csv --out output/synthetic --headless   # run in background
```
- Run in the background with a log (`> output/<name>.log 2>&1`; `mkdir -p output` first) and
  **stop after the first 3 images of a class that has no reviewed images yet** (all 5 non-DIAMOND
  classes, and the first DIAMOND men). Look at the 3 images (Read the .jpg) and run the check.
  If they match the class, run on; if not, fix the `_SHAPES` wording in `generate.py`, bump
  `PROMPT_VERSION`, run `--accept-current` only if the kept images are still good, and remake.
- Prefer one class per run (one CSV) so each new class gets its 3-image check.
- It runs until "Gemini rate limit hit" (quota used up); finished images are kept. Rerun the same
  command later — it picks the next profile with quota by itself.
- After a run: check every new image, report counts per class, list WEAK ones; delete weak ones
  only after the user agrees (delete `<CLASS>/<id>.jpg`, `sources/<id>.png`, the manifest entry
  and the CSV row — or `--regen` them if the user wants remakes).

## Download note
With a Vietnamese Gemini UI the download button label is "Tải hình ảnh có kích thước đầy đủ
xuống" and is not matched; the tool falls back to canvas extraction, which still gives 1024 px
sources. Harmless; add that label to `image_download_button` in `gemini/selectors.py` only if
canvas extraction starts failing.

## Checking images
```bash
cd ml/face-shape && PYTHONPATH=../../face-processing-service:src .venv/bin/python \
  ../../tool-generate-image/checks/check_faces.py ../../tool-generate-image/output/synthetic/OVAL/*.jpg 2>/dev/null
```
Prints per image: MediaPipe filters (yaw ≤ 20°, cheekbone ≥ 80 px, one face), key features,
nearest real-class median, deployed SVM (`v2-full-real-20261005-svm`) top-3; then a summary with REJECT and
WEAK lists. The SVM is weak (macro-F1 ~0.49) and real class medians are close together, so WEAK
means "look at it", not "delete it". Judge by eye with `ml/face-shape/docs/labeling-checklist.md`.

## Findings that drive the decisions
- **Gender (InsightFace genderage on all 4,923 final images, checked by eye):** OVAL/ROUND/
  SQUARE/HEART/OBLONG are 100% women (niten19; its 31 "male" predictions were all short-haired
  women). DIAMOND has 33 real men (21%), ~18 of them the same actor, many with beards.
- **Learning curve (same SVM, 5 non-DIAMOND classes, real test split):** macro-F1 0.53 @25/class,
  0.57 @100, 0.59 @200, flat to 800. More data of the same kind does not help; label noise and
  the 20 geometric features are the limit. ~100–150 kept images per class is enough for men.
- Synthetic labels are "textbook" shapes from the prompt; they may not match how real faces
  spread. The real test split has almost no men, so synthetic-only evaluation would look too good.
- The small Gemini ✦ mark in the bottom-right corner is fine: the model uses landmark geometry,
  not pixels.

## Next steps
1. OBLONG: review oblong-004…060, then
   `generate.py faces/oblong.csv --out output/synthetic --headless --wait` (3-image check done). Then DIAMOND (men need the 3-image check; women are reviewed).
   HEART last: the user paused it (2026-10-17) — 63 made with the look extra; they look lean/
   gaunt and alike, only 1/60 nearest median HEART (22 have HEART 2nd). Options left: keep and
   prune, or drop "slim build, slightly hollow cheeks" from `look` and remake. Then the next class with the 3-image check (`oblong.csv`,
   then DIAMOND men). Several CSVs can go in one run once each class has passed its 3-image check.
2. Open items to ask the user about (not done):
   - Add the real DIAMOND image `b50128...` (minhquangbui; a diamond outline is drawn over the
     face) to `ml/face-shape/data/datasets/full-real/interim/review/relabels.csv` as `DROP`.
   - Find a small **real** labelled male test set (~20–30 per class) for evaluation only.
3. Feeding the images into the dataset is a separate `/tn-planning` change (not started): a new
   `synthetic` source in `ml/face-shape/config.yaml` + `manifest.py`, **synthetic in train only**
   (val/test stay real), synthetic counts in the dataset card, then
   `make manifest dedup identity landmarks features split card train evaluate`, and evaluate men
   separately. Do not copy images into `ml/face-shape/data/` before that plan.

## User preferences seen in this session
- Keep it simple. (Multi-account rotation was first rejected, then requested on 2026-10-17 to avoid
  logging in after every quota.)
- "Update the plan" / CSV changes: change only what was asked; say what was kept.
- Never commit or push (repo hook blocks it); no formatters.

## 2026-10-18 DIAMOND review notes
- The run killed at session end left a 0-byte `diamond-149.jpg`/`.png`; the generator treats it as
  made, so it needed `--regen diamond-149`. Check `find output/synthetic -empty` after any killed run.
- "short bob tucked behind the ears" hides the jaw sides → face reads OVAL/ROUND. Rows 086 089 134
  192 195 243 changed to "short hair slicked back off the face and behind the ears, the jawline
  fully visible" (086 089 134 are remade automatically because their look changed).
- diamond-127 remade: a white light-stand strip at the left edge.
- Check of 99 new images: all pass filters; nearest median DIAMOND 45, OBLONG 40, OVAL 13, ROUND 1.
  OVAL-nearest ones other than the bob rows look diamond by eye (high cheekbones, narrow chin) — kept.
- 2026-10-18 afternoon: DIAMOND finished (272). Check of the last 128: all pass filters; nearest
  median DIAMOND 58, OBLONG 53, OVAL 17 — OVAL ones look diamond by eye, kept. Remade 159 167 253
  (light stand / window / white strip at the left edge). Remakes 086 089 127 134 149 are fine.
- Only HEART is left (63/150, paused): the user still has to choose keep-and-prune vs. drop
  "slim build, slightly hollow cheeks" from `look` and remake.

## 2026-10-18 HEART prompt research (look variant A, for all 150)
- Real HEART and DIAMOND medians are only 0.65 apart (z-units); even real HEART images are
  nearest-median HEART only 33% of the time (median distance to HEART 1.88). So "nearest = HEART"
  is the wrong bar; use distance to the HEART median ≤ ~1.9 (≤ 2.2 acceptable) plus the eye check.
- What separates HEART in the features: smallest chin_angle (148°, pointed chin), low chin_jaw
  (0.400, narrow chin) and a shorter face than DIAMOND (lw 1.32). Forehead width / widow's peak
  are not measured (landmarks, not hairline). Across the 63 old images, distance to HEART
  correlates with chin_jaw (r 0.78) and length (0.51), not with age.
- Tested 3 look variants × 3 rows in output/_exp (A short face + V chin, B youthful/elfin, C
  upside-down egg). A best (mean distance 1.82 vs 2.47 old for the same rows); B added stubble.
  "full, healthy cheeks" wording (tried first) made the jaw wider — dropped.
- User chose: variant A for all 150 HEART rows (look text in faces/heart.csv). Then prune/remake
  images with distance > 2.2 or a bad look by eye. `output/_review/feats.py` dumps the distances.
- 2026-10-18 evening: all 150 HEART made with variant A. Median distance to HEART 1.86 (old 1.98);
  ≤1.9: 82, ≤2.2: 111. Remade the 39 > 2.2 plus 005 (window) and 068 (white border), kept the
  better of the two versions per id (28 new, 13 old; previous versions in output/_review/heartA_prev).
  Final: median 1.80, ≤1.9: 92, ≤2.2: 124, > 2.2: 26 (mostly Black men — Gemini draws them with a
  longer face and wider chin). All look fine by eye. Per-id distances: output/_review/heart_final_d.csv.

## 2026-10-18 night: weak-image pass over all 6 classes
- "Weak" = distance to the folder's real-class median above the real p75 for that class (OVAL 2.36,
  ROUND 2.52, SQUARE 2.60, OBLONG 2.76, DIAMOND 2.61, HEART 2.44). 140 weak images (32/32/30/19/10/17).
- Each was remade once; kept the better of the two versions (95 new, 45 old; previous versions in
  output/_review/weak_prev). round-081's new version had a white frame → remade again (2.44, OK).
- Edge scan for white borders/strips over all 1022 images: none left.
- Per-image distances: output/_review/all_final_d.csv. Tools: output/_review/feats_all.py.

## 2026-10-18: curated dataset (real + synthetic) — ml/face-shape/data/inputs/curated/
- User asked for one combined folder for training and the teacher report. Real images are COPIED
  (data/inputs/raw untouched), renamed real-<class>-NNN.jpg; synthetic copied as synth-<class>-NNN.jpg.
- 2627 images: real 300 per class (DIAMOND 105) + all 1022 synthetic. Selection rules, counts,
  licences and manifest columns are in curated/README.md. Wired into the pipeline by plan 2026-10-18
  (`make curated`, runs v3-v5; see ml/face-shape/reports/README.md).
- Selection working files: output/_review/real_quality.csv, real_selected.csv.
