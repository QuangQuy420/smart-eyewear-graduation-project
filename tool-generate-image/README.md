# tool-generate-image

Synthetic face-shape training images for the tttn face-shape model (`ml/face-shape/`), made
through **Gemini web** (free, your own Google login). Main use: fill the DIAMOND gap (155 real
images, below the 200 minimum in `ml/face-shape/reports/dataset/dataset_card.md`). The Playwright engine in
`gemini/` is copied from `~/mpact/tool-generate-image` (originally `~/projects/nghe990/gemini/`).

Local-only helper: not part of any service, not in docker compose.

## How it works
1. `login.py` opens Chromium with a persistent profile (`.gemini-profile/`). You log in once; the
   session is reused.
2. `generate.py` opens a fresh Gemini tab per row (temporary chat, "Create image" tool on), pastes
   a portrait prompt built from the face-shape rules in `ml/face-shape/docs/labeling-checklist.md`,
   waits for the image, downloads it and checks it with Pillow.
3. Each download is centre-cropped to a square (default 768px JPEG) and saved in a class folder
   (`<out>/DIAMOND/<id>.jpg`) — the same "parent folder = label" layout the dataset manifest reads.
   `images.json` records the prompt each image was made from, so a re-run only makes missing or
   changed images.

## Quick start
```bash
cd tool-generate-image
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt && playwright install chromium
python login.py                                                         # once
python make_faces_csv.py --shape DIAMOND --count 250 --out faces/diamond.csv
python generate.py faces/diamond.csv --out output/synthetic --dry-run
python generate.py faces/diamond.csv --out output/synthetic --headless
```

## Making the CSV
`make_faces_csv.py` writes `--count` varied fictional people (seeded: same command, same CSV) for
one face shape. Run it on an existing CSV to add rows: kept rows and their images stay valid.

## Faces CSV
| column | required | example |
|---|---|---|
| `id` | yes (lower-case, digits, `-`) | `diamond-001` |
| `face_shape` | yes | `DIAMOND` (or OVAL, ROUND, SQUARE, HEART, OBLONG) |
| `gender` | no (`--gender`, default woman) | `woman` |
| `age` | no (`--age`, default 28) | `31` |
| `ethnicity` | no | `East Asian` |
| `look` | no | `auburn hair in a tight bun, light freckles` |

## Output (`--out`)
```
DIAMOND/<id>.jpg           image, in its class folder
sources/<id>.png           raw Gemini download (re-crop with --size, no new call)
images.json                manifest
<csv stem>.images.csv      CSV + image_file column
```

## Options
`--regen diamond-003,diamond-010` remake some · `--force` remake all · `--size 768` ·
`--headless` · `--dry-run` · `-v`. Timing knobs: `.env.example`.

## Notes
- `.gemini-profile/` = your Google cookies. It is git-ignored; never share it.
- Gemini's page changes without notice. If it breaks, update `gemini/selectors.py`.
- This tool does not add images to the dataset. Feeding them into `ml/face-shape/` (a new source
  in `config.yaml`) is a separate step.
- Claude skill: `.claude/skills/generate-face-images/SKILL.md` at the repo root.
- Progress, decisions and next steps: `CONTEXT.md`. Quality check: `checks/check_faces.py`.
