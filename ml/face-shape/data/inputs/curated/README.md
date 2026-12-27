# Face-shape dataset — curated (real + synthetic)

Built 2026-10-18. One folder per class; the folder name is the label.

```
curated/
  DIAMOND/ HEART/ OBLONG/ OVAL/ ROUND/ SQUARE/
      real-<class>-NNN.jpg     selected real photos (renamed copies; data/inputs/raw is untouched)
      synth-<class>-NNN.jpg    AI-generated portraits of fictional people
  manifest.csv                 one row per image (see columns below)
  real_excluded_by_eye.csv     real images that passed the measured checks but were dropped by eye
```

## Counts

| Class   | Real | Synthetic | Total |
|---------|-----:|----------:|------:|
| DIAMOND |  105 | 272 (150 men, 122 women) | 377 |
| HEART   |  300 | 150 men | 450 |
| OBLONG  |  300 | 150 men | 450 |
| OVAL    |  300 | 150 men | 450 |
| ROUND   |  300 | 150 men | 450 |
| SQUARE  |  300 | 150 men | 450 |
| **All** | **1605** | **1022** | **2627** |

DIAMOND has only 155 real images in all sources, so it keeps every real image that passed the
checks (105) and gets more synthetic images to balance the class.

## How the real images were selected

Starting pool: the 4,923 images that passed the `ml/face-shape` pipeline (one face, head yaw ≤ 20°,
cheekbone width ≥ 80 px, duplicates removed), from `data/datasets/full-real/processed/features.parquet`.

1. **Image quality:** colour (not greyscale), shorter side ≥ 200 px, file not truncated, and
   sharpness (edge variance) above the 10th percentile of the pool.
2. **Label consistency:** distance from the image's 7 key face measurements (length/width,
   forehead/cheek, temple/cheek, jaw/cheek, chin/jaw, chin angle, jaw angle; z-scored) to the
   median of its own class ≤ the class's 75th percentile (DIAMOND: 90th percentile, too few images).
3. **Random sample:** 300 per class (seed 42), so the set is not biased toward the "most typical"
   faces.
4. **Eye check:** every selected image was looked at; images with text/infographics, an outline
   drawn on the face, glasses, a hand near the face, a child, or a stylised/illustrated look were
   dropped and replaced (`real_excluded_by_eye.csv`).

No cap per person: real images come mostly from celebrity photos, with several photos per person
(34–75 different people per class, see `person_id`). Keep images of one person in the same split
when training (group split by `person_id`).

## How the synthetic images were made

`tool-generate-image/` (Gemini web, one prompt per fictional person from `faces/<class>.csv`):
front-facing head-and-shoulders portrait, plain grey background, hair off the face outline, no
glasses/beard. Every image was checked by the same pipeline filters and by eye. Images far from
their class median (above the real 75th percentile) were remade once and the closer version kept.
Real data has almost no men outside DIAMOND, so synthetic images are mostly men to fill that gap.

## manifest.csv columns

| Column | Meaning |
|---|---|
| `file` | path inside `curated/` |
| `label` | face-shape class |
| `origin` | `real` or `synthetic` |
| `source`, `license` | dataset source and its licence note |
| `original_file` | where the image came from (`data/raw/...` = now `data/inputs/raw/...`, or `tool-generate-image/output/...`); informational only |
| `original_label` | label in the source dataset |
| `source_image_id` | pipeline `image_id` (real) or generator id (synthetic) |
| `person_id` | identity cluster from the pipeline (real only) |
| `gender` | synthetic only (`man` / `woman`) |
| `score_d` | distance to the class median (lower = more typical of the class; real median ≈ 1.9–2.1) |

## Licence notes

- `niten19` (1,500 images): scraped celebrity photos, licence unclear — research / coursework only.
- `kaggle/minhquangbui`, `kaggle/lucifierx`: licence not stated — research only.
- `roboflow/face-shape-real`: CC BY 4.0.
- Synthetic: AI-generated, fictional people (no real person or celebrity look-alike requested).

This folder is used by `make curated` (plan 2026-10-18): `curated-synth` builds `data/datasets/synth/` from the
synthetic rows and `curated-data` builds `data/datasets/{curated-real,curated-real-synth,full-real-synth}/`
(see `reports/README.md`).
