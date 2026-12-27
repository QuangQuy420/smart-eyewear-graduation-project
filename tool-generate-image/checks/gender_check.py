"""Predict gender/age (InsightFace buffalo_l genderage) for every image in the final face-shape dataset.

Run with the ml/face-shape venv (~17 min on CPU for ~4,900 images); writes one CSV row per image:
    cd ml/face-shape && .venv/bin/python ../../tool-generate-image/checks/gender_check.py /path/to/gender.csv
genderage misreads short-haired women as men: look at the "M" images before trusting the counts.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from insightface.app import FaceAnalysis
from PIL import Image

ML = Path("/home/quypq/projects/tttn/ml/face-shape")
out_path = Path(sys.argv[1])

splits = pd.read_csv(ML / "data/datasets/full-real/processed/splits.csv", dtype=str)
sources = pd.read_csv(ML / "data/datasets/full-real/interim/sources.csv", dtype=str)[["image_id", "path", "source"]]
df = splits.merge(sources.drop_duplicates("image_id"), on="image_id", how="left")

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection", "genderage"])
app.prepare(ctx_id=-1, det_size=(640, 640))

with out_path.open("w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["image_id", "label", "split", "source", "path", "gender", "age", "det_score"])
    for n, row in enumerate(df.itertuples(index=False), start=1):
        gender, age, score = "", "", ""
        try:
            rgb = np.asarray(Image.open(ML / row.path).convert("RGB"))
            faces = app.get(np.ascontiguousarray(rgb[:, :, ::-1]))
            if faces:
                face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                gender, age, score = ("M" if face.gender == 1 else "F"), int(face.age), f"{face.det_score:.2f}"
            else:
                gender = "NOFACE"
        except Exception as exc:  # unreadable image: keep going
            gender = f"ERROR:{type(exc).__name__}"
        writer.writerow([row.image_id, row.label, row.split, row.source, row.path, gender, age, score])
        if n % 250 == 0:
            print(f"{n}/{len(df)}", flush=True)
print("done", flush=True)
