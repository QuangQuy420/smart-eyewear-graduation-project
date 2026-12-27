"""Check generated face images with the face-shape pipeline: filters, key features vs real classes, SVM.

Run with the ml/face-shape venv (it has mediapipe, sklearn, the real features table):
    cd ml/face-shape && PYTHONPATH=../../face-processing-service:src .venv/bin/python \
        ../../tool-generate-image/checks/check_faces.py ../../tool-generate-image/output/synthetic/OVAL/*.jpg

The expected class is the image's parent folder. Per image it prints the MediaPipe filter result
(yaw <= 20 deg, cheekbone width >= 80 px, one face), key features, the nearest real-class median
and the deployed SVM's top-3; the summary lists WEAK images (expected class in neither the
nearest-median top 2 nor the SVM top 2). The SVM has macro-F1 ~0.49, so treat it as a hint and look
at WEAK images yourself before deleting them.
"""
import sys
from pathlib import Path

import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image

from app.ml.face_features import FEATURE_NAMES, LandmarkIdx, compute_features, head_pose_from_matrix, normalize, to_pixels

ML = Path("/home/quypq/projects/tttn/ml/face-shape")
MODEL = Path("/home/quypq/projects/tttn/face-processing-service/models/face_shape/v2-full-real-20261005-svm/model.joblib")
KEY = ["lw_ratio_ext", "forehead_cheek", "temple_cheek", "jaw_cheek", "chin_jaw", "chin_angle", "jaw_angle_mean"]

real = pd.read_parquet(ML / "data/datasets/full-real/processed/features.parquet")
med = real.groupby("label")[KEY].median()
print("Real-data medians per class:")
print(med.round(3).to_string(), "\n")

landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
    mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ML / ".cache/face_landmarker.task")),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=2,
        min_face_detection_confidence=0.5,
        output_facial_transformation_matrixes=True,
    )
)
model = joblib.load(MODEL)
model = model.get("model", model) if isinstance(model, dict) else model
classes = list(model.classes_)
summary = []  # (name, expected, filters_ok, nearest top-2, svm top-2)

for path in sys.argv[1:]:
    rgb = np.ascontiguousarray(np.asarray(Image.open(path).convert("RGB")))
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    name = Path(path).stem
    if len(res.face_landmarks or []) != 1:
        print(f"{name}: faces={len(res.face_landmarks or [])} -> REJECT")
        summary.append((name, Path(path).parent.name, False, [], []))
        continue
    h, w = rgb.shape[:2]
    lm = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float32)
    px = to_pixels(lm, w, h)
    cheek_px = float(np.linalg.norm(px[LandmarkIdx.CHEEKBONE_R] - px[LandmarkIdx.CHEEKBONE_L]))
    yaw, pitch, roll = head_pose_from_matrix(np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64))
    feats = compute_features(normalize(px, align_roll=True))
    x = pd.DataFrame([[feats[f] for f in FEATURE_NAMES]], columns=FEATURE_NAMES)
    proba = model.predict_proba(x)[0]
    top = sorted(zip(classes, proba), key=lambda t: -t[1])[:3]
    # Nearest class by z-scored distance on the key features (real-data class medians).
    std = real[KEY].std()
    dist = (((med - pd.Series({k: feats[k] for k in KEY})) / std) ** 2).sum(axis=1) ** 0.5
    expected = Path(path).parent.name
    same = real[real.label == expected] if expected in med.index else real
    pct = {k: (same[k] < feats[k]).mean() * 100 for k in ("forehead_cheek", "jaw_cheek", "chin_angle")}
    ok = abs(yaw) <= 20 and cheek_px >= 80
    print(f"{name}: yaw={yaw:.1f} cheek_px={cheek_px:.0f} filters={'OK' if ok else 'REJECT'}")
    print("   " + "  ".join(f"{k}={feats[k]:.3f}" for k in KEY))
    print(f"   percentile inside real {expected}: " + "  ".join(f"{k}={v:.0f}%" for k, v in pct.items()))
    print("   nearest class medians: " + ", ".join(f"{c}={d:.2f}" for c, d in dist.sort_values().items()))
    print("   SVM: " + ", ".join(f"{c}={p:.2f}" for c, p in top))
    summary.append((name, expected, ok, list(dist.sort_values().index[:2]), [c for c, _ in top[:2]]))
landmarker.close()

print("\n== Summary ==")
print(f"{len(summary)} images, {sum(s[2] for s in summary)} pass the pipeline filters")
print(f"nearest median = expected: {sum(s[3][:1] == [s[1]] for s in summary)}; "
      f"SVM top-1 = expected: {sum(s[4][:1] == [s[1]] for s in summary)}")
rejected = [s[0] for s in summary if not s[2]]
weak = [s[0] for s in summary if s[2] and s[1] not in s[3] and s[1] not in s[4]]
print("REJECT (filters):", ", ".join(rejected) or "none")
print("WEAK (look at these):", ", ".join(weak) or "none")
