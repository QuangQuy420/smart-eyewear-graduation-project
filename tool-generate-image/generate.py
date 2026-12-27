"""Generate synthetic face-shape training images through Gemini web (tttn face-shape model).

Reads a faces CSV (one row per fictional person), sends one portrait prompt per row to Gemini web
(the Playwright engine in gemini/, copied from ~/mpact/tool-generate-image), and writes:

    <out>/<CLASS>/<id>.jpg     the image, in a class folder (same layout as the raw sources in
                               ml/face-shape/data/inputs/raw/: parent folder name = label)
    <out>/sources/<id>.png     the raw Gemini download (kept, so --size can re-crop for free)
    <out>/images.json          manifest: which prompt each image was made from
    <out>/<csv stem>.images.csv  the CSV plus an image_file column

An image is skipped when its prompt did not change since it was made; --force / --regen make it
again.

Usage:
    python generate.py faces/diamond.csv --out output/synthetic --dry-run
    python generate.py faces/diamond.csv --out output/synthetic --headless
    python generate.py faces/diamond.csv --out output/synthetic --headless --regen diamond-003
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path

from tool_settings import QUOTA_COOLDOWN, list_profiles, load_settings, mark_quota_exhausted, quota_exhausted_at

logger = logging.getLogger("generate")

# Bump when _PROMPT_WRAPPER or _SHAPES changes: every existing image becomes stale.
PROMPT_VERSION = "fs5"

# Class rules from ml/face-shape/docs/labeling-checklist.md (length = hairline to chin,
# width = cheekbone to cheekbone). Keep both in sync.
_SHAPES = {
    "OVAL": (
        "an OVAL face shape: face length about 1.4 times the cheekbone width, forehead slightly "
        "wider than the jaw, softly rounded jaw and chin with no sharp corners"
    ),
    "ROUND": (
        "a ROUND face shape: face length about equal to its width, full cheeks, a rounded jaw "
        "with no visible angle, a soft chin that is not pointed"
    ),
    # fs3: stronger than the checklist wording — with fs2, Gemini drew long, lean faces
    # (length/width ~1.37, OBLONG-like) for men.
    "SQUARE": (
        "a clearly SQUARE face shape: a short, broad face, about as wide as it is long (not long, "
        "not lean); the forehead, cheekbones and jaw are all about the same width, so the sides of "
        "the face run straight down; a wide, heavy jaw with sharp, angular corners just below the "
        "ears, and a broad, flat chin, so the face outline looks like a square"
    ),
    # fs5: stronger than the checklist wording — with fs3/fs4, Gemini drew long faces (length/width
    # ~1.38–1.45) for men, nearer OBLONG/DIAMOND than HEART.
    "HEART": (
        "a clearly HEART face shape (an inverted triangle): a short face with a very broad, wide "
        "forehead and wide temples — the forehead is the widest part of the face, wider than the "
        "jaw by a lot; a widow's peak hairline; below the cheekbones the face narrows quickly to a "
        "small, narrow jaw and a clearly pointed, V-shaped chin. Face length only a little more "
        "than its width — not a long face"
    ),
    # fs2: stronger than the checklist wording — with fs1, Gemini often drew an oval face with high
    # cheekbones (and long, soft faces for women over ~50).
    "DIAMOND": (
        "a clearly DIAMOND face shape: high, angular cheekbones that are clearly the widest part of "
        "the face; visibly narrow temples and forehead, much narrower than the cheekbones; below the "
        "cheekbones the face tapers in straight lines to a narrow jaw and a narrow, pointed chin, so "
        "the face outline looks like a diamond (rhombus). The face is of medium length, not long"
    ),
    "OBLONG": (
        "an OBLONG face shape: a long face, length at least 1.5 times the width, forehead, "
        "cheekbones and jaw of similar width with straight sides, and a long chin"
    ),
}

# The pipeline's MediaPipe filters reject yaw > 20 deg, more than one face and small faces, and the
# labeling checklist drops images whose outline is hidden: the prompt asks for a clear outline.
_PROMPT_WRAPPER = (
    "Generate one realistic photograph: a front-facing head-and-shoulders portrait of a fictional "
    "{gender}, about {age} years old{ethnicity}. The person has {shape}. The face outline must be "
    "clearly visible: hair pulled back or short so the forehead edges, hairline, cheekbones, jaw "
    "line and chin are not covered. Looking straight at the camera, head level (not turned or "
    "tilted), neutral relaxed expression, mouth closed. No glasses, no hat, no hands, no jewellery "
    "near the face. Square format (1:1), the face centred and filling about half of the frame, "
    "plain soft grey studio background, soft even lighting, natural skin texture like a real "
    "camera photo, not a drawing or 3D render.{look} The person is fictional — not a celebrity or "
    "any recognisable real person. Exactly one person. No text, no watermarks, no borders, no "
    "collage."
)

_REQUIRED_COLUMNS = ("id", "face_shape")
_DEFAULT_SIZE = 768
_JPEG_QUALITY = 92
_MANIFEST = "images.json"
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


@dataclass(frozen=True)
class Face:
    id: str
    shape: str
    row: dict[str, str]
    prompt: str


def _digest(prompt: str) -> str:
    return hashlib.sha1(f"{PROMPT_VERSION}\n{prompt.strip()}".encode("utf-8")).hexdigest()


def build_prompt(row: dict[str, str], shape: str, defaults: argparse.Namespace) -> str:
    def pick(key: str, default: str) -> str:
        return (row.get(key) or "").strip() or default

    ethnicity = pick("ethnicity", "")
    look = pick("look", "")
    return _PROMPT_WRAPPER.format(
        gender=pick("gender", defaults.gender),
        age=pick("age", str(defaults.age)),
        ethnicity=f", {ethnicity}" if ethnicity else "",
        shape=_SHAPES[shape],
        look=f" Appearance: {look}." if look else "",
    )


def read_faces(csv_path: Path, defaults: argparse.Namespace) -> tuple[list[str], list[Face]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        columns = [c.strip() for c in (reader.fieldnames or [])]
        missing = [c for c in _REQUIRED_COLUMNS if c not in columns]
        if missing:
            sys.exit(f"{csv_path}: missing column(s) {', '.join(missing)}")
        faces: list[Face] = []
        for line, raw in enumerate(reader, start=2):
            row = {(k or "").strip(): (v or "").strip() for k, v in raw.items()}
            if not any(row.values()):
                continue
            if not _ID_RE.match(row["id"]):
                sys.exit(f"{csv_path}:{line}: id {row['id']!r} must be lower-case letters, digits and '-'")
            shape = row["face_shape"].upper()
            if shape not in _SHAPES:
                sys.exit(f"{csv_path}:{line}: face_shape {row['face_shape']!r} is not one of {', '.join(_SHAPES)}")
            faces.append(Face(id=row["id"], shape=shape, row=row, prompt=build_prompt(row, shape, defaults)))
    return columns, faces


def _unique_faces(faces: list[Face]) -> list[Face]:
    """One entry per image id; the same id with a different prompt is a CSV mistake."""
    seen: dict[str, Face] = {}
    for face in faces:
        other = seen.get(face.id)
        if other is None:
            seen[face.id] = face
        elif other.prompt != face.prompt:
            sys.exit(f"Image id {face.id} appears twice with different details — make the ids unique")
    return list(seen.values())


def load_manifest(out_dir: Path) -> dict[str, dict]:
    try:
        return json.loads((out_dir / _MANIFEST).read_text(encoding="utf-8")).get("images", {})
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("cannot read %s (%s): treating it as empty", out_dir / _MANIFEST, exc)
        return {}


def save_manifest(out_dir: Path, images: dict[str, dict]) -> None:
    path = out_dir / _MANIFEST
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"version": 1, "images": images}, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def process_image(source: Path, dest: Path, size: int) -> None:
    """Centre-crop the download to a square, downscale to `size`, save as JPEG."""
    from PIL import Image, ImageOps

    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened)
        if image.mode != "RGB":
            # Flatten on white: a transparent PNG would otherwise go black.
            rgba = image.convert("RGBA")
            flattened = Image.new("RGB", rgba.size, (255, 255, 255))
            flattened.paste(rgba, mask=rgba.getchannel("A"))
            image = flattened
        side = min(size, *image.size)  # never upscale
        image = ImageOps.fit(image, (side, side), method=Image.Resampling.LANCZOS)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.stem}.tmp.jpg")
        image.save(tmp, format="JPEG", quality=_JPEG_QUALITY)
        tmp.replace(dest)


def _image_file(out_dir: Path, face: Face) -> Path:
    return out_dir / face.shape / f"{face.id}.jpg"


def _source_file(out_dir: Path, face_id: str) -> Path:
    return out_dir / "sources" / f"{face_id}.png"


def _targets(faces: list[Face], manifest: dict[str, dict], out_dir: Path, args: argparse.Namespace) -> list[Face]:
    regen = args.regen or set()
    targets = []
    for face in faces:
        record = manifest.get(face.id)
        current = (
            record is not None
            and record.get("prompt_digest") == _digest(face.prompt)
            and _image_file(out_dir, face).is_file()
        )
        if args.force or not current or face.id in regen:
            targets.append(face)
    return targets


def accept_current(faces: list[Face], manifest: dict[str, dict], out_dir: Path) -> None:
    """Mark existing images as made from the current prompt, so a prompt change does not remake them.

    The digest they were really made from is kept as `accepted_from`.
    """
    accepted = 0
    for face in faces:
        record = manifest.get(face.id)
        digest = _digest(face.prompt)
        if record and record.get("prompt_digest") != digest and _image_file(out_dir, face).is_file():
            record.setdefault("accepted_from", record["prompt_digest"])
            record["prompt_digest"] = digest
            accepted += 1
    save_manifest(out_dir, manifest)
    logger.info("accepted %d existing image(s) under the current prompt", accepted)


def _reprocess(faces: list[Face], manifest: dict[str, dict], out_dir: Path, size: int) -> None:
    """Re-crop current images made at another --size from their kept source (no Gemini call)."""
    for face in faces:
        record = manifest.get(face.id)
        source = _source_file(out_dir, face.id)
        if record and record.get("size") != size and source.is_file():
            process_image(source, _image_file(out_dir, face), size)
            record["size"] = size
            logger.info("re-cropped %s to %dpx", face.id, size)


def generate(faces: list[Face], out_dir: Path, args: argparse.Namespace) -> list[str]:
    """Generate the images that need work; returns the ids that failed."""
    from gemini.models import Scene

    try:
        import gemini.gemini_web  # noqa: F401 — fail early with a clear message
    except ImportError:
        sys.exit("Playwright missing: pip install -r requirements.txt && playwright install chromium")

    settings = load_settings()
    # Gemini shows its prompt box to anonymous visitors too, so an empty profile would pass the
    # login check and then time out on every image: list_profiles() keeps non-empty ones only.
    profiles = list_profiles(settings)
    if not profiles:
        sys.exit("Not logged in to Gemini — run: python login.py (once per account), then run this again")
    cfg = settings.resolve_gemini_web().model_copy(update={"prompt_template": "{subject}", "style_suffix": ""})
    concurrency = max(1, min(5, int(cfg.concurrency)))

    manifest = load_manifest(out_dir)
    by_index = {index: face for index, face in enumerate(faces, start=1)}
    done: set[str] = set()

    def finish(index: int, ok: bool, note: str) -> None:
        face = by_index[index]
        tmp = out_dir / "sources" / f"{face.id}.tmp.png"
        if ok and tmp.is_file():
            try:
                process_image(tmp, _image_file(out_dir, face), args.size)
            except (OSError, ValueError) as exc:
                logger.warning("%s: cannot process the download (%s)", face.id, exc)
                return
            tmp.replace(_source_file(out_dir, face.id))
            # A face_shape change moves the image to another class folder: drop the old copy.
            old = manifest.get(face.id, {}).get("face_shape")
            if old and old != face.shape:
                (out_dir / old / f"{face.id}.jpg").unlink(missing_ok=True)
            manifest[face.id] = {
                "face_shape": face.shape,
                "prompt_digest": _digest(face.prompt),
                "size": args.size,
                "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            }
            save_manifest(out_dir, manifest)  # after each image: a crash keeps the ones made
            done.add(face.id)
            logger.info("[%d/%d] %s done", len(done), len(faces), face.id)
        else:
            logger.warning("%s failed: %s", face.id, note or "no image")

    (out_dir / "sources").mkdir(parents=True, exist_ok=True)
    jobs = [
        (Scene(index=index, text=face.id, image_prompt=face.prompt), out_dir / "sources" / f"{face.id}.tmp.png")
        for index, face in by_index.items()
    ]
    logger.info(
        "generating %d image(s) via Gemini web (concurrency=%d, %d profile(s))", len(jobs), concurrency, len(profiles)
    )

    # One profile (Google account) at a time; on quota exhaustion move on to the next one. With
    # --wait, after the last profile go back to the first whose cooldown has passed, until done.
    while True:
        finished = _run_profiles(profiles, jobs, by_index, done, finish, cfg, settings, concurrency, args)
        if finished or len(done) == len(jobs) or not args.wait:
            break
        waits = [when + QUOTA_COOLDOWN for p in profiles if (when := quota_exhausted_at(p))]
        if not waits:  # nothing is cooling down: the rest are logged out / unreadable pages
            logger.warning("no profile can be retried (logged out or page not recognised) — stopping")
            break
        resume = min(waits)
        logger.info(
            "%d image(s) left; every profile is out of quota — waiting until %s to retry",
            len(jobs) - len(done), resume.astimezone().strftime("%H:%M"),
        )
        time.sleep(max(60.0, (resume - datetime.now(timezone.utc)).total_seconds()))
    if not finished and len(done) < len(jobs) and not args.wait:
        logger.warning("every profile is out of quota or logged out — images made so far are kept; run again later")

    for _, out_path in jobs:
        out_path.unlink(missing_ok=True)
    return [face.id for face in faces if face.id not in done]


def _run_profiles(profiles, jobs, by_index, done, finish, cfg, settings, concurrency, args) -> bool:
    """One pass over the profiles. True when a profile finished the list without hitting a limit."""
    from gemini.errors import GeminiLoginRequired, GeminiRateLimited, GeminiSelectorError
    from gemini.gemini_web import GeminiWebGenerator

    for profile_dir in profiles:
        pending = [job for job in jobs if by_index[job[0].index].id not in done]
        if not pending:
            return True
        exhausted = quota_exhausted_at(profile_dir)
        if exhausted:
            logger.info("%s: quota used up at %s — skipped", profile_dir.name, exhausted.isoformat())
            continue
        logger.info("%s: %d image(s) left", profile_dir.name, len(pending))
        with GeminiWebGenerator(cfg, profile_dir, settings.gemini_url, headless=args.headless) as gen:
            try:
                gen.ensure_logged_in()
            except GeminiLoginRequired:
                logger.warning("%s: not logged in — run: python login.py --profile <N>; skipped", profile_dir.name)
                continue
            except GeminiSelectorError as exc:
                # Often a slow or odd page load for this one account; a real UI change fails every profile.
                logger.warning(
                    "%s: Gemini page not recognised (%s) — skipped; if every profile fails, update gemini/selectors.py",
                    profile_dir.name, exc,
                )
                continue
            rotate = False
            try:
                if concurrency <= 1 or len(pending) == 1:
                    for position, (scene, out_path) in enumerate(pending):
                        result = gen.generate(scene, [], out_path)
                        finish(result.index, result.ok, result.note)
                        if position < len(pending) - 1:
                            time.sleep(cfg.inter_request_delay_sec)
                else:
                    for result in gen.generate_concurrent(pending, [], concurrency):
                        finish(result.index, result.ok, result.note)
            except GeminiRateLimited:
                mark_quota_exhausted(profile_dir)
                logger.warning("%s: Gemini rate limit hit — switching to the next profile", profile_dir.name)
                rotate = True
            except GeminiLoginRequired:
                logger.warning("%s: Gemini login lost — run: python login.py --profile <N>", profile_dir.name)
                rotate = True
        if not rotate:  # finished the list; other failures (timeouts) are retried on the next run
            return True
    return False


def write_csv_with_images(csv_path: Path, columns: list[str], faces: list[Face], out_dir: Path) -> Path:
    dest = out_dir / f"{csv_path.stem}.images.csv"
    with dest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*columns, "image_file"])
        writer.writeheader()
        for face in faces:
            image = _image_file(out_dir, face)
            writer.writerow(
                {**{c: face.row.get(c, "") for c in columns},
                 "image_file": str(image.relative_to(out_dir)) if image.is_file() else ""}
            )
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("faces", nargs="+", type=Path, help="faces CSV file(s)")
    parser.add_argument("--out", type=Path, required=True, help="output folder (shared by all CSVs)")
    parser.add_argument("--gender", default="woman", help="default when the CSV has no gender column (woman/man)")
    parser.add_argument("--age", type=int, default=28, help="default age when the CSV has no age column")
    parser.add_argument("--size", type=int, default=_DEFAULT_SIZE, help="image side in px (default 768)")
    parser.add_argument("--regen", type=lambda v: {x.strip() for x in v.split(",") if x.strip()},
                        help="image ids to make again, e.g. diamond-003,diamond-010")
    parser.add_argument("--force", action="store_true", help="make every image again")
    parser.add_argument("--accept-current", action="store_true",
                        help="after a prompt change: keep the existing images as they are (no Gemini call)")
    parser.add_argument("--headless", action="store_true", help="hide the browser window")
    parser.add_argument("--wait", action="store_true",
                        help="when every profile is out of quota, wait and retry them until all images are made")
    parser.add_argument("--dry-run", action="store_true", help="print the prompts, do not call Gemini")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    out_dir = args.out.resolve()

    files = [(path, *read_faces(path, args)) for path in args.faces]
    faces = _unique_faces([f for _, _, file_faces in files for f in file_faces])

    manifest = load_manifest(out_dir)

    if args.accept_current:
        accept_current(faces, manifest, out_dir)
        return

    targets = _targets(faces, manifest, out_dir, args)

    if args.dry_run:
        for face in faces:
            mark = "GENERATE" if face in targets else "keep"
            print(f"[{mark}] {face.id} ({face.shape})\n    {face.prompt}\n")
        print(f"{len(targets)} to generate, {len(faces) - len(targets)} up to date")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    _reprocess([f for f in faces if f not in targets], manifest, out_dir, args.size)
    save_manifest(out_dir, manifest)

    failed = generate(targets, out_dir, args) if targets else []
    if not targets:
        logger.info("every image is up to date — nothing to generate")

    for path, columns, file_faces in files:
        logger.info("wrote %s", write_csv_with_images(path, columns, file_faces, out_dir))
    if failed:
        logger.warning("%d image(s) failed: %s — run the same command again", len(failed), ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
