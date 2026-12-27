"""Write a faces CSV with many varied fictional people for one face shape.

Rows mix gender, age, ethnicity, hair, skin and brows from fixed lists with a seeded random
generator, so the same command always writes the same CSV. Every hair choice keeps the face outline
visible (no fringe, no hair over the cheeks or jaw), as the generate.py prompt asks; men are always
clean-shaven, because a beard hides the jaw line and chin.

`--men-share` is the share of men in the whole CSV (or `--men`, an exact number of men): the new
rows get as many men as needed to reach it (existing rows are never changed). The random sequence
depends on --seed and --shape, so two shapes never get the same list of people.

An existing CSV is extended, not rewritten: its rows are kept (by id) and only new ids are added,
so the images already made stay valid.

Usage:
    python make_faces_csv.py --shape DIAMOND --count 250 --out faces/diamond.csv --men-share 0.5
    python make_faces_csv.py --shape OVAL --count 150 --out faces/oval.csv --men 150
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

from generate import _SHAPES

_COLUMNS = ["id", "face_shape", "gender", "age", "ethnicity", "look"]

_ETHNICITIES = [
    "East Asian", "Southeast Asian", "South Asian", "Middle Eastern", "Black African",
    "Black Caribbean", "white European", "white Scandinavian", "Mediterranean", "Latina",
    "Indigenous South American", "mixed-race",
]
_HAIR_WOMEN = [
    "long straight hair in a low ponytail", "hair in a tight high bun", "hair in a low bun",
    "wavy hair tied back", "curly hair pulled back in a puff", "short pixie cut",
    "short natural hair", "hair slicked straight back", "braids pulled back behind the head",
    # No loose shoulder-length hair: it falls along the jaw and hides the outline (2026-10-16 review).
    "short bob tucked behind the ears", "hair in a sleek middle-parted ponytail",
]
_HAIR_COLOURS = [
    "black", "dark brown", "chestnut brown", "light brown", "auburn", "dark blond", "blond",
    "grey-streaked dark", "copper red",
]
# Natural hair colours per ethnicity (no "East Asian, copper red"); missing = every colour.
_DARK_HAIR = ["black", "dark brown", "grey-streaked dark"]
_HAIR_COLOURS_FOR = {
    "East Asian": _DARK_HAIR, "Southeast Asian": _DARK_HAIR, "South Asian": _DARK_HAIR,
    "Black African": _DARK_HAIR, "Black Caribbean": _DARK_HAIR, "Indigenous South American": _DARK_HAIR,
    "Middle Eastern": [*_DARK_HAIR, "chestnut brown"], "Latina": [*_DARK_HAIR, "chestnut brown"],
    "Mediterranean": [*_DARK_HAIR, "chestnut brown", "light brown"],
    "mixed-race": [*_DARK_HAIR, "chestnut brown", "light brown"],
}
_HAIR_MEN = [
    "short crew cut", "buzz cut", "short side-parted hair", "short textured hair",
    "short hair combed back", "close-cropped curly hair", "short tapered natural hair",
    "short neat hair with a high fade", "hair in a short man bun",
]
_DETAILS_COMMON = [
    "", "light freckles", "thick dark eyebrows", "a small mole on the cheek", "deep-set eyes",
    "full lips", "a few fine lines around the eyes",
    # No skin-tone words: the ethnicity sets the skin tone ("Mediterranean, deep brown skin" clashed).
]
_DETAILS = {
    "woman": _DETAILS_COMMON + ["thin arched eyebrows", "light make-up", "no make-up"],
    "man": _DETAILS_COMMON + ["strong straight eyebrows", "slightly receding hairline"],
}
_HAIR = {"woman": _HAIR_WOMEN, "man": _HAIR_MEN}
# Gendered words in the ethnicity list.
_ETHNICITY_FOR = {"man": {"Latina": "Latino"}}


_OLDER_ONLY = {"grey-streaked dark", "a few fine lines around the eyes", "slightly receding hairline"}
_OLDER_AGE = 40


def _look(rng: random.Random, gender: str, age: int, ethnicity: str) -> str:
    def choose(options: list[str]) -> str:
        return rng.choice([o for o in options if age >= _OLDER_AGE or o not in _OLDER_ONLY])

    colour, hair = choose(_HAIR_COLOURS_FOR.get(ethnicity, _HAIR_COLOURS)), rng.choice(_HAIR[gender])
    detail = choose(_DETAILS[gender])
    look = f"{colour} {hair}" + (f", {detail}" if detail else "")
    return f"{look}, clean-shaven with no beard or moustache" if gender == "man" else look


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shape", required=True, type=str.upper, choices=list(_SHAPES))
    parser.add_argument("--count", required=True, type=int, help="total rows wanted in the CSV")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--men-share", type=float, default=0.5,
                        help="share of men in the whole CSV (0-1); existing rows count, new rows fill the gap")
    parser.add_argument("--men", type=int, help="exact number of men in the whole CSV (overrides --men-share)")
    parser.add_argument("--min-age", type=int, default=18)
    parser.add_argument("--max-age", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows: list[dict[str, str]] = []
    if args.out.is_file():
        with args.out.open(newline="", encoding="utf-8-sig") as fh:
            rows = [{c: (r.get(c) or "").strip() for c in _COLUMNS} for r in csv.DictReader(fh)]
    if any(r["face_shape"].upper() != args.shape for r in rows):
        sys.exit(f"{args.out} has rows of another face shape — use one CSV per shape")

    if not 0 <= args.men_share <= 1:
        sys.exit("--men-share must be between 0 and 1")
    prefix = args.shape.lower()
    ids = {r["id"] for r in rows}
    seen = {(r["age"], r["ethnicity"], r["look"]) for r in rows}
    rng = random.Random(f"{args.seed}-{args.shape}")
    new_count = max(0, args.count - len(rows))
    have_men = sum(r["gender"] == "man" for r in rows)
    target_men = args.men if args.men is not None else round(args.count * args.men_share)
    men_new = min(new_count, max(0, target_men - have_men))
    genders = ["man"] * men_new + ["woman"] * (new_count - men_new)
    rng.shuffle(genders)
    number = 1
    while len(rows) < args.count:
        row_id = f"{prefix}-{number:03d}"
        number += 1
        if row_id in ids:
            continue
        gender = genders.pop()
        for _ in range(100):  # no two people with the same description
            age = rng.randint(args.min_age, args.max_age)
            base = rng.choice(_ETHNICITIES)
            ethnicity = _ETHNICITY_FOR.get(gender, {}).get(base, base)
            key = (str(age), ethnicity, _look(rng, gender, age, base))
            if key not in seen:
                break
        seen.add(key)
        rows.append({"id": row_id, "face_shape": args.shape, "gender": gender,
                     "age": key[0], "ethnicity": key[1], "look": key[2]})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    men = sum(r["gender"] == "man" for r in rows)
    print(f"wrote {len(rows)} rows to {args.out} ({men} men, {len(rows) - men} women)")


if __name__ == "__main__":
    main()
