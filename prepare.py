"""Audit the official archive and create a leakage-aware, deterministic split."""
import argparse
import csv
import hashlib
import io
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw
from scipy.fft import dctn

PREFIX = "data/Histopathology/"
SIZE = 128
SEED = 28503


def main(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    parent = {}
    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def join(left, right):
        parent[root(right)] = root(left)

    rows, images, previews, fingerprints = [], [], [], []
    shapes, pixels, names = Counter(), {}, {}
    exact, rejected, near = [], [], []
    with zipfile.ZipFile(archive) as z:
        files = sorted(k for k in z.namelist() if k.startswith(PREFIX) and not k.endswith("/"))
        if len(files) != 5179:
            raise ValueError(f"Expected 5179 files under {PREFIX}, found {len(files)}")
        for path in files:
            filename = Path(path).name
            match = re.fullmatch(r"image_(\d+)(?: \(\d+\))?\.png", filename)
            if not match:
                raise ValueError(filename)
            group = match[1]
            parent.setdefault(group, group)
            try:
                with Image.open(io.BytesIO(z.read(path))) as im:
                    shapes[f"{im.width}x{im.height} {im.mode}"] += 1
                    rgb = im.convert("RGB")
                    raw = rgb.tobytes()
            except (OSError, ValueError) as error:
                rejected.append([filename, str(error)])
                continue
            key = hashlib.sha256(str(rgb.size).encode() + raw).hexdigest()
            if key in pixels:
                other = pixels[key]
                join(group, rows[other]["number"])
                exact.append([filename, rows[other]["name"]])
                continue
            pixels[key] = len(rows)
            names[filename] = len(rows)
            image = ImageOps.fit(rgb, (SIZE, SIZE), method=Image.Resampling.LANCZOS)
            images.append(np.asarray(image))
            thumb = image.resize((32, 32), Image.Resampling.LANCZOS)
            gray = np.asarray(thumb.convert("L"), dtype=float)
            coeff = dctn(gray, norm="ortho")[:8, :8].flatten()[1:]
            fingerprint = int.from_bytes(np.packbits(coeff > np.median(coeff)).tobytes(), "big")
            color = np.asarray(thumb, dtype=np.int16)
            # Candidate pairs must agree in both perceptual hash and RGB thumbnail.
            for idx, previous in enumerate(fingerprints):
                if (fingerprint ^ previous).bit_count() <= 4 and np.abs(color - previews[idx]).mean() <= 5:
                    join(group, rows[idx]["number"])
                    near.append([filename, rows[idx]["name"]])
            previews.append(color)
            fingerprints.append(fingerprint)
            rows.append(dict(index=len(rows), name=filename, number=group, sha256_rgb=key))

    rng = random.Random(SEED)
    groups = {}
    for r in rows:
        groups.setdefault(root(r["number"]), []).append(r)
    keys = sorted(groups)
    rng.shuffle(keys)
    counts = Counter()
    # Use whole groups and fill the two holdouts to their rounded targets.
    for group in keys:
        split = "test" if counts["test"] < round(.2*len(rows)) else (
            "validation" if counts["validation"] < round(.1*len(rows)) else "train")
        for r in groups[group]:
            r.update(group=group, split=split)
            counts[split] += 1
    with (output/"manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.save(output/"images.npy", np.stack(images))
    pairs = [(idx, names[k.replace(" (2).png", ".png")]) for k,idx in names.items()
             if k.endswith(" (2).png") and k.replace(" (2).png", ".png") in names]
    sample = random.Random(SEED).sample(pairs, min(40,len(pairs)))
    sheet = Image.new("RGB", (8*86, 10*100), "white")
    draw = ImageDraw.Draw(sheet)
    for i, pair in enumerate(sample):
        for j, idx in enumerate(pair):
            x, y = (2*(i%4)+j)*86, i//4*100
            sheet.paste(Image.fromarray(images[idx]).resize((82,82)), (x,y))
            draw.text((x,y+82),rows[idx]["number"]+("b" if j else "a"),fill="black")
    sheet.save(output/"paired_audit.jpg",quality=90)
    summary=dict(raw=len(files), unique=len(rows), counts=dict(counts), shapes=dict(shapes),
                 exact=exact, unreadable=rejected, near=near, groups=len(groups), split_seed=SEED,
                 reviewed_pairs=[[rows[i]["name"],rows[j]["name"]] for i,j in sample],
                 manifest_sha256=hashlib.sha256((output/"manifest.csv").read_bytes()).hexdigest(),
                 images_sha256=hashlib.file_digest((output/"images.npy").open("rb"),"sha256").hexdigest())
    (output/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({k:summary[k] for k in ["raw","unique","counts","shapes","groups"]})
    print("exact, rejected, near:",len(exact),len(rejected),len(near))


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("archive",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    main(args.archive,args.output)
