"""Measure the high-frequency contrast lost when training patches are resized to 128."""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


def luminance_gradient(rgb):
    y=rgb.astype(np.float32)@np.array([.299,.587,.114],np.float32)
    return .5*(np.abs(np.diff(y,axis=0)).mean()+np.abs(np.diff(y,axis=1)).mean())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    cached=np.load(args.data/"images.npy",mmap_mode="r")
    with (args.data/"manifest.csv").open() as f: rows=[r for r in csv.DictReader(f) if r["split"]=="validation"]
    native,restored=[],[]
    with zipfile.ZipFile(args.archive) as z:
        for r in rows:
            with Image.open(io.BytesIO(z.read("data/Histopathology/"+r["name"]))) as im:
                im=im.convert("RGB")
                lost=Image.fromarray(cached[int(r["index"])]).resize(im.size,Image.Resampling.LANCZOS)
                native.append(luminance_gradient(np.asarray(im)))
                restored.append(luminance_gradient(np.asarray(lost)))
    result=dict(n=len(rows),resolution="256 native versus 128 training image upsampled to 256, Lanczos",
                mean_native=float(np.mean(native)),mean_restored=float(np.mean(restored)),
                relative_loss=1-float(np.mean(restored)/np.mean(native)))
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__": main()
