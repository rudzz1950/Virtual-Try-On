"""Command line entry point for the V4 image pipeline."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageOps


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert("RGB"))


def main():
    parser = argparse.ArgumentParser(
        description="Fit a coat and jeans to a full-body portrait."
    )
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/real_outfit/inpaint_init_v4.png")
    )
    args = parser.parse_args()
    paths = [args.inputs / name for name in ("person.jpg", "coat.jpg", "jeans.jpg")]
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    if args.output.suffix.lower() != ".png":
        parser.error("Output must be a PNG.")
    from .pipeline import render

    result = render(*(read_rgb(path) for path in paths))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        Image.fromarray(result).save(temp, format="PNG")
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(args.output)


if __name__ == "__main__":
    main()
