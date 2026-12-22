#!/usr/bin/env python3
"""The screenshots of make_thumbs.cjs as 480 x 300 WebP: python3 thumbs_to_webp.py <png directory> <output directory> (needs Pillow)."""
import sys
from pathlib import Path
from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob('*.png')):
    Image.open(f).convert('RGB').resize((480, 300), Image.LANCZOS).save(dst / f'{f.stem}.webp', quality=82, method=6)
    print(f.stem, (dst / f'{f.stem}.webp').stat().st_size)
