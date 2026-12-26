"""Builds the digit dataset without downloading anything.

Digits 0-9 are drawn with the fonts installed on this Mac, then distorted (rotation, shear, stroke width, shift)
so that they vary like handwriting. Every image goes through `normalise`: crop to the ink, scale into a 10x10 box,
centre on a 12x12 grid, threshold to black/white. The visual lab does exactly the same with a drawn digit.

Run: python3 -m gatenet.dataset   ->  data/digits12.npz
"""
import pathlib
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SIZE, BOX = 12, 10
ROOT = pathlib.Path(__file__).resolve().parent.parent
FONT_DIRS = ["/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts"]


def normalise(gray):
    """gray: 2D float array, ink = high values. Returns a SIZE x SIZE array of 0/1 (or None if empty)."""
    ink = gray > 0.5 * gray.max() if gray.max() > 0 else gray > 1
    ys, xs = np.where(ink)
    if len(ys) == 0:
        return None
    crop = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = BOX / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    img = Image.fromarray((crop / crop.max() * 255).astype(np.uint8)).resize((nw, nh), Image.BOX)
    out = np.zeros((SIZE, SIZE), dtype=np.float32)
    top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
    out[top:top + nh, left:left + nw] = np.asarray(img, dtype=np.float32) / 255
    return (out > 0.35).astype(np.uint8)


def render_gray(font, digit, rng):
    canvas = Image.new("L", (160, 160), 0)
    ImageDraw.Draw(canvas).text((80, 80), str(digit), fill=255, font=font, anchor="mm")
    angle = rng.uniform(-14, 14)
    shear = rng.uniform(-0.25, 0.25)
    sx, sy = rng.uniform(0.75, 1.15), rng.uniform(0.85, 1.15)
    canvas = canvas.rotate(angle, resample=Image.BILINEAR)
    canvas = canvas.transform(canvas.size, Image.AFFINE, (1 / sx, shear, 80 - 80 / sx - shear * 80, 0, 1 / sy, 80 - 80 / sy), resample=Image.BILINEAR)
    grow = rng.choice([0, 0, 3, 5, 7])
    if grow:
        canvas = canvas.filter(ImageFilter.MaxFilter(grow))
    elif rng.random() < 0.25:
        canvas = canvas.filter(ImageFilter.MinFilter(3))
    return np.asarray(canvas, dtype=np.float32)


def render(font, digit, rng):
    return normalise(render_gray(font, digit, rng))


def usable_fonts():
    fonts = []
    for d in FONT_DIRS:
        for path in sorted(pathlib.Path(d).glob("*")):
            if path.suffix.lower() not in (".ttf", ".ttc", ".otf"):
                continue
            for index in range(4 if path.suffix.lower() == ".ttc" else 1):
                try:
                    font = ImageFont.truetype(str(path), 96, index=index)
                except Exception:
                    break
                shapes = []
                try:
                    for digit in range(10):
                        canvas = Image.new("L", (160, 160), 0)
                        ImageDraw.Draw(canvas).text((80, 80), str(digit), fill=255, font=font, anchor="mm")
                        shapes.append(normalise(np.asarray(canvas, dtype=np.float32)))
                except Exception:          # some fonts (colour or broken) cannot be drawn
                    continue
                if any(s is None for s in shapes):
                    continue
                # symbol fonts draw the same box for every digit: demand that all ten shapes differ clearly
                if min(np.abs(shapes[i].astype(int) - shapes[j]).sum() for i in range(10) for j in range(i)) < 8:
                    continue
                if any(s.sum() < 12 for s in shapes):
                    continue
                fonts.append((f"{path.name}#{index}", font))
    return fonts


def build(per_font_digit=36, seed=1):
    rng = random.Random(seed)
    fonts = usable_fonts()
    rng.shuffle(fonts)
    n_test = max(8, len(fonts) // 6)
    sets = {"test": fonts[:n_test], "train": fonts[n_test:]}
    data = {}
    for name, group in sets.items():
        xs, ys = [], []
        for _, font in group:
            for digit in range(10):
                for _ in range(per_font_digit):
                    img = render(font, digit, rng)
                    if img is not None and img.sum() >= 8:
                        xs.append(img.reshape(-1))
                        ys.append(digit)
        data[name] = (np.array(xs, dtype=np.uint8), np.array(ys, dtype=np.uint8))
    return data, [n for n, _ in sets["train"]], [n for n, _ in sets["test"]]


def load():
    d = np.load(ROOT / "data/digits12.npz")
    unpack = lambda a, n: np.unpackbits(a, axis=1)[:, :SIZE * SIZE][:n]
    return (unpack(d["x_train"], len(d["y_train"])), d["y_train"]), (unpack(d["x_test"], len(d["y_test"])), d["y_test"])


if __name__ == "__main__":
    data, train_fonts, test_fonts = build()
    (xa, ya), (xb, yb) = data["train"], data["test"]
    np.savez_compressed(ROOT / "data/digits12.npz", x_train=np.packbits(xa, axis=1), y_train=ya, x_test=np.packbits(xb, axis=1), y_test=yb)
    print(f"{len(train_fonts)} training fonts, {len(test_fonts)} test fonts (never seen in training)")
    print("train", xa.shape, "test", xb.shape)
    for k in range(10):
        i = int(np.where(yb == k)[0][k * 3])
        print("\n".join("".join("#" if v else "." for v in row) for row in xb[i].reshape(SIZE, SIZE)), "\n")
