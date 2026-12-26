"""Generate 600 binary 16x16 shape images, verify them and zip them."""
import csv, random, shutil, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

SEED, N, S = 42, 100, 16
CLASSES = ["circle", "square", "rectangle", "triangle", "ellipse", "star"]
ROOT = Path("shape_dataset")
# pixel-centre coordinates on the 16x16 canvas
YY, XX = np.mgrid[0:S, 0:S] + 0.5
U = random.uniform

def rotate(pts, a):
    c, s = np.cos(a), np.sin(a)
    return pts @ np.array([[c, s], [-s, c]])

def dense(pts, n=240):
    """Evenly spaced points along a closed outline."""
    p = np.vstack([pts, pts[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n, endpoint=False)
    return np.c_[np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])]

def sketch(pts, width=(1.5, 2.1), wobble=0.3):
    """Hand-drawn stroke: smooth random wobble and slightly uneven pen pressure."""
    p = dense(pts)
    t = np.linspace(0, 2 * np.pi, len(p), endpoint=False)
    noise = lambda amp: sum(amp / 2 * np.sin(k * t + U(0, 2 * np.pi)) * U(.4, 1) for k in (2, 3, 5))
    p = p + np.c_[noise(wobble), noise(wobble)]
    half = U(*width) / 2 * (1 + noise(0.12))
    lo, hi = (p - half[:, None]).min(0), (p + half[:, None]).max(0)
    if np.any(hi - lo > S):
        return None
    p = p + [U(-lo[0], S - hi[0]), U(-lo[1], S - hi[1])]
    d = np.hypot(XX[..., None] - p[:, 0], YY[..., None] - p[:, 1])
    return (d <= half).any(-1)

def oval(a, b, angle=0):
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    return rotate(np.c_[a * np.cos(t), b * np.sin(t)], angle)

def circle():
    r = U(3.5, 6.9)
    return sketch(oval(r, r), wobble=0.22)

def ellipse():
    a = U(5.0, 7.0)
    b = a / U(1.5, 2.1)
    return None if b < 2.7 else sketch(oval(a, b, U(0, np.pi)), wobble=0.22)

def box(w, h, t):
    return sketch(rotate(np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2, t))

def square():
    side = U(7.0, 12.0)
    return box(side, side, U(0, np.pi / 2))

def rectangle():
    w = U(9.0, 14.0)
    h = w / U(1.6, 2.4)
    return None if h < 4.8 else box(w, h, U(0, np.pi))

def triangle():
    r = U(6.5, 9.0)
    ang = np.array([0, 2 * np.pi / 3, 4 * np.pi / 3]) + [U(-.35, .35) for _ in range(3)] + U(0, 2 * np.pi)
    return sketch(r * np.c_[np.cos(ang), np.sin(ang)])

def star():
    R, inner = U(7.2, 8.4), U(0.45, 0.55)
    ang = np.arange(10) * np.pi / 5 + U(0, 2 * np.pi / 5)
    rad = np.where(np.arange(10) % 2 == 0, R, R * inner)
    return sketch(np.c_[rad * np.cos(ang), rad * np.sin(ang)], width=(1.0, 1.35), wobble=0.15)

def regions(mask, diagonal=True):
    todo, out = set(zip(*np.nonzero(mask))), []
    steps = [(1,0),(-1,0),(0,1),(0,-1)] + ([(1,1),(1,-1),(-1,1),(-1,-1)] if diagonal else [])
    while todo:
        q = [todo.pop()]
        for y, x in q:
            for dy, dx in steps:
                p = (y+dy, x+dx)
                if p in todo:
                    todo.remove(p); q.append(p)
        out.append(q)
    return out

def hollow(mask):
    """One stroke that encloses at least 2 white pixels."""
    inside = sum(len(r) for r in regions(~mask, False)
                 if not any(y in (0, S-1) or x in (0, S-1) for y, x in r))
    return len(regions(mask)) == 1 and inside >= 2

def generate():
    random.seed(SEED)
    if ROOT.exists():
        shutil.rmtree(ROOT)
    seen, rows = set(), []
    for cid, name in enumerate(CLASSES):
        (ROOT / name).mkdir(parents=True)
        i = 0
        while i < N:
            m = globals()[name]()
            if m is None or not hollow(m) or m.tobytes() in seen:
                continue
            seen.add(m.tobytes()); i += 1
            fn = f"{name}_{i:03d}.png"
            Image.fromarray(np.where(m, 0, 255).astype(np.uint8)).save(ROOT / name / fn)
            rows.append([fn, name, S, S, cid])
    with open(ROOT / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label", "width", "height", "class_id"])
        w.writerows(rows)
    (ROOT / "README.txt").write_text(f"""Geometric Shapes Dataset (16x16)
600 PNG images, 8-bit grayscale, 100 per class. Black outline (0), white inside and outside (255).
Classes (class_id): {', '.join(f'{c}={i}' for i, c in enumerate(CLASSES))}
Layout: <label>/<label>_NNN.png ; labels.csv has filename,label,width,height,class_id.
Drawing: hollow hand-drawn style outlines (wobbly stroke, about 1-2 px), white inside, no anti-aliasing or resizing.
All 600 pixel patterns are unique. Random seed: {SEED}.
Features for ML: flatten row by row into 256 values.
""")

def verify():
    rows = list(csv.DictReader(open(ROOT / "labels.csv")))
    assert len(rows) == 600 and len(list(ROOT.rglob("*.png"))) == 600
    for name in CLASSES:
        assert len(list((ROOT / name).glob("*.png"))) == N
    seen = set()
    for r in rows:
        im = Image.open(ROOT / r["label"] / r["filename"])
        a = np.array(im)
        assert im.format == "PNG" and im.mode == "L" and im.size == (S, S)
        assert set(np.unique(a)) == {0, 255}
        assert hollow(a == 0)
        assert r["filename"].startswith(r["label"] + "_")
        assert CLASSES[int(r["class_id"])] == r["label"]
        seen.add(a.tobytes())
    assert len(seen) == 600
    print("All checks passed: 600 images, 100 per class, 16x16 L, one closed outline with white interior each, unique")

if __name__ == "__main__":
    generate(); verify()
    with zipfile.ZipFile("geometric_shapes_dataset_16x16.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            if p.is_file():
                z.write(p, p.as_posix())
