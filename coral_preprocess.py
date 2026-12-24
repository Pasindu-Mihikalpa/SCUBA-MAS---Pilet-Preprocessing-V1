"""SCUBA-MAS coral image preprocessing.

    python coral_preprocess.py --images coral_images --labels labels.csv --out processed

Steps: check files -> flag poor frames -> remove duplicates -> split by dive site
-> write every image in four versions (raw, lab, clahe, lab_clahe) for the ablation.
The original images are never changed. See CLAUDE.md.
"""
import argparse
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageCms, ImageDraw, ImageOps

READABLE = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
UNREADABLE = {".heic", ".heif", ".dng", ".cr2", ".cr3", ".nef", ".arw", ".orf", ".gpr"}
VARIANTS = ("raw", "lab", "clahe", "lab_clahe")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Settings:
    short_side: int = 512        # shorter edge after resizing; small images are not enlarged
    lab_strength: float = 0.5    # 0 = no colour correction, 1 = full grey-world
    lab_max_shift: float = 15.0  # largest allowed shift of a* or b*
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    min_side: int = 224          # smaller images are rejected
    blur_below: float = 30.0     # Laplacian variance, flagged for review
    dark_below: float = 12.0     # mean L* (0-100), flagged for review
    bright_above: float = 92.0
    near_duplicate_bits: int = 4  # max differing bits of a 64-bit dHash
    seed: int = 42


# ---------------------------------------------------------------- image steps

def load_rgb(source):
    """Read a path or bytes as upright 8-bit sRGB. Raises if the file is damaged."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    with Image.open(source) as im:
        im.load()
        icc = im.info.get("icc_profile")
        im = ImageOps.exif_transpose(im)
        if im.mode.startswith("I") or im.mode == "F":
            raise ValueError(f"unsupported pixel format {im.mode}")
        if icc and im.mode in ("RGB", "CMYK", "L"):
            try:
                im = ImageCms.profileToProfile(
                    im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                    ImageCms.createProfile("sRGB"), outputMode="RGB")
            except ImageCms.PyCMSError:
                pass  # broken profile: use the pixels as they are
        return np.asarray(im.convert("RGB"))


def resize_short_side(rgb, short_side):
    h, w = rgb.shape[:2]
    scale = short_side / min(h, w)
    if scale >= 1:
        return rgb
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def enhance(rgb, variant, s=Settings()):
    """Apply one variant to an 8-bit RGB image and return 8-bit RGB."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, use one of {VARIANTS}")
    if variant == "raw":
        return rgb.copy()
    # Float CIELAB: L* is 0-100 and neutral grey is exactly a* = b* = 0.
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    if "lab" in variant:
        # Partial grey-world: move the average colour part of the way to grey.
        # L* is untouched, because brightness helps separate bleached coral.
        cast = lab[..., 1:].reshape(-1, 2).mean(axis=0)
        shift = np.clip(cast * s.lab_strength, -s.lab_max_shift, s.lab_max_shift)
        lab[..., 1:] -= shift
    if "clahe" in variant:
        # Contrast on L* only, so CLAHE cannot shift the hue. 16-bit avoids banding.
        light = np.round(np.clip(lab[..., 0], 0, 100) * 655.35).astype(np.uint16)
        clahe = cv2.createCLAHE(s.clahe_clip, (s.clahe_grid, s.clahe_grid))
        lab[..., 0] = clahe.apply(light).astype(np.float32) / 655.35
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.round(np.clip(out, 0, 1) * 255).astype(np.uint8)


def preprocess_image(source, variant, s=Settings()):
    """Whole chain for one image. Use this same function in the FastAPI backend."""
    return enhance(resize_short_side(load_rgb(source), s.short_side), variant, s)


# ------------------------------------------------------------- quality checks

def dhash(gray):
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return int("".join("1" if b else "0" for b in (small[:, 1:] > small[:, :-1]).ravel()), 2)


def inspect(job):
    """Measure one file. Never raises, so one bad file cannot stop the run."""
    root, rel, s = job
    row = {"filename": rel, "status": "ok", "reason": "", "pixel_hash": "", "dhash": ""}
    path = Path(root) / rel
    if path.suffix.lower() in UNREADABLE:
        return {**row, "status": "rejected", "reason": "format not supported, export as JPG"}
    try:
        rgb = load_rgb(path)
    except Exception as e:
        return {**row, "status": "rejected", "reason": f"cannot read: {type(e).__name__}"}
    h, w = rgb.shape[:2]
    row.update(width=w, height=h,
               pixel_hash=hashlib.sha1(rgb.tobytes() + f"{w}x{h}".encode()).hexdigest())
    if min(h, w) < s.min_side:
        return {**row, "status": "rejected", "reason": f"smaller than {s.min_side}px"}
    small = resize_short_side(rgb, 512)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    light = float(cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0].mean())
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    row.update(dhash=f"{dhash(gray):016x}", sharpness=round(blur, 1), mean_L=round(light, 1))
    if int(gray.max()) - int(gray.min()) < 3:
        return {**row, "status": "rejected", "reason": "blank frame"}
    # Bleached coral is naturally smooth and bright, so these are only flagged.
    flags = [name for name, bad in (("blurry", blur < s.blur_below),
                                    ("too dark", light < s.dark_below),
                                    ("too bright", light > s.bright_above)) if bad]
    if flags:
        row.update(status="review", reason=", ".join(flags))
    return row


def reject_exact_duplicates(df):
    """Keep the first copy. Copies with conflicting site or labels are all rejected."""
    usable = df[df.status != "rejected"]
    for _, group in usable.groupby("pixel_hash"):
        if len(group) == 1:
            continue
        clash = [c for c in ("site", "coral_class", "health_state")
                 if group[c][group[c] != ""].nunique() > 1]
        if clash:
            df.loc[group.index, ["status", "reason"]] = [
                "rejected", f"identical copies disagree on {', '.join(clash)}"]
        else:
            df.loc[group.index[1:], ["status", "reason"]] = [
                "rejected", f"duplicate of {group.filename.iloc[0]}"]


def near_duplicates(df, max_bits):
    use = df[df.status != "rejected"]
    hashes = np.array([int(h, 16) for h in use.dhash], dtype=np.uint64)
    pairs = []
    for i in range(len(use) - 1):
        bits = np.bitwise_count(hashes[i + 1:] ^ hashes[i])
        for j in np.flatnonzero(bits <= max_bits) + i + 1:
            a, b = use.iloc[i], use.iloc[j]
            pairs.append({"file_a": a.filename, "file_b": b.filename, "bits": int(bits[j - i - 1]),
                          "site_a": a.site, "site_b": b.site, "split_a": a.split, "split_b": b.split,
                          "crosses_split": bool(a.split and b.split and a.split != b.split)})
    return pd.DataFrame(pairs, columns=["file_a", "file_b", "bits", "site_a", "site_b",
                                        "split_a", "split_b", "crosses_split"])


# ------------------------------------------------------------ site-based split

def split_by_site(df, ratios=(0.70, 0.15, 0.15), seed=42):
    """Give each whole site to one split, as close as possible to the ratios.

    Tries many site combinations and keeps the one with the best image counts
    and class balance, avoiding splits where a class is missing.
    """
    sites = sorted(df.site.unique())
    if len(sites) < 3:
        raise ValueError(f"need at least 3 dive sites for a site-disjoint split, found {len(sites)}")
    tables = [df.groupby("site").size().reindex(sites).to_numpy()[:, None]]
    for col in ("coral_class", "health_state"):
        known = df[df[col] != ""]
        if len(known):
            tables.append(pd.crosstab(known.site, known[col]).reindex(sites, fill_value=0).to_numpy())
    counts = np.hstack(tables).astype(np.float32)  # column 0 = all images, the rest = classes
    if 3 ** len(sites) <= 60_000:
        options = np.array(list(product(range(3), repeat=len(sites))))
    else:
        options = np.random.default_rng(seed).choice(3, size=(60_000, len(sites)), p=ratios)
    per_split = np.stack([(options == k).astype(np.float32) @ counts for k in range(3)], axis=1)
    share = per_split / counts.sum(axis=0)
    error = np.abs(share - np.array(ratios)[None, :, None]).sum(axis=1)
    missing = (per_split[..., 1:] == 0).sum(axis=(1, 2))
    score = 3 * error[:, 0] + missing + (error[:, 1:].mean(axis=1) if counts.shape[1] > 1 else 0)
    score[(per_split[..., 0] == 0).any(axis=1)] = np.inf
    best = options[int(np.argmin(score))]
    return {site: SPLITS[k] for site, k in zip(sites, best)}


# -------------------------------------------------------------------- running

def read_labels(path, files):
    """Match labels.csv to the files. Without it, the first folder name is the site."""
    cols = ["site", "coral_class", "health_state", "decision"]
    df = pd.DataFrame({"filename": files})
    if path is None:
        df["site"] = [f.split("/")[0] if "/" in f else "" for f in files]
        return df.reindex(columns=["filename", *cols], fill_value=""), []
    lab = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    lab.columns = lab.columns.str.strip().str.lower()
    if not {"filename", "site"} <= set(lab.columns):
        raise SystemExit("labels.csv needs at least the columns: filename, site")
    lab = lab.apply(lambda c: c.str.strip())
    lab["filename"] = lab.filename.str.replace("\\", "/", regex=False)
    by_name = {}
    for f in files:
        by_name.setdefault(f.split("/")[-1], []).append(f)
    exact = set(files)
    lab["filename"] = [f if f in exact or len(by_name.get(f, [])) != 1 else by_name[f][0]
                       for f in lab.filename]
    twice = lab.filename[lab.filename.duplicated()].unique()
    if len(twice):
        raise SystemExit(f"labels.csv lists these files more than once: {', '.join(twice[:5])}")
    lab = lab.reindex(columns=["filename", *cols], fill_value="")
    # 'Pigeon Island' and 'pigeon island ' must not become two different sites.
    for c in cols:
        lab[c] = lab[c].str.replace(r"\s+", " ", regex=True).str.lower()
    absent = sorted(set(lab.filename) - exact)
    return df.merge(lab, on="filename", how="left").fillna(""), absent


def write_variants(job):
    root, rel, out, name, variants, s = job
    base = resize_short_side(load_rgb(Path(root) / rel), s.short_side)
    for v in variants:
        target = Path(out) / "images" / v / name
        Image.fromarray(enhance(base, v, s)).save(target, quality=95, subsampling=0)


def contact_sheet(df, root, target, s, rows=6, cell=300):
    pick = df.sample(min(rows, len(df)), random_state=s.seed)
    sheet = Image.new("RGB", (cell * len(VARIANTS), 24 + cell * len(pick)), "white")
    draw = ImageDraw.Draw(sheet)
    for x, v in enumerate(VARIANTS):
        draw.text((x * cell + 8, 6), v, fill="black")
    for y, rel in enumerate(pick.filename):
        base = resize_short_side(load_rgb(Path(root) / rel), s.short_side)
        for x, v in enumerate(VARIANTS):
            tile = ImageOps.fit(Image.fromarray(enhance(base, v, s)), (cell - 4, cell - 4))
            sheet.paste(tile, (x * cell + 2, 24 + y * cell + 2))
    sheet.save(target)


def review_sheets(df, root, folder, per_page=40, cols=8, cell=200):
    """Thumbnails of the flagged images, so they can be skimmed page by page."""
    flagged = df[df.status == "review"]
    for start in range(0, len(flagged), per_page):
        part = flagged.iloc[start:start + per_page]
        sheet = Image.new("RGB", (cols * cell, -(-len(part) // cols) * (cell + 30)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, r in enumerate(part.itertuples()):
            x, y = k % cols * cell, k // cols * (cell + 30)
            tile = Image.fromarray(resize_short_side(load_rgb(Path(root) / r.filename), cell))
            sheet.paste(ImageOps.fit(tile, (cell - 4, cell - 4)), (x + 2, y + 2))
            # Pillow's built-in font may lack Sinhala or Tamil letters, so show the CSV row too.
            draw.text((x + 4, y + cell), f"row {r.Index + 2}: {r.reason}", fill="red")
            draw.text((x + 4, y + cell + 13), ascii(Path(r.filename).name)[1:-1][-30:], fill="black")
        folder.mkdir(exist_ok=True)
        sheet.save(folder / f"page_{start // per_page + 1:02d}.png")


def run(images, out, labels=None, variants=VARIANTS, s=Settings(), workers=None):
    images, out = Path(images).resolve(), Path(out).resolve()
    if not images.is_dir():
        raise SystemExit(f"image folder not found: {images}")
    if out == images or images in out.parents:
        raise SystemExit("choose an output folder outside the image folder")
    if (out / "images").exists():
        raise SystemExit(f"{out} already holds a run. Use a new --out folder.")
    files = sorted(p.relative_to(images).as_posix() for p in images.rglob("*")
                   if p.is_file() and p.suffix.lower() in READABLE | UNREADABLE)
    if not files:
        raise SystemExit(f"no images found in {images}")
    df, absent = read_labels(labels, files)
    warnings = [f"{len(absent)} rows in labels.csv have no image, e.g. {absent[0]}"] if absent else []

    with ProcessPoolExecutor(workers) as pool:
        print(f"Checking {len(files)} images...")
        checks = pd.DataFrame(pool.map(inspect, [(images, f, s) for f in files], chunksize=8))
        df = df.merge(checks, on="filename")
        # The reviewer's decision in labels.csv wins over the automatic flag.
        dropped = (df.decision == "drop") & (df.status != "rejected")
        df.loc[dropped, ["status", "reason"]] = ["rejected", "dropped by reviewer"]
        df.loc[(df.decision == "keep") & (df.status == "review"), "status"] = "ok"
        reject_exact_duplicates(df)
        kept = df.status != "rejected"

        df["split"] = ""
        has_site = kept & (df.site != "")
        if (kept & (df.site == "")).any():
            warnings.append(f"{int((kept & (df.site == '')).sum())} images have no dive site, "
                            "so they were left out of the split")
        try:
            df.loc[has_site, "split"] = df[has_site].site.map(split_by_site(df[has_site], seed=s.seed))
        except ValueError as e:
            warnings.append(f"no split made: {e}")

        df["output"] = ""
        df.loc[kept, "output"] = [f"{Path(f).stem}_{hashlib.sha1(f.encode()).hexdigest()[:8]}.jpg"
                                  for f in df[kept].filename]
        for v in variants:
            (out / "images" / v).mkdir(parents=True)
        print(f"Writing {int(kept.sum())} images x {len(variants)} variants...")
        list(pool.map(write_variants, [(images, r.filename, out, r.output, variants, s)
                                       for r in df[kept].itertuples()], chunksize=8))

    pairs = near_duplicates(df, s.near_duplicate_bits)
    crossing = int(pairs.crosses_split.sum())
    if crossing:
        warnings.append(f"{crossing} near-duplicate pairs sit in different splits. "
                        "Check near_duplicates.csv for wrong site names (possible leakage)")
    split = df[df.split != ""]
    if len(split):
        for name, target in zip(SPLITS, (70, 15, 15)):
            got = 100 * (split.split == name).mean()
            if abs(got - target) > 5:
                warnings.append(f"{name} holds {got:.0f}% of the images instead of {target}%, "
                                "because whole sites cannot be divided")
        for col in ("coral_class", "health_state"):
            table = pd.crosstab(split[split[col] != ""][col], split.split)
            for name in SPLITS:
                gone = [c for c in table.index if name not in table or table.loc[c, name] == 0]
                if gone:
                    warnings.append(f"{name} has no images of: {', '.join(gone)}")

    df.drop(columns="decision").to_csv(out / "manifest.csv", index=False)
    pairs.to_csv(out / "near_duplicates.csv", index=False)
    if kept.any():
        contact_sheet(df[kept], images, out / "preview.png", s)
        review_sheets(df, images, out / "review")
    report = {"images_found": len(df),
              "status": {k: int(v) for k, v in df.status.value_counts().items()},
              "split_images": {k: int((df.split == k).sum()) for k in SPLITS},
              "split_sites": {k: sorted(df[df.split == k].site.unique()) for k in SPLITS},
              "warnings": warnings, "variants": list(variants), "settings": asdict(s)}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description="Preprocess coral images for SCUBA-MAS")
    p.add_argument("--images", required=True, help="folder with the original images")
    p.add_argument("--out", required=True, help="new folder for the results")
    p.add_argument("--labels", help="CSV: filename, site, coral_class, health_state, decision")
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--workers", type=int)
    for name, default in asdict(Settings()).items():
        p.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    a = p.parse_args()
    s = Settings(**{k: getattr(a, k) for k in asdict(Settings())})
    r = run(a.images, a.out, a.labels, a.variants, s, a.workers)
    print("Status:", r["status"], "| Split:", r["split_images"])
    for w in r["warnings"]:
        print("WARNING:", w)
    print("Results are in", a.out)


if __name__ == "__main__":
    sys.exit(main())
