import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image

import coral_preprocess as cp


def lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def reef(seed, size=(300, 400), tint=(0.5, 0.9, 0.85)):
    rng = np.random.default_rng(seed)
    small = rng.integers(40, 220, (12, 16, 3), dtype=np.uint8)
    img = cv2.resize(small, size[::-1], interpolation=cv2.INTER_CUBIC).astype(float)
    img += rng.normal(0, 12, img.shape)
    return np.clip(img * tint, 0, 255).astype(np.uint8)


def save(path, rgb, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, **kw)


def test_lab_moves_cast_towards_grey_and_keeps_lightness():
    img = reef(1, tint=(0.75, 0.9, 0.9))
    before, after = lab(img), lab(cp.enhance(img, "lab"))
    assert np.linalg.norm(after[..., 1:].mean((0, 1))) < 0.7 * np.linalg.norm(before[..., 1:].mean((0, 1)))
    assert abs(before[..., 0].mean() - after[..., 0].mean()) < 1


def test_shift_is_capped():
    img = np.full((300, 300, 3), (0, 160, 160), np.uint8)
    s = cp.Settings(lab_strength=1.0, lab_max_shift=5)
    d = lab(img)[0, 0, 1:] - lab(cp.enhance(img, "lab", s))[0, 0, 1:]
    assert np.abs(d).max() < 6.5


def test_clahe_raises_contrast_but_not_average_colour():
    img = (reef(2) * 0.3 + 90).astype(np.uint8)
    before, after = lab(img), lab(cp.enhance(img, "clahe"))
    assert after[..., 0].std() > 1.2 * before[..., 0].std()
    assert np.abs(after[..., 1:].mean((0, 1)) - before[..., 1:].mean((0, 1))).max() < 1.5


def test_raw_is_unchanged_and_all_variants_are_repeatable():
    img = reef(3)
    assert np.array_equal(cp.enhance(img, "raw"), img)
    for v in cp.VARIANTS:
        assert np.array_equal(cp.enhance(img, v), cp.enhance(img, v))


def test_exif_rotation_is_applied(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    save(tmp_path / "a.jpg", reef(4), exif=exif)
    assert cp.load_rgb(tmp_path / "a.jpg").shape == (400, 300, 3)


def test_bytes_and_path_agree(tmp_path):
    save(tmp_path / "a.png", reef(5))
    p = tmp_path / "a.png"
    assert np.array_equal(cp.preprocess_image(p, "lab_clahe"), cp.preprocess_image(p.read_bytes(), "lab_clahe"))


@pytest.mark.parametrize("n_sites", [4, 9, 25])
def test_split_never_shares_a_site(n_sites):
    rng = np.random.default_rng(n_sites)
    df = pd.DataFrame({"site": [f"s{i}" for i in rng.integers(0, n_sites, 3000)],
                       "coral_class": rng.choice(["acropora", "porites"], 3000),
                       "health_state": rng.choice(["healthy", "bleached", "dead"], 3000)})
    m = cp.split_by_site(df)
    assert m == cp.split_by_site(df)
    assert set(m.values()) == set(cp.SPLITS)
    if n_sites > 8:
        assert abs((df.site.map(m) == "train").mean() - 0.7) < 0.08


def test_split_needs_three_sites():
    with pytest.raises(ValueError):
        cp.split_by_site(pd.DataFrame({"site": ["a", "b"], "coral_class": "", "health_state": ""}))


def test_full_run_with_bad_files(tmp_path):
    src = tmp_path / "in put"
    rows = []
    for i in range(20):
        rel = f"site{i % 5}/img{i}.jpg"
        save(src / rel, reef(100 + i))
        rows.append({"filename": f"img{i}.jpg", "site": f"Site {i % 5}" + " " * (i % 2),
                     "coral_class": "Porites", "health_state": "healthy"})
    data = (src / "site0/img0.jpg").read_bytes()
    (src / "site1/cut.jpg").write_bytes(data[: len(data) // 3])   # truncated
    (src / "site1/copy.jpg").write_bytes(data)                    # exact duplicate
    (src / "site1/phone.heic").write_bytes(b"x")
    save(src / "site3/smooth.png", cv2.GaussianBlur(reef(8), (0, 0), 25))
    save(src / "site2/tiny.jpg", reef(7, (100, 100)))
    save(src / "site2/blank.png", np.full((300, 300, 3), 9, np.uint8))
    save(src / "රීෆ්/img0.png", reef(300))                        # same stem, Sinhala folder
    originals = {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv", index=False)

    r = cp.run(src, tmp_path / "out", tmp_path / "labels.csv", workers=2)
    m = pd.read_csv(tmp_path / "out/manifest.csv", keep_default_na=False).set_index("filename")
    for bad in ("site1/cut.jpg", "site1/phone.heic", "site2/tiny.jpg", "site2/blank.png"):
        assert m.loc[bad, "status"] == "rejected"
    assert (m.reason.str.startswith("duplicate of")).sum() == 1
    used = m[m.split != ""]
    assert used.groupby("site").split.nunique().max() == 1 and used.site.nunique() == 5
    kept = m[m.status != "rejected"]
    assert kept.output.is_unique
    for v in cp.VARIANTS:
        assert {p.name for p in (tmp_path / "out/images" / v).iterdir()} == set(kept.output)
    assert all(p.read_bytes() == b for p, b in originals.items())
    assert m.loc["site3/smooth.png", "status"] == "review"  # flagged but still kept
    assert (tmp_path / "out/review/page_01.png").exists()
    assert any("no dive site" in w for w in r["warnings"])


def test_conflicting_copies_are_rejected():
    df = pd.DataFrame({"filename": ["a", "b"], "status": "ok", "reason": "", "pixel_hash": "h",
                       "site": "x", "coral_class": "porites", "health_state": ["healthy", "dead"]})
    cp.reject_exact_duplicates(df)
    assert (df.status == "rejected").all()
