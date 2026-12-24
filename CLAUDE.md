# SCUBA-MAS coral image preprocessing: guideline for Claude Code

## Goal
Preprocess about 3,000 Sri Lankan underwater coral photos automatically, in one command, for a final-year research project. The result feeds a comparison of DINOv3 ViT-B/16 and BioCLIP 2 (both with LoRA), with two outputs: coral class and health state (healthy, bleached, dead).

The user cannot check images one by one. Never ask them to. Automate everything, and show only the flagged images as thumbnail pages.

## What is already here
- `coral_preprocess.py`: the full pipeline. Use it and extend it. Do not rewrite it.
- `test_coral_preprocess.py`: tests. Run them after any code change.
- `requirements.txt`: packages. Needs Python 3.10 or newer.

## Steps to follow
1. Create a virtual environment, install the requirements, run `python -m pytest -q`.
2. Look at the image folder. Report the number of files, the formats and the folder structure. Ask the user only this: which folder or file tells us the dive site of each image?
3. If the photos are HEIC or RAW, convert copies to JPG first. Keep the originals.
4. Prepare the sites in one of two ways:
   - One folder per dive site, for example `coral_images/pigeon_island/001.jpg`. No CSV is needed.
   - A `labels.csv` with `filename,site,coral_class,health_state`. The last two columns may be empty until labelling is done.
5. Trial run: copy about 100 images from at least 3 sites into a trial folder and run the pipeline on it. Look at `preview.png` and `report.json` yourself and tell the user what you see.
6. Full run:
   `python coral_preprocess.py --images coral_images --labels labels.csv --out processed_v1`
   Leave out `--labels` if the folders are the sites. Each run needs a new `--out` folder outside the image folder.
7. Report the counts, the split per site and every warning. Then point the user to the `review` pages.

## What the pipeline does
| Step | Rule |
|---|---|
| Check | Damaged, blank, unsupported and very small files are rejected automatically |
| Flag | Blurry, too dark or too bright images are marked `review` but still kept |
| Duplicates | Exact copies are removed. Similar images are listed in `near_duplicates.csv` |
| Split | Whole dive sites go to train, val or test, as close to 70/15/15 as possible |
| Resize | Shorter side becomes 512 px. Small images are not enlarged |
| `raw` | Resize only. This is the baseline |
| `lab` | CIELAB, with a* and b* moved halfway to neutral, at most 15 units. L* is not changed |
| `clahe` | CLAHE on L* only, clip limit 2.0, 8 x 8 tiles |
| `lab_clahe` | `lab`, then `clahe` |

## Output
- `images/<variant>/`: the same file names in all four versions
- `manifest.csv`: one row per original image, with status, reason, site, labels, split and output name
- `review/page_01.png` and so on: thumbnails of flagged images
- `near_duplicates.csv`, `preview.png`, `report.json`

To remove a flagged image, put `drop` in a `decision` column of `labels.csv` and run again. `keep` clears the flag. Images with no decision are kept.

## Rules that must not be broken
1. Never change, move or delete an original image.
2. Never split images randomly. One dive site belongs to one split only. If there are fewer than 3 sites, stop and tell the user.
3. Never delete blurry or bright images automatically. Bleached coral is naturally smooth and bright, so this would remove bleached samples.
4. Do not raise `lab_strength` to 1. Full correction makes close-ups of bleached and healthy coral almost the same colour.
5. Do not apply CLAHE to the R, G and B channels separately. It changes the colours.
6. All four versions must use the same images and the same split.
7. Tune settings on the validation split only. Use the test split once, at the end.
8. Do not invent site names or labels. Class and health labels must come from the team and the oceanology advisor.
9. Do not claim that CIELAB or CLAHE improves accuracy until the ablation shows it.

## Not part of this pipeline
- Augmentation belongs in the training code, on the training split only. Use flips, crops and small rotations. Avoid strong hue or saturation changes, because colour carries the health label.
- Mean and standard deviation normalisation belongs in the training code. Take the values from each model's own image processor.
- CoralSCOP masking is optional in the proposal and is not built here.

## Ablation
Train each model on `raw`, `lab`, `clahe` and `lab_clahe` with the same settings and seeds. Compare Macro F1 and Macro Recall on the validation split, and report recall for bleached coral separately. If `raw` is as good as the others, use `raw`: that is a valid research result.

The FastAPI backend must call `preprocess_image()` from this file with the winning version, so that the app and the training use identical preprocessing.

## Notes on "DATA SET 1" (Google Drive, checked 24 Dec 2026)
This is only a sample of the full image collection. For the full set, make a new `labels.csv` and split by real dive site.
- 334 JPGs, 293 unique. `Coral Images` and `Kayankerni/New folder` hold the same 41 photos.
- Only two dive sites: Kalkudah (16 May 2024) and Kayankerni (17 May 2024). Most images are 4K GoPro video frames.
- `labels.csv` groups the images by transect, because two sites are too few. This split is provisional: it is not site-disjoint. Kayankerni folders 10 and 11 stay together because both contain frames of video GX010771.
- The 112 `.cpc` files are CPCe annotations with 25 points each, collected in `cpce_points.csv`. Do not guess what a code means: get the code list from the team. Many frames hold several corals, so one class per whole image will often be wrong.
