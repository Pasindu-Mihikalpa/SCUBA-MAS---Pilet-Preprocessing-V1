# SCUBA-MAS---Pilet-Preprocessing-V1

## Pilot preprocessing (DATA SET 1)

`processed_v1/` holds the preprocessed images. The originals stay on Google Drive.

- `processed_v1/images/raw`, `lab`, `clahe`, `lab_clahe`: the same 293 images in four versions
- `processed_v1/manifest.csv`: source file, status, transect, split and output name of every image
- `processed_v1/review/`: thumbnails of the 8 images flagged as blurry (kept in the set)
- `processed_v1/preview.png`, `report.json`, `near_duplicates.csv`

The split is provisional: it is by transect, because this sample has only two dive sites.

To repeat it, put the originals in `data/` using the paths in `labels.csv`, then run:

    python coral_preprocess.py --images data --labels labels.csv --out processed_v2
