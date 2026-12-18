# Hazardous Item Dataset Curation and Quality Pipeline

Prototype YOLO dataset for detecting pressurized gas cylinders, with an automated quality check.

## Layout
- `dataset/` : images, YOLO labels (`images|labels/{train,val}`) and `dataset.yaml` (1 class: `gas_cylinder`).
- `docs/labeling_guideline.md` : annotation rules. `docs/sources.csv` : source, author and licence of each image.
- `dataset_qa/` : the validator (`validator.py` checks, `cli.py` report and exit codes).
- `validate_dataset.py` : entry point. `tests/` : pytest suite.

## Usage
```
pip install -r requirements.txt
python validate_dataset.py dataset/dataset.yaml            # text report
python validate_dataset.py dataset/dataset.yaml --json     # machine-readable
python validate_dataset.py dataset/dataset.yaml --strict   # warnings fail too
```
Exit code: 0 ok, 1 errors found, 2 bad `dataset.yaml`.

Docker: `docker build -t dataset-qa . && docker run --rm -v "$PWD/dataset:/data" dataset-qa`

## Sourcing images
List hand-picked Wikimedia Commons files in `urls.txt` (see the header comments), then:
```
python fetch_images.py              # dry run: shows name, licence, author, size; downloads nothing
python fetch_images.py --download   # downloads to dataset/images/<split>/ and writes docs/sources.csv
```
Only public domain, CC0, CC BY and CC BY-SA are accepted (NC, ND and unknown licences are rejected).
Large originals are downscaled to 1280 px wide by Commons. Negatives (`neg`) get an empty label file.

## Checks
Errors: corrupt image, missing label file (a negative image needs an empty `.txt`), orphan label, wrong field
count, unknown class id, coordinates outside [0, 1], width or height <= 0, box outside the image,
same image in train and val (leakage), empty split.
Warnings: box smaller than `--min-box-px` (default 8 px), duplicate box (IoU >= 0.95), duplicate image,
fewer than `--min-negatives` negative images (default 3).

## Development
```
pip install -r requirements-dev.txt
ruff check . && pytest
```
