# Hazardous Item Dataset Curation and Quality Pipeline

Prototype YOLO dataset for detecting pressurized gas cylinders, with an automated quality check.

## Dataset at a glance
24 public Wikimedia Commons images (CC BY / BY-SA / CC0), one class `gas_cylinder`:

| Split | Images | Positive | Negative | Boxes |
|---|---|---|---|---|
| train | 17 | 13 | 4 | 63 |
| val | 7 | 5 | 2 | 52 |
| total | 24 | 18 | 6 | 115 |

Labels were pre-drawn with Roboflow auto-label, then every positive image was reviewed and corrected by hand
against `docs/labeling_guideline.md` (extinguishers removed, hidden rear cylinders dropped, boxes tightened).
The 6 negatives (empty `.txt`) include hard cases: cylinders only printed on a machine, a lone extinguisher,
scrap metal. Distant or heavily hidden cylinders are deliberately not labeled (30 % visibility rule).

## Layout
- `dataset/` : images, YOLO labels (`images|labels/{train,val}`) and `dataset.yaml` (1 class: `gas_cylinder`).
- `docs/labeling_guideline.md` : annotation rules. `docs/sources.csv` : source, author and licence of each image.
- `dataset_qa/` : the validator (`validator.py` checks, `cli.py` report and exit codes).
- `validate_dataset.py` : entry point. `tests/` : pytest suite.
- `fetch_images.py` + `urls.txt` : image sourcing from Wikimedia Commons. `Dockerfile` : validator image.
- `presentation/` : slides (`main.pdf`, source `main.tex`, 12 slides + 1 backup with photo credits).
- `.github/workflows/ci.yml` : ruff, pytest, validator `--strict` on `dataset/`, Docker build and run.

## Usage
```
pip install -r requirements.txt
python validate_dataset.py dataset/dataset.yaml            # text report
python validate_dataset.py dataset/dataset.yaml --json     # machine-readable
python validate_dataset.py dataset/dataset.yaml --strict   # warnings fail too
```
Exit code: 0 ok, 1 errors found, 2 bad `dataset.yaml`.

Docker (the dataset is mounted, not baked into the image):
```
docker build -t dataset-qa .
docker run --rm -v "$PWD/dataset:/data:ro" dataset-qa /data/dataset.yaml --strict
```

## Sourcing images
List hand-picked Wikimedia Commons files in `urls.txt` (see the header comments), then:
```
python fetch_images.py              # dry run: shows name, licence, author, size; downloads nothing
python fetch_images.py --download   # downloads to dataset/images/<split>/ and writes docs/sources.csv
```
Only public domain, CC0, CC BY and CC BY-SA are accepted (NC, ND and unknown licences are rejected).
Large originals are downscaled to 1280 px wide by Commons. Negatives (`neg`) get an empty label file.
`sources.csv` records the real size of each downloaded file and only the author's name.

File numbers are stable: write `014 File:Name.jpg` to fix the number (`014_name.jpg`). A line without a number
gets the next free one (highest + 1), so a new image can go anywhere in `urls.txt` and no file is renamed.
A number used twice is an error. Re-running `--download` skips files that already exist.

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
