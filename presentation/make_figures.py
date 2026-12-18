"""Build the slide figures from dataset/ (run from the repo root: python presentation/make_figures.py)."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw

D, OUT = Path("dataset"), Path("presentation/figures")
GREEN, RED = (0, 170, 60), (220, 30, 30)


def find(n: str) -> Path:
    return next(D.glob(f"images/*/{n}_*.jpg"))


def boxes(img: Path):
    lab = Path(str(img).replace("images", "labels")).with_suffix(".txt")
    return [tuple(map(float, ln.split()[1:])) for ln in lab.read_text().splitlines() if ln.strip()]


def draw(img: Path, bxs, color, width=4):
    im = Image.open(img).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    for x, y, w, h in bxs:
        d.rectangle([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H], outline=color, width=width)
    return im


def fit(im: Image.Image, w: int, h: int) -> Image.Image:
    s = max(w / im.width, h / im.height)
    im = im.resize((int(im.width * s) + 1, int(im.height * s) + 1), Image.LANCZOS)
    left, top = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((left, top, left + w, top + h))


def grid(ims, cols, w, h, gap=10):
    rows = -(-len(ims) // cols)
    sheet = Image.new("RGB", (cols * w + (cols - 1) * gap, rows * h + (rows - 1) * gap), (255, 255, 255))
    for i, im in enumerate(ims):
        sheet.paste(fit(im, w, h), ((i % cols) * (w + gap), (i // cols) * (h + gap)))
    return sheet


OUT.mkdir(parents=True, exist_ok=True)
pos = ["001", "004", "015", "016", "018", "014"]
mosaic = [draw(find(n), boxes(find(n)), GREEN, 5) for n in pos]
grid(mosaic, 3, 640, 420).save(OUT / "mosaic.jpg", quality=88)

# 001: auto-label output (14 boxes, saved once as autolabel_001_before.jpg) vs the reviewed labels (7 boxes)
grid([Image.open(OUT / "autolabel_001_before.jpg").convert("RGB"), draw(find("001"), boxes(find("001")), GREEN, 5)],
     2, 640, 840).save(OUT / "review_001.jpg", quality=88)
occ = [draw(find("019"), boxes(find("019")), GREEN, 4), draw(find("014"), boxes(find("014")), GREEN, 5)]
grid(occ, 1, 900, 420).save(OUT / "occlusion.jpg", quality=88)

negs = [Image.open(find(n)).convert("RGB") for n in ("006", "024", "020")]
grid(negs, 3, 640, 420).save(OUT / "negatives.jpg", quality=88)
print(sorted(p.name for p in OUT.iterdir()))

# credits.tex: attribution for every photo shown in the slides (CC BY / BY-SA need it)
shown = {"001", "004", "014", "015", "016", "018", "019", "006", "024", "020"}
rows = [r for r in csv.DictReader(open("docs/sources.csv", encoding="utf-8")) if r["file"][:3] in shown]
esc = lambda s: s.replace("&", r"\&").replace("_", r"\_").replace("#", r"\#")  # noqa: E731
lines = [
    rf"{r['file'][:3]} & {esc(r['author'][:38])} & {esc(r['license'])} \\"
    for r in sorted(rows, key=lambda r: r["file"])
]
head = "\\begin{tabular}{@{}lll@{}}\n\\toprule\nNo. & Author & Licence \\\\\n\\midrule\n"
table = head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
Path("presentation/credits.tex").write_text(table, encoding="utf-8")
print(len(lines), "credit rows")
