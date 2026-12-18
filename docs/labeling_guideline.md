# Labeling guideline: `gas_cylinder`

One class (id `0`): **pressurized gas cylinder**. Goal: flag pressurized containers before they reach the incinerator.
Format: YOLO, `0 x_center y_center width height`, normalized to [0, 1]. One `.txt` per image, same file name.

## 1. What counts as a gas cylinder
Label an object if it is a **rigid, cylindrical or bottle-shaped container for compressed or liquefied gas**
and at least one of these is visible: valve, valve guard or collar, regulator, neck, or the typical domed shoulder.
Includes: industrial and welding cylinders, breathing-air cylinders, LPG/propane bottles (any size, any colour),
cylinders lying down, rusty or damaged ones, cylinders in cages or racks, and a cylinder on fire or leaking.

## 2. What to ignore (never box)
- **Fire extinguishers**, even next to cylinders (red body, hose or horn, hand lever). Separate hazard, other class later.
- Drums, barrels, buckets, paint tins, IBC totes, pipes, rollers, boilers and tanks without a valve or neck.
- Pictures, drawings and signs showing cylinders (the vending machine in `006`).
- Disposable camping cartridges (out of scope for this prototype, to be decided with the team).

## 3. How to draw the box
- **Tight** box around the visible cylinder body, including valve and cap. Exclude hoses, cables, cage bars, people.
- **One box per cylinder**, also in racks and stacks. Boxes of touching cylinders may overlap.
- Lying or tilted cylinder: axis-aligned box around the whole visible object.

## 4. Edge cases
| Case | Rule |
|---|---|
| Partly hidden (by a person, cage, box, other cylinders) | Box the **visible part** if at least ~30 % of the cylinder is visible and it is clearly identifiable. Otherwise skip. |
| Cut by the image border | Box up to the border if at least ~30 % is visible. |
| Seen through a mesh or cage | Label it; draw the box on the cylinder, not on the cage. |
| Distant or tiny | Label if the shortest box side is at least ~12 px on the 1280 px image. Smaller: skip. The validator warns below 8 px. |
| Rear row or second rack behind the first | Box a cylinder only if at least ~30 % of its body is visible (not just the cap) and it is clearly a cylinder. Cylinders hidden behind shelves, bars or other cylinders are skipped. |
| Very dense pile (dozens touching) | Not used in this dataset: it cannot be labeled reliably. |
| Large pressure vessel with valves and gauges (`002`) | **Include**: it is a pressurized container the model must flag. |
| Oversized, valve-less rusty tank (removed `009`) | Exclude; if unsure, do not include the image. |
| Unsure whether it is a cylinder | Do not box; note the image in the review list. |

Skipped objects are not marked: YOLO treats them as background. That is why the 12 px and 30 % thresholds exist.

## 5. Negative images
No cylinder anywhere: empty `.txt` file. Hard negatives kept on purpose: printed cylinders on a machine (`006`),
lone extinguisher (`024`), round scrap and drums (`020` to `022`, `025`). Check each negative at full size for a hidden cylinder
(one was found behind a skip and moved to positives, `023`).

## 6. Consistency checks
1. Tool: Roboflow auto-label (box model, prompt "gas cylinder"), then manual review of every image against this guideline. Label each image once; review the whole set again after the last image.
2. Run `python validate_dataset.py dataset/dataset.yaml`: it must report 0 errors.
3. Review every `tiny_box` and `duplicate_box` warning by hand.
