# Gas Cylinder Detection — Labeling Guideline

## Class
- ID 0: `gas_cylinder`
- Single class. Do not distinguish LPG, oxygen, CO2, etc.

## What Counts
- Complete cylinder body visible
- Cylinder body + valve visible
- Tilted or lying cylinder
- Partially occluded but body contour recognizable (≥30% visible)
- Distant cylinder if bounding box short side ≥ 10 px

## What to Ignore
- Only valve or cap visible, body hidden
- Cylinder in reflection or mirror
- Cylinder pattern on signs, posters, screens
- Fire extinguishers, metal drums, pipes (hard negatives — do not label as gas_cylinder)

## Occlusion / Cut-off Rules
| Visible portion | Action |
|---|---|
| ≥ 30% | Annotate; box encloses ONLY visible part |
| < 30% | Do not annotate |
| Cut by image edge | Treat as occlusion; use same 30% rule |

## Box Drawing
- Axis-aligned rectangle, no rotation
- Tightly enclose visible cylinder body contour
- Do NOT infer or include hidden parts
- No padding around the object

## YOLO Format
Each line: `0 x_center y_center width height`
All values normalized to [0, 1], 6 decimal places.
Images without cylinders: empty .txt file.


## Why 30%: A publicly available gas cylinder dataset uses the same 30% visibility rule and explicitly states that "distant or heavily hidden cylinders are deliberately not labeled" . Other datasets also use 30–40% as the threshold for annotating partially occluded objects .