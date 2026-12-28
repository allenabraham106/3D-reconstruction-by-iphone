# Cleaning up a scan's furniture (instructions for an agent)

You are given a scan folder, `out/<scan>/`. Replace rough furniture meshes with a few boxes each. The same boxes are drawn
and collided with, so gaps (under a desk, between chair legs) must be real gaps.

## Rules
- Only write to `out/<scan>/objects/shapes/`. Never edit the scan (`robot/`, `frames/`, `objects.json`, `objects.npz`).
- Measurements come from the scanned points. Use the photos to decide *which parts exist*, not how big they are.
- Skip objects that are not `movable` in `objects/objects.json`. Leave soft or irregular things (bed covers, plants) unless a
  few boxes clearly beat the scan.

## For each object
Run from the repo root with `.venv`'s Python.

1. `python sim/mujoco/shapes.py look out/<scan> <name>`, then look at `objects/shapes/<name>/look_photos.jpg` (phone frames
   may be sideways) and `look_views.png` (plan, front, side; 10 cm grid).
2. Write `objects/shapes/<name>.json` (format at the top of `shapes.py`). Name each part. 3 to 8 parts.
3. `python sim/mujoco/shapes.py fit out/<scan> <name>`. It nudges the parts onto the points and scores them. It only
   fine-tunes (12 cm, 30 degrees), so your first guess must be close. The previous file is kept as `*.before_fit.json`.
4. Look at `check_photos.jpg` and `check_views.png`. Fit can shrink or move a part into nonsense to raise the score: check
   that every part still matches something in the photos, and that legs and panels reach the floor. Fix and repeat.
5. Stop after 4 rounds. If the shape is not clearly better than the scan, delete the json.

## Finish
`python -m robot_link.physics out/<scan>` rebuilds the room. Report each object's two scores, what you changed, and what
you are unsure of. A person opens the room with `--open` to judge it.
