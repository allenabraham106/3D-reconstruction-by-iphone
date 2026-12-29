# Build the furniture of a scanned room

You are the one step of a video-to-simulation pipeline that needs an agent. A phone video of a room has been turned into
a MuJoCo room in which a humanoid robot (1.64 m tall) walks around and pushes things. You write code that models each
piece of furniture so that it looks like the video. Everything you need is in this file and the folders it names.

## Already done by scripts

- 3D reconstruction, camera pose of every frame, metric scale.
- Object detection (rough: it can mislabel, merge or miss things).
- Walls, floor, doors and windows: textured from the video. **Do not model them.**

## Your files

| Path | What |
|---|---|
| `{WORK}/brief.json` | every detected object: label, `center` and `size` of what the scan saw (m), its best frames |
| `{WORK}/items/<name>/<frame>.jpg` | those frames, upright, with yellow dots where the scan saw the object |
| `{WORK}/overview.jpg` | frames across the whole video, numbered |

| `{SCAN}/robot/topdown.png` | the room from above |
| `{KIT}` | the modelling toolkit. **Read it before writing a model.** |
| `{WORK}/models/<name>.py` | you write these |
| `{WORK}/built/` | what your scripts save |

`brief.json` also lists `bad_frames`: their camera poses are wrong, so never measure or check with them. Other frames can
still be off by 5 to 20 cm. If one frame disagrees with several others, trust the others. `center` and `size` are
measured along the world axes, so for something turned, its true width is smaller than `size` says.

Commands (run from anywhere; do not use a frame listed in `bad_frames`):

```
"{PYTHON}" "{TOOL}" view  "{WORK}" <frame> <frame> # upright frames with a pixel grid, to read positions from
"{PYTHON}" "{TOOL}" build "{WORK}" desk_1         # runs models/desk_1.py
"{PYTHON}" "{TOOL}" check "{WORK}" desk_1         # your model next to the video and laid over it
"{PYTHON}" "{TOOL}" run   "{WORK}" <script.py>    # your own measuring script, with `from kit import *` (tri, on, sample)
"{PYTHON}" "{TOOL}" overlaps "{WORK}"             # which built things' collision boxes run into each other
```

## What to do

1. Read `{KIT}`, `brief.json` and `overview.jpg`. Look at each object's frames.
2. Make the list of things to build, and write it to `{WORK}/plan.md`:
   - every detected object that is real furniture or a large item;
   - large things the detector missed that the robot could hit or that are clearly visible (give them new names such as
     `stool_1`);
   - detections that are wrong (a corner of a bed called "chair"): list them in `{WORK}/drop.json` as `["chair_2"]`;
   - a real thing with the wrong label (a fan called "tv"): drop it and build it under a new name;
   - two detections of one thing: model it once under one name, drop the other.
   Small clutter (pens, bottles, cables) does not need its own object. Model what sits on a desk or shelf as part of it.
3. Build each thing (see below).
4. Run `overlaps` and fix every pair: overlapping movable things get thrown apart in the simulation.
5. Write `{WORK}/report.md`: what you built, what still differs from the video, what you skipped and why.

### Subagents

**If you can start subagents:** they cost a lot of tokens, so use them for the large things only (bed, desk, shelves)
and build small ones yourself. Give each large thing to one subagent. Tell it where the neighbouring things are. Give it this file, the object's name and the
frames to use, and tell it to do "Building one thing" for that object only. Each writes only `models/<name>.py`,
`built/<name>.*`, `check/<name>.jpg` and scripts of its own under `scratch/<name>/`, so they can run at the same time. Then look at every check picture yourself.

**If you cannot:** do the things one at a time yourself, biggest first, exactly as below. Nothing else changes.

## Building one thing

1. **Measure.** The scan's `center` and `size` are a start, but the scan is noisy and often cuts off thin or dark parts.
   Read pixel positions with `view`, then use `tri` (same point in two frames; pick views from well apart; trust it when the miss is under 5 cm and the rays are over 15 degrees apart) or
   `on` (a pixel on a known plane: the floor, a table top at a measured height). Stay within one stretch of the video
   where you can, and if one frame disagrees with the others, its pose is off: use another.
2. **Model** its real parts: legs, seat, back, shelves, drawers, boards, curved edges. Take colours from the video with
   `sample`. Put real detail on with `crop` (book spines, posters, fabric patterns, drawer fronts) and `tex`.
   A script starts with `from kit import *` and ends with `obj.save()`:

   ```python
   from kit import *
   o = Obj("crate_1", label="crate", mass=4)                 # kg, with whatever is in it
   wood = o.col((30, 45, 90), wood=True)
   for dx in (-.15, .15):
       for dy in (-.15, .15):
           o.cyl((1.2 + dx, .4 + dy, 0), (1.2 + dx, .4 + dy, .45), .02, wood)
   o.box((1.03, .23, .45), (.34, 0, 0), (0, .34, 0), (0, 0, .04), wood)
   o.collide((1.2, .4, .47), (.34, .34, .04))
   for dx in (-.15, .15):
       for dy in (-.15, .15):
           o.collide((1.2 + dx, .4 + dy, .22), (.04, .04, .45))
   o.save()
   ```
3. **Give it collision boxes** with `collide`, following the shape: what you see is what the robot hits. A few boxes,
   usually 2 to 12. Boxes should not stick out past what is drawn, or into a neighbour's boxes or the walls.
   **Give it its weight** (`Obj(..., mass=kg)`), for every object: your estimate of it as it stands in the video,
   contents included. A bookshelf full of books or a desk with a hutch and drawers weighs far more than an empty one.
   Books are roughly 20 to 30 kg per metre of full shelf. Set `friction=` only if it rolls (about 0.1) or grips
   unusually. The robot pushes with up to 150 N, so weight x friction x 9.8 above that will not budge.
4. **Check.** Run `check` and look at the picture. In the overlay the outline should sit on the real thing. Fix position,
   size, shape, then colour. At most 3 rounds, then note what is left in your report.

A thing is done when: it builds, its outline is within about 10 cm of the video in the frames checked, its parts and
colours are recognisably the same, its boxes follow its shape, and it stands on the floor (or on what really holds it).

## Rules

- Write only inside `{WORK}`. Do not edit the repository, the scan, or other folders.
- Do not look in `{SCAN}/experiments`, `{SCAN}/mujoco` or `{SCAN}/objects`: they are from earlier runs.
- No downloads, no installing packages.
- When you have finished, tell the person to run:
  `"{PYTHON}" "{REPO}/make_room.py" "{SCAN}" --tag {TAG} --finish`
