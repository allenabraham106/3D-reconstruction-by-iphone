# sim/mujoco: scanned room -> MuJoCo scene

Takes the output of this repo's reconstruction (`run.py`) and builds a MuJoCo scene of the scanned room or apartment that a
robot can be dropped into, plus two scripts to move a camera or a humanoid around in it. Optionally the furniture is split into
separate bodies that can be pushed and picked up. Work in progress: the humanoid does not walk under physics yet.

```
phone video ──► run.py ──► build_snapped_scene.py ──► view / check ──► walk_camera.py / place_humanoid.py
                out/<scan>/robot/        out/<scan>/mujoco/<scene>/
```

## Video to room with agent-built furniture

Install first, from the repo root (video input also needs `ffmpeg` on PATH):

```bash
pip install -r requirements.txt -r sim/mujoco/requirements.txt
pip install ultralytics open3d      # finding the objects and briefing the agent; ultralytics is AGPL-3.0
```

Then:

```bash
python make_room.py <video or out/<scan>>          # reconstruct, find objects, walls and wall textures, brief the agent
#   then point a coding agent at out/<scan>/room_furniture/START_HERE.md
python make_room.py out/<scan> --finish            # its models into the room, with matching collision, nothing overlapping
python make_room.py out/<scan> --open              # walk Pioneer around in it
```

The agent step needs any coding agent that can read files, run commands and look at images; its instructions are in
[agent/FURNITURE_AGENT.md](agent/FURNITURE_AGENT.md). Subagents are optional. No API key or model is built in.
It runs code the agent writes on your computer, and sends frames of your video to the agent's model.

`--finish` also takes apart anything that starts out overlapping (scan collision that cuts into a model is removed, a model
standing in a wall or in another model is moved sideways). Pieces start asleep, so an overlap would otherwise stay hidden
until Pioneer touched them and then throw them apart. It warns about anything that still moves by itself.

## 1. Reconstruct the room

```bash
python run.py IMG_1234.MOV --out out        # see the main README; ~1-2 h on 4 CPU cores for 1-2 min of video
```

Several walks of the same place can be merged first with `recon/merge_scans.py` (see the main README). The scene builder reads
only `out/<scan>/robot/`, so an ARKit capture or a hybrid / ViPE run works too, as long as that folder has:

| File | Used for |
|---|---|
| `mesh_metric.ply` | the visual mesh, and the wall points the walls snap to (metres, Z up, floor at Z=0) |
| `map_metric.ply` | the floor texture |
| `voxels.npz` | furniture collision (5 cm obstacle map) |
| `occupancy_with_inferred.pgm` + `.yaml` | the walkable floor plan (walls, floor), and the planner in `walk_camera.py` |

Scale: video-only scans get their metres from an assumed phone height (1.4 m), which was about 15% low on the iPhone scans
tried. Measure one real dimension and use `--scale`, or use an ARKit capture (metric). HLG HDR video needs an ffmpeg with
the `zscale` filter, otherwise frames.py falls back to a plain conversion and colours come out washed out.

## 2. Build the MuJoCo scene

```bash
pip install -r sim/mujoco/requirements.txt
S=sim/mujoco; ROBOT=out/<scan>/robot; O=out/<scan>/mujoco        # out/ is gitignored; a scene is 100+ MB
python $S/build_snapped_scene.py $ROBOT $O/scene                  # also --scale, --faces, --height, --max-z, --min-z, --hull-threshold
```

| Part | How it is made | Collision |
|---|---|---|
| Walls | the walkable footprint simplified to straight edges, each moved onto the dense layer of scan points next to it, one 10 cm slab per edge | boxes |
| Floor | a flat mesh over the footprint with a colour-graded top-down texture (dark blobs removed); the scan's own floor triangles are dropped so it shows | plane at z=0 |
| Visual mesh | the scan inside the footprint (about 600k faces, one colour per face, since MuJoCo meshes have no vertex colours); geometry above `--max-z`, floating bits and small holes cleaned | none |
| Furniture | the voxel map (ignoring anything under `--min-z`) smoothed into a watertight surface and split into convex pieces with CoACD (`--hull-threshold`, lower = tighter) | convex hulls |

Collision geoms are in group 3 (hidden by default). The scan mesh is visual only, because MuJoCo collides a mesh as its convex
hull, which is useless for a whole room.

### Separate objects (optional)

```bash
pip install ultralytics                                             # only for this step; AGPL-3.0, unlike the rest of the repo's tools
python $S/segment_objects.py out/<scan>                             # -> out/<scan>/objects/ (~8 min on 4 CPU cores for 300 keyframes)
python $S/build_snapped_scene.py $ROBOT $O/scene_objects --objects out/<scan>/objects
```

`segment_objects.py` runs an open-vocabulary detector (YOLOE, text prompts) on the keyframes, casts every mask onto the scan mesh
and merges the views that show the same thing. `--classes "couch:60,tv"` picks what to look for: `name:kg` becomes a movable body
of that weight, a bare name is found but stays part of the room. Detections are cached, so a re-run takes about 30 s
(`--redetect` starts over). Check `objects/objects.json` before building: set `movable` to false for anything that is bolted down
(a kitchen counter labelled "desk", say). Weights per class are typical values, not measured.

The builder cuts each movable object out of the room and gives it a free joint, its own mesh and its own convex pieces, trimmed so
that nothing starts inside anything else. Unseen parts are guessed: furniture is extended down to the floor, a table top gets
legs, a seat continues under its pillows. Objects start asleep (needs MuJoCo 3.4): each stays exactly as scanned until something
touches it. The log says which ones would tip over once touched (leaning pillows, a lamp whose foot was never filmed).

In the model, `<name>` is the body, `<name>_free` its joint, `<name>_visual` the mesh and `<name>_col_*` the collision pieces.

For scans from video it also squares the wall outline to the room's main direction, and then paints flat walls and floor
with textures from the photos (`paint_walls.py`; `--no-paint` keeps the raw scan). This changes looks only, not collision.

## 3. Check and view

```bash
python $S/check_scene.py $O/scene          # ball on the floor, balls thrown at the walls, previews -> <scene>/previews/
python $S/render_preview.py $O/scene x     # oblique views with the walls hidden

mjpython $S/view_scene.py $O/scene         # macOS needs mjpython; `python -m mujoco.viewer` crashed on the Mac tried
```

## 4. Push things around

```bash
mjpython $S/play.py $O/scene_objects                     # W A S D or arrow keys walk Pioneer (Q and E step sideways); it pushes what is in the way
python   $S/play.py $O/scene_objects --film push.mp4     # no window: a clip of it pushing something heavy
```

Pioneer Studio's **Physics** button runs all of this (`robot_link/physics.py`). Pioneer is the phone app's model on a 60 kg body
that slides with limited force (`--force`, 150 N; Studio uses 600 N so couches move), with each piece of furniture's own weight and friction (`materials.py`). Bits of furniture the segmentation left in
the room are taken out of the collision when they sit inside an object's outline, or they would pin it in place.

### Send it somewhere

```bash
python $S/find_place.py out/<scan> "the treadmill" "a giraffe"            # where is it? {"found": true, "at": [1.11, 3.58, 0.12], ...}
python $S/play.py $O/scene_objects --film go.mp4 --go 1.11 3.58 0.12      # a clip of Pioneer walking there
```

`find_place.py` keeps YOLOE's description of 80 regions in each of about 150 photos and compares them with the phrase, so any words
work. Regions that agree on a spot in 3D vote for it; it needs a match above 0.2 and four photos that agree, or the answer is "not found".
`walk_to.py` plans on the scan's floor and the physics shapes where they are now, 29 cm clear of things at least. Pioneer Studio's
**Go to…** box joins the two: the viewer takes places on stdin with `--orders`.

On the basement scan it found 17 of 20 things that are there ("the tv" went to a computer monitor; "the wine bottles" and "the pool
table" came back as not found) and turned down all 12 that aren't. On an apartment scan the rules weren't tuned on, it found all five
(couch, chair, fridge, door, trash can) but took the kitchen counter for a desk, and answered 2 of 14 things that aren't there with
something else ("the red toolbox", "the whiteboard").

## 5. Walk a camera or a humanoid around

```bash
# head-height camera that collides with walls/furniture; saves RGB, depth and ground-truth poses
mjpython $S/walk_camera.py $O/scene --drive                          # arrow keys (hold), , and . strafe
python   $S/walk_camera.py $O/scene --tour 5 --seconds 120 --out run1   # A* between random walkable spots
python   $S/walk_camera.py $O/scene --waypoints "1,2;3,2;3,-1" --out run1

# a humanoid (the Pioneer whole-body MJCF from the pioneer_humanoid repo), frozen pose, only x / y / yaw change
export PIONEER_HUMANOID_XML=~/pioneer_humanoid/assets/pioneer_whole_body_humanoid/pioneer_whole_body_humanoid.xml   # or --humanoid
mjpython $S/place_humanoid.py $O/scene --drive                       # arrow keys (hold), --turn-speed, --speed
python   $S/place_humanoid.py $O/scene --x 1 --y 2 --yaw 90 --render shot.png
python   $S/place_humanoid.py $O/scene --tour 4 --out run1           # chase-camera frames + mp4

python tests/test_sim_mujoco.py                                       # builds a scene from a synthetic room and checks it
```

`walk_camera.py`: a capsule on three joints (slide x, slide y, hinge yaw) with a camera "head" at `--height` metres.
Scripted runs write `frames/`, `depth/` (float16 metres), `poses_tum.txt` and `run.mp4` (needs ffmpeg). `--tour` plans
with A* on the scan's occupancy map; with no waypoints it just walks forward and turns when blocked, which is weak.
Hold-to-move uses a macOS key-state call (the viewer's own callback only fires on key release); elsewhere it falls back
to one step per key release. Arrow keys only: letters are viewer shortcuts (W = wireframe turns the view black).

`place_humanoid.py`: merges the humanoid's meshes into the scene (no actuators, loop constraints, lights or floor) under a
parent body with three joints and calls only `mj_forward`, so there is no physics. The model faces -y in its own frame,
so the script adds 90 degrees to make yaw 0 face +x. It stays off the scan's obstacles using the occupancy map
(`--no-block` turns that off). Both scripts need the scene's `footprint.npz`; the occupancy map is found at
`<scene>/../../robot` or via `--map` (walk_camera).

## Files

| File | Role |
|---|---|
| `build_snapped_scene.py` | the scene builder |
| `paint_walls.py` | wall and floor textures from the video |
| `segment_objects.py` | finds the separate objects in a scan, for `--objects` |
| `scene_utils.py` | helpers for it: mesh cleanup and decimation, the flat-colour-per-face OBJ writer, the occupancy-map reader |
| `scene_info.py` | a scene's centre, size and an inside-the-room test (from `footprint.npz`) |
| `check_scene.py`, `render_preview.py`, `view_scene.py` | physics check, preview renders, 3D viewer |
| `play.py` | Pioneer under your keys (W A S D), pushing furniture |
| `find_place.py`, `walk_to.py` | where "the treadmill" is in a scan, and the way there |
| `walk_camera.py`, `place_humanoid.py` | the camera walker and the humanoid placer |

## Known limits

- The scan has holes and rough surfaces where the camera never saw (cables, thin legs, glass, dark corners), and the
  furniture is only separated into objects with `--objects`; an object moved away shows
  the holes of what it was hiding, and one hemmed in by unrecognised clutter may not budge.
- Colours are baked lighting, washed out when the HDR fallback was used.
- Scale is a guess for video-only scans.
- Collision hulls are chunky around big furniture, and anything under `--min-z` (15 cm: rugs, floor clutter) has no collision.
- Curtains, window frames and door trim are kept as ragged scan geometry on the walls.
- The humanoid is a frozen model that is moved, not simulated; no walking controller is connected.
- A bent or tilted scan (robot_map warns when camera heights spread over 0.5 m) will not fit well.
- The rendered look is far from the real room: walls are flat-coloured slabs, there is no ceiling (it renders black), and
  furniture is rough scan mesh. So camera-based tests are not representative yet. A simulated D455 (848x480, 58 deg,
  1.45 m) touring the IMG_6077 apartment scene localized 40 % of frames with `robot_link/memory.py` against the real-photo
  memory, against 90 % for real evening frames of the same apartment (0 % for SIFT). Use the scene for navigation and
  collision tests; for camera tests, render views from the scan's Gaussian splat instead.
