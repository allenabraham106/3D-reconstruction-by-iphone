# 3D reconstruction from iPhone footage

Walk through a room or floor with an iPhone. Get a **colored 3D mesh**, the camera path, and a **metric, gravity-aligned map a robot can navigate with** (ROS nav2 occupancy grid + 3D voxels).

[![office fly-around](docs/img/office_flyaround.gif)](docs/video/office_flyaround.mp4)

*A robotics lab filmed with an iPhone 17 (85 s of HDR video, Camera app, nothing special): 277/277 frames placed, a 1.95 M-triangle mesh. The floor with its red tape, desks, chairs, cabinets, whiteboard and the people at their desks are all there. The white camera frustum replays the walk. [Full-quality MP4](docs/video/office_flyaround.mp4); render your own with `tools/record_video.js`.*

![office mesh](docs/img/real_office_mesh.png)

This reproduces the kind of result in the NVIDIA-stack demo (ViPE-style pose and dense-depth reconstruction from phone video). It runs on a normal laptop CPU, with no GPU and no downloaded neural-network weights.

## Tell the robot where to go (`gpu/goto.py`)

[![go to the red toolbox](docs/img/goto_toolbox.gif)](docs/video/goto_toolbox.mp4)

<img src="docs/img/goto_toolbox_plan.png" width="38%" align="right">

*"the red toolbox": found in the phone video by CLIP, placed in 3D with ViPE's depth, reached by a 4.6 m path planned on the robot's 5 cm floor map (right, green; star = target), rendered from the Gaussian splat at a humanoid's eye height (1.35 m). [Full-quality MP4](docs/video/goto_toolbox.mp4).*

```bash
python gpu/goto.py out_splat/IMG_6075/ckpt.pt out_vipe/default/vipe IMG_6075 \
    out_vipe/crisp/IMG_6075/robot out_goto/IMG_6075 "the red toolbox" "the whiteboard"
```

1. **Find it.** Every 3rd ViPE frame is cut into square tiles at three sizes and embedded with CLIP (ViT-L/14 and ViT-B/16, averaged). The prompt ("please take me to the red toolbox" works; the command words are stripped) is scored against every tile, and against ~120 everyday indoor objects: a tile gets a bonus only if it looks more like the prompt than like anything on that list. The best tiles are lifted to 3D with ViPE's metric depth, and the 3D spot most of them agree on wins. If the prompt never beats the list (share under 0.14), it's reported as *not in this scan*: "a giraffe" 0.02-0.03 in both rooms, "a swimming pool" 0.02; the real objects scored 0.16-0.96. The margin is thin: in the second room "the bed" scored 0.13 on a chair with a jacket over it.
2. **Plan.** Dijkstra on a nav2-style costmap of the robot map: obstacles block, cells within the robot's radius cost more, and anywhere the phone was carried counts as drivable. The goal is the floor under a camera the phone actually filmed the target from, 0.8-3 m away, with the target near the middle of that view.
3. **Show.** The splat rendered along the path at a humanoid's eye height, turning toward the target, and in the last second easing into that real phone view, where the splat is sharpest (people the phone filmed are left out of the splat, so they're gone). Plus `plan.png`, `match.jpg` (the tile CLIP picked) and `result.json` (target, route and nav2 goal pose in map metres) per prompt.

### Live: type anything (`gpu/goto_server.py`)

```bash
python gpu/goto_server.py                 # scans listed in gpu/goto_scans.json; --host 0.0.0.0 for other machines
# open http://localhost:8765
```

A web page on the GPU machine: pick a scan, type where to go. The match and the planned path show in 0.6 s, and the trip video ~25 s later (RTX 5070 Ti, 1280x720). A scan loads in ~25 s on first use and stays in memory. `GET /api/plan?scan=&prompt=` returns the plan without a video.

### On the robot (`ros2 run pioneer_map goto`)

The same plan as a nav2 goal: publish a sentence on `/pioneer/goto_text` and the node asks the server, then publishes the goal on `/goal_pose` (or a `NavigateToPose` action), the route on `/pioneer/goto_path` and the object on `/pioneer/goto_target`, all in the scan's `map` frame. See [ros2/pioneer_map](ros2/pioneer_map/README.md#tell-the-robot-where-to-go-goto-node).

![four more trips](docs/img/goto_grid.jpg)

*Four more prompts, two from each walk of the lab (walk 2, IMG_6513, has its own splat: 29.7 dB PSNR on held-out frames, static scene). Each: where the robot arrives (splat render), the frame CLIP matched (red box), the planned path.*

Tested on both walks of the lab: on walk 1, 10 objects checked by eye were all found in the right place ("the humanoid robot" picks the tall white robot by the desk, which may be what you mean; a humanoid upper body on a chair is the other candidate). On walk 2, 7 of 8 prompts landed right (the ring light is found, but its arrival view doesn't show it). "A giraffe" and "a swimming pool" are rejected in both. Arrivals at glass and plain walls are now sharp because they end on a real phone view. Indexing takes ~1.5 min once per scan, a query 0.6 s, and a trip render ~25 s on an RTX 5070 Ti.

## Real iPhone 17 scans

| | Apartment walk-through | Robotics lab / office |
|---|---|---|
| Video | 74 s, 1080p HLG HDR | 85 s, 1080p HLG HDR |
| Frames placed by SfM | 229 / 231 (gap bridging rescued a dark-corner piece) | **277 / 277** (bridge matching linked two pieces) |
| Depth kept after multi-view agreement (median per frame) | 13 % | **35 %** |
| TSDF mesh | 1.70 M triangles | 1.95 M triangles |
| Time on 4 CPU cores | ~1 h 40 min | ~1 h 45 min |

<img src="docs/img/real_iphone17_tsdf_closeup.png" width="49%"> <img src="docs/img/real_office_occupancy.png" width="49%">

*Left: apartment mesh, close-up along the camera path. Right: office robot map (white = floor seen, green = floor walked over, black = obstacles 8 cm-1.8 m high, grey = unknown, blue = path).*

What these two scans taught the pipeline (each fix measured on them):

- **Walking forward breaks rectified stereo.** Rectified SGBM assumes sideways motion; in a walk-through only 10 of 40 frames got any depth. Replaced with **plane-sweep stereo** (works for any motion): 36 k -> 1 M+ points.
- **Floors seen at a grazing angle never match camera-facing planes.** The sweep also tests **floor-parallel planes**; with multi-scale and a contrast boost, floor coverage roughly tripled.
- **Per-pixel depth noise makes walls look smeared.** **TSDF fusion** averages every view into a volume and extracts a mesh, so walls and floors come out as continuous surfaces.
- **Glossy floors reflect the room.** Points under the floor (mirror images) are dropped, and reflections are no longer mistaken for the floor plane.
- **SfM splits at dark corners and turns on the spot.** Pieces that share frames are aligned and merged; pieces that share none get targeted **bridge matching** (5 k pairs instead of 38 k).
- **A window can tear the camera path.** Frames facing a big window or a blank wall have almost no matches, and the mapper glued the rest of the walk on through bad ones: the cameras "teleported" ~11 units between two frames (200x a normal step), turning the living room into a fake 15 x 20 m corridor. SfM now flags any frame-to-frame jump over 20x the median step, cuts the weak frames there and maps again (see [Apartment](#apartment-three-walks-one-map)).
- **The walker is evidence.** Where you walked, there is floor and nothing in the way: the robot map uses the camera path to add free floor and clear false obstacles.

## Apartment: three walks, one map

Three walks through the same apartment: a dim evening walk (IMG_6070), a brighter one (IMG_6076) and a later one (IMG_6077).

![window fix](docs/img/apartment_window_fix.png)

*The bright walk before and after the jump fix (robot map; white = floor, black = obstacles, blue = path). Before, the camera path tore where the phone faced the living-room window, and everything after it landed ~11 m away. After, the kitchen, living room and hallway line up as one 8.6 x 9.2 m apartment. The dim walk had the same tear at frame 172.*

<img src="docs/img/apartment_6077_mesh.png" width="49%"> <img src="docs/img/apartment_6077_occupancy.png" width="49%">

*The latest walk (IMG_6077, 115 s): 268/274 frames placed, no tears. Living room with sofas, round table and window (top), kitchen island (middle), hallway (left).*

**Merging the walks** (`recon/merge_scans.py`): all frames of the three walks are solved together (761/761 placed). Then each walk's own solve is fitted onto that joint solve, skipping frames where the two disagree (RANSAC), and tightened with ICP on the overlap. Each walk's cached depth is reused, so no stereo re-runs. The walks agree to 0.11-0.18% of the scene size.

<img src="docs/img/apartment_three_walks_paths.png" width="49%"> <img src="docs/img/apartment_merged3_mesh.png" width="49%">

*Left: the three camera paths after the joint solve trace the same rooms. Right: the merged mesh, 745 cameras, 1.48 M triangles.*

![merge maps](docs/img/apartment_merge_maps.png)

*Robot maps from one walk, two, and all three. Two walks give the most seen floor (8,075 free cells vs 6,003-6,945 for one). The three-walk map has the most complete walls, but fewer free cells (6,102): the walks' floors sit a few cm apart in places, and the 8 cm obstacle threshold then counts some floor as obstacle. A per-tile floor height was tried and made 5 of 6 maps worse, so it was dropped. ARKit gravity from the app should remove this offset.*

```bash
python recon/merge_scans.py out/apartment \
    --scan out/IMG_6070 --cross 10-66 --scan out/IMG_6076 --cross 0-20,240-290 \
    --scan out/IMG_6077 --cross 0-274 --cross-step 4
```

## Two ways to capture

| | **A. Any video** (Camera app) | **B. Pioneer Home app** (`ios/PhoneScan.xcodeproj`) — recommended for robots |
|---|---|---|
| What you record | `.MOV` (HEVC, HDR OK, any orientation) | RGB + ARKit 6-DoF pose + intrinsics (+ LiDAR depth on Pro models) |
| Scale | estimated from phone height above the floor (`--phone-height`, default 1.4 m) | **true metric** from ARKit |
| Gravity | estimated (camera orientation + floor plane) | **exact** (ARKit gravity) |
| Processing | SfM + dense stereo, ~5–10 min on CPU | LiDAR: **~20 s**; no LiDAR: SfM + stereo, then aligned to ARKit |
| Command | `python run.py IMG_1234.MOV` | `python run.py captures/<scan>/ --arkit` |

iPhone 17 Pro / Pro Max have LiDAR. The base iPhone 17 and iPhone Air don't. On those, the app still records ARKit poses, and the pipeline runs SfM + stereo, then snaps the result to the ARKit trajectory for real metres and gravity (tested below).

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pycolmap, opencv, numpy, scipy
# also needs ffmpeg on PATH for video input (brew install ffmpeg / apt install ffmpeg)

python run.py IMG_1234.MOV               # or a folder of photos, or an app capture with --arkit
cd out/IMG_1234/viewer && python3 -m http.server 8000   # open http://localhost:8000
```

The viewer works on desktop and in iPhone Safari (drag to orbit, pinch to zoom). *Follow camera* replays the capture path, and *All cameras* shows every frustum. You can also drop any `dense.ply` + `cameras.json` onto the page.

### Outputs (`out/<name>/`)

| File | What |
|---|---|
| `viewer/` | self-contained web viewer (three.js vendored, works offline); shows the mesh, *Points* toggles the cloud, *Inferred floor* shows the imagined-floor layer |
| `dense/mesh.ply` | TSDF mesh (SfM frame) |
| `dense/dense.ply`, `dense/cameras.json` | mesh vertices as points + cameras (SfM frame); `dense_points.ply` = plain point fusion, for comparison |
| `dense/depth_cache/` | trusted depth per frame, so fusion can be re-run without redoing stereo |
| `robot/mesh_metric.ply` | the mesh in **metres, Z up, floor at Z=0** |
| `robot/map_metric.ply` | point cloud in **metres, Z up, floor at Z=0** |
| `robot/occupancy.pgm` + `occupancy.yaml` | **ROS nav2 `map_server` map**, 5 cm cells (free / occupied / unknown): floor seen + floor walked over |
| `robot/occupancy_with_inferred.pgm/.yaml` | same, plus *inferred* floor (gaps <= 0.5 m with no obstacle seen); `inferred_floor.ply` shows it in 3D |
| `robot/occupancy_preview.png` | the grid with the capture path drawn on |
| `robot/voxels.npz` | 5 cm 3D occupancy (`indices`, `origin`, `voxel_size`) for collision / footstep planning |
| `robot/cameras_metric.json` | camera poses in the robot map frame |
| `robot/map_meta.json` | scale source, extent, cell counts |

Occupancy grid for the demo room (white = walkable floor, black = obstacles between 8 cm and 1.8 m high, grey = unseen, blue = capture path):

<img src="docs/img/occupancy_preview.png" width="260">

## How it works

```
iPhone video ─► frames.py ─► sfm.py ─────────► mvs.py ─────────────► tsdf.py ──► robot_map.py ─► viewer + nav map
                sharp        COLMAP SIFT,       plane-sweep stereo      volume       floor RANSAC,
                keyframes,   sequential +       (camera-facing +        fusion,      gravity, metric
                HDR→SDR      bridge matching,   floor planes), multi-   marching     scale, occupancy,
                             incremental BA,    view agreement          cubes mesh   walked-path free
                             gap bridging

Pioneer Home ──► ingest_arkit.py ─► (LiDAR) fuse depth with ARKit poses ─► robot_map.py --metric
                                     (no LiDAR) sfm seeded with ARKit positions + mvs, Sim(3)-align
```

1. **`recon/frames.py`** samples the video at about 4× the target keyframe count and keeps the sharpest frame in each window (variance of Laplacian), which drops motion-blurred frames. It also drops near-duplicate frames, from moments when the phone was held still; they add no viewpoint and were splitting SfM into pieces. HLG / Dolby Vision HDR is tone-mapped to SDR (iPhones record HDR by default), the rotation flag is applied, and frames are downscaled to 1280 px.
2. **`recon/sfm.py`** runs COLMAP via pycolmap: SIFT features with one shared camera (one lens), sequential matching with quadratic overlap (suited to video), and incremental mapping with bundle adjustment. For app captures, the ARKit positions go in as pose priors: frames that were physically close get matched (which catches revisits cheaply), and bundle adjustment stays consistent with ARKit. On the no-LiDAR test this cut SfM from 277 s to 116 s with no split. If fewer than 90% of frames register, it matches the frames outside the main piece against every 3rd frame of it (**bridge matching**), falling back to exhaustive matching only if that isn't enough, then maps again. Leftover pieces that share frames with the main model are aligned into it (`attach_submodels`). Outputs are camera poses, intrinsics and lens distortion, and sparse points.
3. **`recon/mvs.py`** produces dense depth on CPU with **plane-sweep stereo** (default; `--stereo sgbm` keeps the older rectified stereo for orbit captures). For each frame it takes up to 4 sources (stereo partners plus video-time neighbours, baseline about 0.15 of scene depth) and sweeps two families of planes: facing the camera, and parallel to the floor. The matching cost is ZNCC, which ignores the exposure changes phones make between frames, and it runs fine-to-coarse so weakly textured surfaces get filled. Depth edges ("flying pixels") are dropped. Dark frames get bigger windows and a looser agreement rule. Each depth pixel is kept only if it **agrees within 1.5% with at least 2 neighbouring views**.
4. **`recon/tsdf.py`** fuses all trusted depth maps into a truncated signed distance volume (free space is carved through each view's whole frustum) and extracts a coloured mesh with marching cubes.
5. **`recon/robot_map.py`** finds the floor with RANSAC: the **lowest** well-supported horizontal plane below the cameras (tables and counters are big planes too, so it looks underneath the biggest one). It rotates the floor to Z=0 and sets metric scale. ARKit captures use ARKit's exact gravity. For plain video, it tries every camera axis as "up" and keeps the best-supported floor, so a sideways or wrongly-flagged clip still comes out level. Points under the floor (reflections) are dropped. It then writes the nav2 occupancy grid (obstacles judged relative to point density; your walking path adds free floor and clears false obstacles) and the voxel map.
6. **`viewer/index.html`** is a three.js mesh / point-cloud viewer with a frustum animation.

## Measured results (Mip-NeRF 360 *room* scene, 311 handheld frames, 4-core CPU)

| | |
|---|---|
| Frames registered by SfM | **311 / 311** |
| Camera position error vs dataset reference poses (after similarity alignment) | **0.10 %** of trajectory size (≈ 5 mm in a 5 m room) |
| Camera rotation error | median **0.10°**, max 0.36° |
| Dense points | 1.67 M (two stereo partners per frame; 1.15 M with one) |
| Depth that survives multi-view consistency, median per frame | 17 % of pixels (6 % with one partner) |
| Floor flatness (spread of floor points) | 28 mm std (26.6 mm with one partner) |
| Time | features 53 s, matching 36 s, mapping 97 s, dense 150 s, map 15 s |

**Pipeline paths tested end to end** (all on the same room, so the answer is known):

| Path | What was tested | Result |
|---|---|---|
| Video, iPhone-style file | HEVC Main10 `.MOV`, HLG HDR, portrait rotation flag, 31 s → `python run.py IMG_0002.MOV` | 180 keyframes (51 still-phone duplicates dropped), **180/180 registered**, 1.08 M points, upright map. 8 min. |
| App, LiDAR (17 Pro) | synthetic capture in the app's exact format, 1 % depth noise | fused cloud within **6.5 mm median** (17.5 mm p90) of ground truth. 20 s. |
| App, **no LiDAR (base iPhone 17)** | PhoneScan format, no depth, 1.5 cm ARKit pose noise, crash-truncated `frames.jsonl` | **156/156 registered**, cameras within **0.6 cm** of truth, scale off by **0.05 %**, dense points **5 mm** median from the true surface. 3 min. |
| App formats | PhoneScan `transforms.json` (uint16 mm PNG depth) vs ScanCapture `frames.jsonl` | same cloud to 0.6 mm median |

**Other scenes** (same dataset, different rooms; reference poses from the dataset):

| Scene | Frames registered | Camera position error | Rotation error (median) | Dense points | Time |
|---|---|---|---|---|---|
| room (above) | 311 / 311 | 0.10 % | 0.10° | 1.67 M | ~6 min |
| kitchen (table, Lego bulldozer) | 279 / 279 | **0.07 %** | 0.18° | 1.93 M | 10.5 min |
| counter (kitchen island) | 240 / 240 | **0.05 %** | 0.10° | 0.89 M | 5.5 min |

<img src="docs/img/scene_kitchen.png" width="49%"> <img src="docs/img/scene_counter.png" width="49%">

The kitchen capture circles a table and almost never sees the floor, so the map can't find the real ground. The pipeline now says so (`map_meta.json` → `warnings`) instead of silently treating the table as the floor. On the counter scene the floor *is* visible under the island, and the map puts it at 0 m with the countertop at 0.8 m.

![iPhone-style video result](docs/img/iphone_style_video.png)

*Video path on the simulated iPhone clip (orange tint: the test clip was SDR footage labelled as HDR, so tone-mapping over-warms it; real iPhone HDR looks normal).*

Reproduce: `python tests/eval_poses.py out/<name>/sfm/sparse_best <reference sparse dir>`; ARKit round-trip test: `tests/make_synthetic_arkit.py`.

## Benchmark (`bench/`)

A fixed suite (the room scene with reference poses, plus the office and three apartment videos), scored the same way for any pipeline, so CPU and GPU runs can be compared side by side. Results and what each number means: [bench/README.md](bench/README.md); the CPU baseline is in [bench/results/cpu-baseline](bench/results/cpu-baseline/README.md).

```bash
python bench/benchmark.py run --label gpu-vipe --pipeline gpu --data ~/bench_data
python bench/benchmark.py compare cpu-baseline gpu-vipe
```

## Hybrid: SfM poses + ViPE depth (`gpu/hybrid.py`)

The benchmark showed each pipeline is good at one thing. CPU SfM poses are accurate (0.09 % on the room scene), but stereo keeps only 15-36 % of each frame's pixels as depth. ViPE keeps ~99 % of pixels with metric depth, but its poses drift on long walks (4.4 m camera-height spread on IMG_6077) and fail on photo sets (35 % position error on the room). The hybrid takes the CPU keyframe poses and fuses ViPE's depth from them:

1. Each CPU keyframe is paired with the same moment in ViPE's output (by time, from `frame_times.json`, refined by image similarity).
2. ViPE's depth for that frame is scaled to the SfM points the frame sees (robust median). That also corrects ViPE's frame-to-frame scale wobble (~8-12 %).
3. ViPE's overall scale sets the metres, so there is no phone-height guess.
4. A multi-view agreement filter keeps only depth that neighbouring frames confirm (1.5 %). ViPE depth is soft at object edges, and without the filter, counters and door frames smear into walkways as false obstacles.

```bash
python gpu/hybrid.py out/IMG_6077 out_vipe/default/vipe IMG_6077 out_hybrid/IMG_6077
```

| IMG_6077 (apartment, the walk ViPE bent) | CPU | ViPE | hybrid |
|---|---|---|---|
| Camera height spread (map bend) | 0.41 m | 4.40 m | 0.41 m |
| Floor cells seen (5 cm) | 6,690 | 4,660 | **8,786** |
| Obstacle cells | **6,672** | 14,276 | 10,241 |
| Floor spread | **31 mm** | 49 mm | 43 mm |

On the office (IMG_6075) the hybrid sees 4x the CPU's floor (2,896 vs 712 cells), with closed walls all round. The hybrid still has more false obstacles and a rougher floor than the CPU's stereo. Tried and measured, then left off by default: a per-frame tilt correction (fits the SfM points better but extrapolates badly onto the floor), CPU stereo depth where it exists with ViPE filling the rest (the two disagree by a few cm and fuse into double surfaces), and a looser 3 % agreement filter. `bench/results/hybrid/` has all six scans; those were run with the earlier edge-only filter.

**Which scale is right?** On these videos ViPE puts the phone 1.7-1.9 m above the floor; the CPU pipeline assumes 1.4 m. Things with standard sizes decide it. Kitchen counters (standard 0.91 m) come out at 0.77 m with the 1.4 m guess and 0.93-0.99 m with ViPE's scale. Office desks (standard 0.72-0.76 m) come out at 0.77 m, and the ceiling at ~2.6 m. So ViPE's scale is within ~5 %, and the 1.4 m guess is ~15 % low for how these videos were filmed (`--phone-height 1.65` fits them better).

## Robot: ROS 2 / nav2 (`ros2/pioneer_map`)

```bash
ros2 launch pioneer_map map.launch.py robot_dir:=/path/to/out/<scan>/robot
```

This serves `/map` (nav2 `map_server`, 5 cm occupancy grid), `/pioneer/voxels` (PointCloud2, 5 cm 3D occupancy) and `/pioneer/mesh` (an RViz marker), all in the `map` frame: metres, Z up, floor at 0. See [`ros2/pioneer_map/README.md`](ros2/pioneer_map/README.md). The map loaders are unit-tested on the real office scan; the ROS node itself hasn't run on a live ROS install yet.

## iOS app: Pioneer Home (`ios/`)

<img src="docs/images/pioneer-home/icon.png" width="72" align="left" style="margin-right:12px">

**Pioneer Home** is the capture app for the Pioneer humanoid: SwiftUI + ARKit, iOS 18+, in WATonomous colours. You walk a room, and it saves keyframes with ARKit's metric, gravity-aligned camera poses (plus LiDAR depth and mesh on Pro iPhones). Then you AirDrop or upload the scan and run `python run.py <capture> --arkit`. Setup, capture format and details are in [`ios/README.md`](ios/README.md) and [`docs/PHONESCAN.md`](docs/PHONESCAN.md). (The Xcode project and folders keep the code name `PhoneScan`.)

| <img src="docs/images/pioneer-home/home-light.webp" width="180"> | <img src="docs/images/pioneer-home/map-light.webp" width="180"> | <img src="docs/images/pioneer-home/mapping-light.webp" width="180"> | <img src="docs/images/pioneer-home/scans-light.webp" width="180"> |
|:-:|:-:|:-:|:-:|
| <img src="docs/images/pioneer-home/home-dark.webp" width="180"> | <img src="docs/images/pioneer-home/map-dark.webp" width="180"> | <img src="docs/images/pioneer-home/mapping-dark.webp" width="180"> | <img src="docs/images/pioneer-home/scans-dark.webp" width="180"> |
| Home: Pioneer and its status | Map: Pioneer localized | Mapping | Scans |

*Mockups drawn from the SwiftUI layout, light and dark (the app follows the system setting, or pick one in Settings); the app itself runs on an iPhone 17.*

**Home** shows Pioneer itself (a studio render of the final humanoid), a one-line status (Offline, Localized · living-room, Building the map…) and a headline that follows what it's doing, four round shortcuts (Localize, Scan room, Send scan, Map) and a short list. **Map** opens full screen: the scan as a coloured point cloud you can orbit (walls cut at 1.4 m so you see into the room), the scan route as a trail, and **Pioneer built from its URDF** (`pioneer_whole_body_humanoid.urdf`: hands, every finger joint, 6-joint legs), standing where it last localized and walking to each new fix. Round buttons find Pioneer, recenter, fly through the scan and localize the phone; a 3D / Top switch sits at the top, and the card below gives the map, Pioneer's position and the next action.

**Mapping** guides you live (too fast, low detail, tilt up and down, head back to start, loop closed) with a timer, a mini-map, Pace and Detail meters, ARKit tracking dots on iPhones without LiDAR, and pause / record / live-mesh buttons. **Scans** lists what's on the phone and on Pioneer (pick the active map). The robot model comes from `tools/urdf_to_app_model.py` (1.2M CAD triangles → 90k, every joint kept); the source URDF is Apache-2.0, from [WATonomous/pioneer_humanoid](https://github.com/WATonomous/pioneer_humanoid). Headlines use the WATonomous font if a `.otf`/`.ttf` is dropped into `ios/PhoneScan/`, else SF Pro Expanded.

In short: open `ios/PhoneScan.xcodeproj`, pick your team, run it on the phone, scan, then AirDrop or upload the capture and run `python run.py <capture> --arkit`. Its upload receiver can run that automatically: `python3 tools/receive_server.py --on-upload "python run.py {dir} --arkit"`.

`ios/ScanCapture/` + `ios/project.yml` is an earlier, smaller prototype that writes `frames.jsonl` + raw `.bin` depth. The pipeline reads both formats.

> Tested on a base iPhone 17 (no LiDAR): one basement scan of 785 frames went phone → map → robot link → back to the phone, live. LiDAR captures are only tested with synthetic data in the app's format.

## Mac app: Pioneer Studio (`mac/`)

One window that runs the robot link for you: your humanoid on the left (Pioneer, or your own from a URDF), and on the right the address to type into the phone, your scans, and a progress bar for each step from scan to photo view. It uses this checkout and its `.venv`, so do the [Quick start](#quick-start) first, then:

```bash
./mac/build.sh
open "mac/Pioneer Studio.app"
```

When Pioneer Home sends a scan, the Mac builds the map, teaches it to find itself, then trains the photo view and adds it; the phone's Photo tab shows up by itself. The map can be used while the photo view is still training. Training uses [Brush](https://github.com/ArthurBrussee/brush/releases): download it once and leave it in Downloads. *Make photo view* does the same for a map you already have, and *Add a scan…* takes a scan's .zip straight from the Mac. Without the app:

```bash
python -m robot_link.server --maps out        # the same thing in Terminal (--no-photo skips the splat)
python -m robot_link.photo out/basement       # one map's photo view
```

**Physics** on a scan opens it as a MuJoCo room with Pioneer inside: W A S D or the arrow keys walk it around, walls stop it, and it pushes the couch, the table or a pillow out of the way. The first click makes the room (it finds the furniture in your photos and gives each piece its own shape and weight); after that it opens right away. The very first time, it also installs MuJoCo and the furniture finder (ultralytics, AGPL-3.0) into `.venv` and downloads about 700 MB of weights. Pioneer slides on its feet with an animated walk; it doesn't balance. In Terminal: `python -m robot_link.physics out/basement --open`.

**Go to…** While the physics room is open, type what you want in Pioneer Studio ("the treadmill", "the sink", "the plant by the window") and Pioneer finds it in the scan's photos, plans a way around the furniture as it stands now, walks there and turns to it. It isn't limited to the furniture list: any words work, though things are found by what they are, so colours and "the left one" are hit and miss. If the thing isn't in the scan it usually says so (now and then it picks a lookalike), and if the way is too narrow it stops as close as it can get. The first phrase in a scan looks through the photos once (about a minute and a half on 4 CPU cores); after that it takes a few seconds. It runs on this computer, without an NVIDIA GPU.

## Robot link: localize the robot in the phone's map (`robot_link/`)

<img src="docs/images/pioneer-home/map-light.webp" width="220" align="right">

The phone builds the map, and the robot localizes itself in it. `robot_link` turns a `run.py` output into a **relocalization map**: SIFT landmarks triangulated from the keyframes at their known poses, in the robot map frame (metres, Z up, floor at Z = 0, the same frame as `occupancy.yaml`). Localizing a new camera image is then one PnP + RANSAC solve, with no SfM on the robot.

```bash
python -m robot_link.reloc_map out/living-room          # once per map (seconds)
python -m robot_link.memory out/living-room             # optional, recommended: learned-feature memory (minutes)
python -m robot_link.server --maps out --camera realsense --ros
#   --camera ros:/camera/color/image_raw   use a ROS 2 image topic (+ camera_info) instead
#   --base-from-camera "0.08 0 1.45 0 0 0"  camera mount on the base (m, deg)
```

In the app, open the **Robot** tab and connect to `http://<robot>:8770`; then use Home:

* **Localize robot**: the robot grabs a frame from its camera (the Pioneer's D455) and localizes it. With `--ros`, the fix is published as `/initialpose` (`PoseWithCovarianceStamped`, frame `map`), so nav2's AMCL or the robot's own SLAM can start, or restart, in the phone-built map. The camera pose also goes out on `/pioneer_home/camera_pose`.
* **Localize this phone**: sends the phone's current camera view instead. You can test the whole loop with just a phone, before the robot is involved.
* **Photo view** (3D / Top / **Photo** on the map): stand inside the room as a photoreal Gaussian splat. Drag to look, or tap the floor to walk there. While following, drag to circle Pioneer, pinch to zoom and slide two fingers to move the view; Recenter goes back to the automatic camera. **Pioneer is in the room**: it stands where it localized, walks where you walk with Follow me on, and walks the scan route when you tap the plane, with the camera trailing behind it. The view button switches to looking down from above with the ceiling off, or through its eyes. Furniture hides it properly: the scan's mesh is drawn invisibly first. The tab appears once a map has a splat. A Mac running [Pioneer Studio](#mac-app-pioneer-studio-mac) trains one after each scan; a splat trained some other way can be added with `python -m robot_link.splat out/<map> --splat export.ply --images sparse/0/images.bin`. That matches the training cameras with the map's to fix the splat's position and scale, bakes in the shine and keeps the million splats that matter most (32 MB).
* **Follow me** (walking-figure button on the map): the phone localizes once, then ARKit tracks it, and Pioneer stands where you stand, and turns as you turn. A quiet new fix every few seconds corrects drift; a fix that disagrees with the others is ignored until a second view confirms it, so one wrong match doesn't move Pioneer. Each one is logged in `out/<map>/robot/follow.jsonl`, next to where the phone thought it was. It is drawn 0.3 m behind the phone and kept on open floor, a small picture shows what the camera sees (tap to enlarge), and after you stop it stays put as "You are here".
* **Live camera**: the video button on Home opens Pioneer's view, the robot camera's live feed (`GET /camera/stream`, MJPEG at about 10 fps, at most 960 px wide; one capture thread shared by all viewers, which only runs while someone is watching). **Localize from this view** runs a fix on what it shows.
* **Send a scan to the robot**: uploads a capture; the robot runs `run.py --arkit` and builds the relocalization map itself.
* The 3D map shows both positions and headings (`/map/cloud.ply`, `/map/path.json`, `/map/topdown.png` feed it).

HTTP API (for other clients): `GET /status`, `GET /camera/stream`, `GET /camera/snapshot.jpg`, `GET /maps`, `POST /maps/activate?name=`, `GET /map/info`, `GET /map/occupancy.png`, `POST /localize?source=robot|phone` (phone: JPEG body + `X-Fx X-Fy X-Cx X-Cy` headers), `POST /upload`.

Tested (`python tests/test_robot_link.py`, also in CI): views that were never keyframes, taken with a different camera, localize to **≤ 5 cm and ≤ 2°**, about 0.2 s each on a laptop CPU. Images from elsewhere are rejected with a reason. Through the full `robot_map.py` frame (synthetic 48-frame app capture), 4 new views landed within 0.5–4.4 cm, with correct height above the floor. Not yet tested on the real robot or with the D455. Localization needs texture: blank walls give too few landmarks, just as they do for SfM.

**When the lighting changed since the scan** (`tools/reloc_lighting_test.py`): the map is the daytime apartment walk (IMG_6077, ViPE depth on the SfM keyframes), and the queries are frames from other walks, with ground truth from the three-walk merge. Matching SIFT against the whole map, as `localize.py` does today, finds only 27 % of the dim evening frames. [MERLoc](https://arxiv.org/abs/2611.34932)'s classical backend fixes this. It retrieves the 4 references closest to a pose prior (the robot's last estimate or odometry), best view alignment first, and matches ALIKED features with LightGlue, all on CPU:

| within 25 cm / 10 deg | evening walk, prior +-0.3 m / 10 deg | evening walk, prior +-1 m / 30 deg | bright walk |
|---|---|---|---|
| SIFT vs whole map (today) | 27 % | 27 % | 72 % |
| pose retrieval + SIFT | 35 % | 21 % | 73 % |
| appearance retrieval + ALIKED / LightGlue | 38 % | 38 % | 50 % |
| **pose retrieval + ALIKED / LightGlue** | **88 %** | **73 %** | **91 %** |

Hits are 3-5 cm off, at ~0.5 s per frame on a laptop CPU. Neither half alone does it: it takes both the pose prior and the learned features.

**In the robot link: the relocalization memory** (`robot_link/memory.py`). `python -m robot_link.memory out/<map>` keeps every keyframe with ALIKED features (or `--features xfeat`, the features Pioneer's own SLAM uses). It also stores a VLAD descriptor for the appearance search. Each feature's 3D point comes from casting a ray into the map's own mesh from the keyframe's pose, so it works for any map (CPU, hybrid, ViPE, ARKit) and is already in the robot map frame. When a map has a memory, the server uses it:

* **First fix** (no prior): the 12 references with the most similar VLAD descriptor are each matched with LightGlue, and the best 4 go into one PnP + RANSAC solve. Matching, not the global descriptor, decides.
* **Later fixes**: the 4 references nearest the prior, best view alignment first. The prior is the same camera's last fix if under 30 s old, or one the caller sends (`POST /localize?...&x=&y=&yaw=`, e.g. from odometry).
* **Look-alike guard**: a fix more than 1 m or 45 deg from its prior is not trusted (the prior may have pointed at an identical door or poster) and is solved again by appearance. MERLoc has no such check; a robot acting on a confident wrong pose is worse than one that asks again.

Replaying the whole dim evening walk (IMG_6070) through the daytime map (IMG_6077, CPU pipeline), with `tools/reloc_track_test.py` and ground truth from `recon/merge_scans.py --cameras-only`:

| every 2nd evening keyframe (111) | right (25 cm / 10 deg) | wrong | median error | time per frame (laptop CPU) |
|---|---|---|---|---|
| SIFT vs whole map (`localize.py`) | 22 (20 %) | 1 | 1.3 cm | 0.3 s |
| memory, first fix (no prior) | **103 (93 %)** | 6 | 2.1 cm | 2.0 s |
| memory, tracking (previous fix as prior) | 100 (90 %) | 9 | 2.1 cm | 1.0 s |

Most of the "wrong" answers (frames 102-118) fall where the ground truth is weakest. Those evening frames came from a separately solved piece of that walk, attached to the rest at one end. The error grows steadily along it (0.5 to 0.84 m), and both modes agree on the same poses, so the truth there is probably off, not the localizer. They are still counted as wrong.

Still to do: test on the D455 (its left IR camera is greyscale and has a different field of view than the phone); render references from the scan's splat at the robot's camera height, as MERLoc does, instead of using the phone's keyframes; and run it on the robot's GPU (the CPU times above are dominated by ALIKED and LightGlue).

<br clear="right">

## Simulation: the scan in MuJoCo (`sim/mujoco/`)

To turn a room video into a simulation with agent-built furniture, run `make_room.py`: see
[Video to room with agent-built furniture](sim/mujoco/README.md#video-to-room-with-agent-built-furniture).

Turns a scan into a MuJoCo room a robot can be dropped into: straight walls, a flat floor, the scan as the visual mesh and convex pieces for collision. Optionally, an open-vocabulary detector (YOLOE) finds the furniture in the video frames and each object becomes its **own body** with its own shape and weight, so it can be pushed or picked up.

```bash
pip install -r sim/mujoco/requirements.txt
python sim/mujoco/build_snapped_scene.py out/<scan>/robot out/<scan>/mujoco/scene            # the room as one piece

pip install ultralytics                                                                      # AGPL-3.0, only for this step
python sim/mujoco/segment_objects.py out/<scan>                                              # find the objects (~8 min on CPU)
python sim/mujoco/build_snapped_scene.py out/<scan>/robot out/<scan>/mujoco/scene_objects --objects out/<scan>/objects
```

On the iPhone 17 basement scan this gave 26 separate objects (couches, tables, pillows, a chair, a lamp...). They stay exactly where they were scanned until something touches them. Limits: weights are typical values per class, unseen sides are guessed or left open, one large plant is wedged against the wall, and the humanoid is posed and animated in the scene, not walking under physics. Viewing, camera tours and placing the humanoid: [`sim/mujoco/README.md`](sim/mujoco/README.md).

## Bring your own humanoid

<img src="docs/images/pioneer-home/byo-humanoids.webp" width="560">

*Two URDFs through the same converter, posed mid-stride by the app's walking logic: a leg-only humanoid (as another team's `--robot-urdf` would arrive) and the built-in Pioneer.*

Pioneer Home isn't tied to the Pioneer. Any team can use it with their own robot: start the robot link with your URDF, and the app draws **your** robot (its CAD meshes, colours and name) on the 3D map, walking to each localization fix. No app update is needed.

**In Pioneer Studio**: click *Add your humanoid…* and choose the URDF, or a folder or .zip with the URDF and its meshes (dropping it on the window works too). It works out which way the robot faces from its left and right legs; *Turn it* fixes a wrong guess. The phone and the physics room switch to it by themselves, and it is remembered. [`tests/box_bot.urdf`](tests/box_bot.urdf) is one to try. In Terminal, `python -m robot_link.robots my_robot.urdf` does the same.

**On the robot itself**, with a camera and ROS:

```bash
python -m robot_link.server --maps out --robot-urdf ~/my_robot/urdf/my_robot.urdf --name "Atlas" \
    --robot-forward +x --camera ros:/head_camera/color/image_raw --ros --base-from-camera "0.1 0 1.55 0 15 0"
```

* **What's needed**: a URDF whose visuals are meshes (STL / OBJ / DAE / GLB) or plain boxes, cylinders and spheres. A `.xacro` has to be turned into a URDF first. It's converted once (`tools/urdf_to_app_model.py`: decimated to ~90k triangles, every joint kept) and cached under `out/_robots/`. The app downloads it from `GET /robot/model` on connect and caches it by content id.
* **Facing**: `--robot-forward` is the URDF axis the robot faces. REP-103 robots face `+x` (the default); the Pioneer faces `-y`.
* **Walking**: the app animates hip pitch, knee, ankle pitch, shoulder pitch and finger curl. They're found from common joint names (`left_hip_pitch_joint`, `l_knee`, `Knee_L`, `r_mcp`, ...); the converter prints what it found. If yours differ, pass `--robot-gait roles.json`, e.g. `{"knee": {"left": "LKneePitch", "right": "RKneePitch"}}`.
* **Camera**: any RealSense, or any ROS 2 image topic with `camera_info`. Set `--base-from-camera` to where it's mounted, so `/initialpose` is the robot base, not the camera.
* Without `--robot-urdf`, the app shows its built-in Pioneer.

Tested with a different made-up humanoid (`tests/test_robot_link.py::test_bring_your_own_humanoid`: REP-103 joint names, facing +x). It converts, its walking joints are detected, and the server sends it to the app.

## Capture tips

- Walk **slowly**, and move the phone **sideways** through the space rather than standing still and panning. Stereo and SfM need parallax. Keep the same slow pace in hallways (the apartment hallway was walked twice as fast and got half the depth).
- Lights on. People sitting still are fine; people walking through leave ghosts.
- Cover the floor. The robot map's free space comes from seeing the floor.
- Avoid blank white walls filling the frame, mirrors, and fast turns.
- For a whole floor, keep loops short and come back past earlier spots so SfM can close loops.
- 1–2 minutes per room is plenty. Video mode extracts about 300 keyframes by default (`--frames`).

## Known limitations / next steps

- **Video-only scale** comes from an assumed phone height (on the test clip it came out 4 % off, but ~15 % on the iPhone scans here; see [Hybrid](#hybrid-sfm-poses--vipe-depth-gpuhybridpy)). ViPE's metric depth (GPU) is within ~5 %. Use the app (ARKit) for real metres: 0.05 % off even without LiDAR.
- **Glass walls and windows** show up as floating fragments (stereo sees through them or matches reflections), and the robot map has no wall there. Real depth sensors share this problem.
- **Dark areas and plain walls** still leave holes; walking slowly with the lights on helps most. In the apartment, the dark corner kept 5x less depth than the bright rooms.
- **Speed:** about 1-1.5 h per 1-2 min of video on 4 CPU cores. Plane-sweep frames now run in parallel (2.3x, identical depth), so dense stereo takes ~22 min and TSDF ~20 min. `fusion="tsdf_fast"` (7 min fusion) is available for previews but leaves more floaters. On a GPU (RTX 5070 Ti), ViPE takes 4-8 min per scan and TSDF fusion is 32x faster (`gpu/tsdf_gpu.py`).
- **Tried and parked** (measured, opt-in, off by default): a dark-frame mode (3.6x depth in the dark corner alone, but no gain on the full map) and glass-wall detection (finds the right side of the office's glass wall, but places it ~1 m too far out).
- **Textureless surfaces** (plain walls, glossy floors) still get sparse stereo coverage on the CPU path. LiDAR fixes this on Pro phones. Without LiDAR, ViPE's learned depth (GPU) covers them, and the [hybrid](#hybrid-sfm-poses--vipe-depth-gpuhybridpy) keeps the SfM poses while using it.
- Speed: bundle adjustment now runs less often (when the model grows 1.4× instead of 1.1×), which cut SfM time 7–15 % with identical accuracy on the room and kitchen. Tried and rejected: the global (GLOMAP-style) mapper was no faster on these scenes and got the room badly wrong; 4096 instead of 8192 SIFT features gave no consistent gain.
- Large multi-room floors: SfM time grows with frame count. Next steps are vocabulary-tree loop closure and `pose_only_long`-style windowed processing.
- GPU path: on an NVIDIA machine, NVIDIA's ViPE (`pip install nvidia-vipe`) can replace `sfm.py` + `mvs.py`, and nvblox can do real-time TSDF/ESDF mapping on the robot itself. `gpu/` has the one-command ViPE run plus a Gaussian-splat step for photoreal fly-throughs (see [gpu/README.md](gpu/README.md)).
