"""A scan's MuJoCo room, for Pioneer Studio's Physics button: make it once, then open it with Pioneer inside.

    python -m robot_link.physics out/<map>            # make the room (finds the furniture, about 10 minutes)
    python -m robot_link.physics out/<map> --open     # open it: arrow keys walk Pioneer, who pushes what's in the way
    python -m robot_link.physics --setup              # only install what it needs into this Python

The work is done by the scripts in sim/mujoco: segment_objects.py finds the furniture in the photos, build_snapped_scene.py
makes the room, play.py opens it. The furniture finder is ultralytics' YOLOE (AGPL-3.0); it runs on this computer, after
downloading its weights once (about 700 MB, kept in ~/.cache/pioneer).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "sim" / "mujoco"
CACHE = Path.home() / ".cache" / "pioneer"
PUSH = 600                                      # N: enough to move a couch (play.py's own 150 N is not)
STEPS = [("setup", "Getting MuJoCo (first time only)"), ("objects", "Finding the furniture"), ("room", "Building the physics room")]
NEEDS = ("mujoco", "coacd", "trimesh", "fast_simplification", "skimage", "open3d", "torch", "torchvision", "ultralytics", "clip")
# --no-deps: ultralytics asks for opencv-python, which fights with the opencv-python-headless used here
INSTALL = [["-r", str(SIM / "requirements.txt"), "open3d", "torch", "torchvision", "pillow", "psutil", "pyyaml", "requests", "polars",
            "ftfy", "regex", "tqdm"],
           ["--no-deps", "ultralytics==8.4.251", "ultralytics-thop==2.2.6",
            "git+https://github.com/ultralytics/CLIP.git@90b7aac257b617c8fe7c17bffe4196b8bc9fd26a"]]


def missing() -> list[str]:
    importlib.invalidate_caches()
    return [n for n in NEEDS if importlib.util.find_spec(n) is None]


def scene_dir(out_dir: Path) -> Path:
    return Path(out_dir) / "mujoco" / "scene_objects"


def has_scene(out_dir: Path) -> bool:
    return (scene_dir(out_dir) / "footprint.npz").exists()          # the last file the builder writes


def _run(cmd: list, on_line=lambda _: None, on_start=lambda _: None, cwd: Path = ROOT) -> None:
    env = {**os.environ, "YOLO_AUTOINSTALL": "false", "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    on_start(p)
    tail = ""
    for line in p.stdout:
        if "[CoACD]" not in line:
            sys.stdout.write(line)
            tail = line.strip() or tail
        on_line(line)
    p.stdout.close()
    if p.wait():
        raise RuntimeError(f"{Path(str(cmd[1])).stem if str(cmd[1]).endswith('.py') else 'installing'} failed: {tail}")


def setup(progress=lambda step, done: None, on_start=lambda _: None) -> None:
    for i, args in enumerate(INSTALL):
        progress("setup", 0.05 + 0.7 * i)
        _run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *args], on_start=on_start)
    if left := missing():
        raise RuntimeError(f"installing didn't bring in {', '.join(left)}")


def make(out_dir: Path, progress=lambda step, done: None, on_start=lambda _: None) -> Path:
    out_dir = Path(out_dir).resolve()
    if missing():
        setup(progress, on_start)
    progress("objects", 0.0)
    CACHE.mkdir(parents=True, exist_ok=True)

    def finding(line):
        if m := re.match(r"\s*detecting (\d+)/(\d+)", line):
            progress("objects", 0.05 + 0.8 * int(m[1]) / int(m[2]))
    if not (out_dir / "objects" / "objects.json").exists():         # kept: it may have been corrected by hand
        _run([sys.executable, SIM / "segment_objects.py", out_dir], finding, on_start, cwd=CACHE)
    progress("room", 0.0)
    marks = [("footprint", 0.1), ("floor texture", 0.2), ("room.obj", 0.35), ("collision:", 0.8), ("objects:", 0.95)]
    final = scene_dir(out_dir)
    new = final.with_name("scene_objects_new")                      # a half-made room never replaces a good one
    shutil.rmtree(new, ignore_errors=True)

    def building(line):
        for k, v in marks:
            if line.startswith(k):
                progress("room", v)
    _run([sys.executable, SIM / "build_snapped_scene.py", out_dir / "robot", new, "--objects", out_dir / "objects"], building, on_start)
    shutil.rmtree(final, ignore_errors=True)
    new.rename(final)
    progress("room", 1.0)
    return final


def viewer_command(out_dir: Path, robot: Path | None = None) -> list[str]:
    python = Path(sys.executable)
    if sys.platform == "darwin":                                    # a Mac only opens MuJoCo's window through mjpython
        python = python.with_name("mjpython")
        if not python.exists():
            raise RuntimeError("MuJoCo's mjpython is missing next to this Python: run python -m robot_link.physics --setup")
    return [str(python), str(SIM / "play.py"), str(scene_dir(out_dir).resolve()),
            "--orders", "--force", str(PUSH), *(["--robot", str(Path(robot).resolve())] if robot else [])]


class Places:
    """Finds what someone typed in one map (sim/mujoco/find_place.py), in its own process that stays ready for the next phrase."""

    def __init__(self, out_dir: Path, on_look=lambda done: None):
        CACHE.mkdir(parents=True, exist_ok=True)                    # where the detector's weights are
        env = {**os.environ, "YOLO_AUTOINSTALL": "false", "PYTHONUNBUFFERED": "1"}
        self.on_look = on_look
        self.process = subprocess.Popen(places_command(out_dir), cwd=CACHE, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors="replace")

    def find(self, phrase: str) -> dict:
        """{"found": bool, "phrase", "at": [x, y, z], ...}. The first time in a map it looks through the photos."""
        tail = ""
        try:
            self.process.stdin.write(" ".join(phrase.split()) + "\n")
            self.process.stdin.flush()
            for line in self.process.stdout:
                if line.startswith('{"found"'):
                    return json.loads(line)
                if line.startswith("looking "):
                    self.on_look(float(line.split()[1]))
                else:
                    tail = line.strip() or tail
        except OSError:
            pass
        raise RuntimeError(f"Looking through the photos failed: {tail}")

    def close(self) -> None:
        self.process.terminate()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


def places_command(out_dir: Path) -> list[str]:
    return [sys.executable, str(SIM / "find_place.py"), str(Path(out_dir).resolve()), "--serve"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map", type=Path, nargs="?"); ap.add_argument("--open", action="store_true"); ap.add_argument("--setup", action="store_true")
    a = ap.parse_args()
    if a.setup:
        setup()
    if a.map and (not a.open or not has_scene(a.map)):
        make(a.map, lambda step, done: print(f"[physics] {step} {done:.0%}", flush=True))
    if a.map and a.open:
        subprocess.run(viewer_command(a.map), check=False)
    if not a.map and not a.setup:
        ap.error("which map? e.g. out/basement")


if __name__ == "__main__":
    main()
