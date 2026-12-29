"""Video to simulation room. Everything that needs no agent runs here; then you point an agent at one file.

  python make_room.py <video>                    # steps 1-4, then it says which file to give your agent
  python make_room.py out/<scan>                 # the same, for a video that is already reconstructed
  python make_room.py out/<scan> --finish        # steps 6-7, after the agent is done
  python make_room.py out/<scan> --open          # walk Pioneer around in it

Steps: 1 reconstruct, 2 find objects, 3 build walls, collision and wall textures, 4 brief the agent,
       5 AGENT builds the furniture (<scan>/<tag>_furniture/START_HERE.md), 6 put it in the room, 7 check.
A step whose result exists is skipped; --redo runs steps 3 and 4 again (the agent's models are kept).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIM = ROOT / "sim" / "mujoco"


def run(*cmd):
    if subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode:
        sys.exit(f"step failed: {Path(str(cmd[0])).name}")


def step(n, text):
    print(f"\n[{n}] {text}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="a video, or a scan folder under out/")
    ap.add_argument("--tag", default="room", help="name of this build: outputs go to <tag>_shell, <tag>_furniture, <tag>_final")
    ap.add_argument("--finish", action="store_true"); ap.add_argument("--open", action="store_true"); ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    py = sys.executable

    scan = a.input
    if scan.is_file():
        scan = ROOT / "out" / scan.stem
        if not (scan / "robot" / "cameras_metric.json").exists():
            step(1, "reconstructing the room from the video")
            run(py, ROOT / "run.py", a.input)
    scan = scan.resolve()
    if not (scan / "robot" / "cameras_metric.json").exists():
        sys.exit(f"{scan} is not a reconstructed scan (no robot/cameras_metric.json)")
    shell, final = scan / "mujoco" / f"{a.tag}_shell", scan / "mujoco" / f"{a.tag}_final"
    objects, work = scan / f"{a.tag}_objects", scan / f"{a.tag}_furniture"

    if a.open:
        scene = final if (final / "scene.xml").exists() else shell
        run(py, SIM / "play.py", scene)
        return
    if a.finish:
        step(6, "putting the furniture in the room")
        run(py, SIM / "agent" / "assemble.py", shell, work, objects, final)
        print(f"\n[7] look at it:  python make_room.py \"{scan}\" --tag {a.tag} --open")
        return

    if not (objects / "objects.json").exists():
        step(2, "finding objects in the video")
        if not (scan / "objects" / "objects.npz").exists():
            run(py, SIM / "segment_objects.py", scan)
        objects.mkdir(exist_ok=True)
        for name in ("objects.json", "objects.npz"):              # detections only, none of anyone's hand edits
            shutil.copy(scan / "objects" / name, objects / name)
    if a.redo or not (shell / "footprint.npz").exists():
        step(3, "building walls, collision and wall textures")
        shutil.rmtree(shell, ignore_errors=True)
        run(py, SIM / "build_snapped_scene.py", scan / "robot", shell, "--objects", objects)
    if a.redo or not (work / "START_HERE.md").exists():
        step(4, "preparing the agent's brief")
        run(py, SIM / "agent" / "briefs.py", scan, objects, a.tag)
    print(f"""
[5] Your turn: point a coding agent (Claude Code, Codex, ...) at this file and tell it to follow it:

    {work / 'START_HERE.md'}

When it says it is done:  python make_room.py "{scan}" --tag {a.tag} --finish""")


if __name__ == "__main__":
    main()
