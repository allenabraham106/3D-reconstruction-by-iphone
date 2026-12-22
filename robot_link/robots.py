"""The humanoids Pioneer Studio can show: the built-in Pioneer, and any you add from a URDF.

    python -m robot_link.robots my_robot.urdf            # add one (a folder or .zip with the URDF and its meshes works too)
    python -m robot_link.robots                          # list them

Each added robot is one .robot file in out/_robots (made by tools/urdf_to_app_model.py). The one in use is written to
out/_robots/active.txt, so it is still there after a restart.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIONEER = ROOT / "ios" / "PhoneScan" / "Pioneer.robot"
BUILTIN = "pioneer"
NEEDS = {"trimesh": "trimesh>=4", "networkx": "networkx>=3", "fast_simplification": "fast-simplification>=0.1",
         "collada": "pycollada>=0.8", "scipy": "scipy"}         # collada: .dae meshes


def read_manifest(path: Path) -> tuple[dict, bytes]:
    data = Path(path).read_bytes()
    if data[:4] != b"PRBT":
        raise ValueError(f"{Path(path).name} isn't a robot model")
    n = struct.unpack("<I", data[4:8])[0]
    return json.loads(data[8:8 + n]), data[8 + n:]


def write_manifest(path: Path, manifest: dict, buffers: bytes) -> None:
    js = json.dumps(manifest, separators=(",", ":")).encode()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(b"PRBT" + struct.pack("<I", len(js)) + js + buffers)
    tmp.replace(path)


def _find_urdf(folder: Path) -> Path:
    found = [f for f in sorted(folder.rglob("*")) if f.suffix.lower() == ".urdf" and not f.name.startswith("._") and "__MACOSX" not in f.parts]
    if not found:
        if any(folder.rglob("*.xacro")):
            raise ValueError("That folder only has .xacro files. Turn it into a URDF first: xacro robot.urdf.xacro > robot.urdf")
        raise ValueError("There's no .urdf file in there.")
    if len(found) > 1:
        raise ValueError("There's more than one URDF in there. Choose the one you want: " + ", ".join(f.name for f in found[:6]))
    return found[0]


class Robots:
    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def path(self, id: str) -> Path:
        if id == BUILTIN:
            return PIONEER
        p = self.folder / f"{id}.robot"
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", id) or not p.is_file():
            raise KeyError(f"no robot named {id!r}")
        return p

    def active(self) -> str:
        try:
            id = (self.folder / "active.txt").read_text().strip()
            self.path(id)
            return id
        except (OSError, KeyError):
            return BUILTIN

    def select(self, id: str) -> None:
        self.path(id)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "active.txt").write_text(id)

    def list(self) -> list[dict]:
        out = []
        ids = [BUILTIN] + sorted(p.stem for p in self.folder.glob("*.robot"))
        for id in ids:
            try:
                p = self.path(id)
                m, _ = read_manifest(p)
            except (KeyError, ValueError, OSError):
                continue
            g = m.get("gait") or {}
            out.append({"id": id, "name": m.get("name") or id, "height": round(m.get("height") or 0, 2), "builtin": id == BUILTIN,
                        "joints": sum(1 for L in m["links"] if L.get("joint") and L["joint"]["type"] in ("revolute", "continuous")),
                        "walks": all(len(g.get(r) or {}) == 2 for r in ("hip_pitch", "knee")), "version": str(p.stat().st_mtime_ns)})
        return out

    def add(self, source: Path) -> str:
        """Converts a URDF (or a folder or .zip holding one) and returns the new robot's id."""
        source = Path(source).expanduser()
        if not source.exists():
            raise ValueError(f"{source.name} isn't there any more.")
        missing = [spec for mod, spec in NEEDS.items() if importlib.util.find_spec(mod) is None]
        if missing:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *missing], capture_output=True, text=True)
            importlib.invalidate_caches()
            if r.returncode:
                raise ValueError("Couldn't install the mesh tools: " + (r.stderr.strip().splitlines() or ["pip failed"])[-1])
        with tempfile.TemporaryDirectory() as tmp:
            if source.suffix.lower() == ".zip":
                sys.path.insert(0, str(ROOT / "tools"))
                from receive_server import safe_extract
                safe_extract(source, Path(tmp) / "robot")
                urdf = _find_urdf(Path(tmp) / "robot")
            elif source.is_dir():
                urdf = _find_urdf(source)
            elif source.suffix.lower() in (".urdf", ".xml"):
                urdf = source
            else:
                raise ValueError("Choose a .urdf file, or a folder or .zip with the URDF and its meshes in it.")
            sys.path.insert(0, str(ROOT / "tools"))
            from urdf_to_app_model import convert
            new = Path(tmp) / "new.robot"
            try:
                info = convert(urdf, new, forward="auto", source=urdf.name)
            except FileNotFoundError as e:
                raise ValueError(f"{e}. Keep the meshes next to the URDF, or choose the whole folder or a .zip of it.") from e
            stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", info["name"]).strip("_") or "robot"
            id, n = stem, 2
            while id == BUILTIN or (self.folder / f"{id}.robot").exists():
                id, n = f"{stem}-{n}", n + 1
            self.folder.mkdir(parents=True, exist_ok=True)
            shutil.copy(new, self.folder / f"{id}.robot")
        return id

    def turn(self, id: str) -> None:
        """Which way is forward was guessed wrong: a quarter turn to the left."""
        self._own(id)
        m, rest = read_manifest(self.path(id))
        x, y = m.get("forward") or [1, 0]
        m["forward"] = [y, -x]                                  # the model turns left when its forward axis moves right
        write_manifest(self.path(id), m, rest)

    def remove(self, id: str) -> None:
        self._own(id)
        if self.active() == id:
            self.select(BUILTIN)
        self.path(id).unlink()

    @staticmethod
    def _own(id: str) -> None:
        if id == BUILTIN:
            raise ValueError("The built-in Pioneer stays as it is.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urdf", type=Path, nargs="?"); ap.add_argument("--maps", type=Path, default=ROOT / "out")
    a = ap.parse_args()
    robots = Robots(a.maps / "_robots")
    if a.urdf:
        try:
            robots.select(robots.add(a.urdf))
        except ValueError as e:
            sys.exit(str(e))
    for r in robots.list():
        print(f"{'*' if r['id'] == robots.active() else ' '} {r['id']:<24} {r['height']:.2f} m  {r['joints']} joints{'' if r['walks'] else '  (legs not recognised)'}")


if __name__ == "__main__":
    main()
