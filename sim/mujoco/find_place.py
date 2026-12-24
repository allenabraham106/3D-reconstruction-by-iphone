"""Where in a scan is "the treadmill"? Any words, not only the furniture segment_objects.py knows.

    python find_place.py <scan_dir>                                   # look through the photos once (cached)
    python find_place.py <scan_dir> "the treadmill" "go to the sink"  # and say where things are, as JSON
    python find_place.py <scan_dir> --serve                           # the same for every line typed (play.py's Go to)

scan_dir = out/<scan> with frames/ and robot/ (mesh_metric.ply, cameras_metric.json).

How: YOLOE, the detector segment_objects.py uses, describes every region of a photo with a vector that can be compared with the
vector its CLIP-style text transformer (MobileCLIP) makes of a phrase. The regions of the photos are kept in
<scan_dir>/objects/places.npz, so a new phrase takes a fraction of a second. The best regions are put in 3D by casting rays from
the camera into the scan mesh, and the spot most of them agree on wins. A region that looks more like something else on a list of
everyday things counts for less, and if nothing looks enough like the phrase the answer is "not found".

It finds things by what they are. Colours, "the left one" and "somewhere to sit" are hit and miss.
Needs what segment_objects.py needs; no GPU needed (about half a second a photo, once).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
WEIGHTS = "yoloe-26l-seg.pt"
SIZE, KEEP, PHOTOS = 640, 80, 150            # longest side in pixels, regions kept per photo, photos looked at
SURE, AGREE = 0.2, 4                         # not in the scan if no match is better than this, or fewer photos agree on where
EVERYDAY = [w.strip() for w in """wall, floor, ceiling, room, person, clutter, cables, window, glass wall, door, doorway, hallway,
table, coffee table, desk, chair, office chair, stool, couch, armchair, bed, pillow, blanket, cabinet, shelf, bookshelf, drawer,
wardrobe, box, bin, trash can, bag, backpack, suitcase, computer monitor, laptop, keyboard, computer mouse, computer, television,
speaker, headphones, phone, tablet, printer, camera, tripod, lamp, ceiling light, light switch, power outlet, fan, radiator,
whiteboard, poster, painting, picture frame, clock, sign, paper, book, toolbox, drill, tools, workbench, robot, robot arm,
bicycle, wheel, treadmill, exercise bike, foosball table, pool table, potted plant, flower, vase, bottle, wine rack, cup, plate,
bowl, stove, oven, microwave, fridge, sink, faucet, kitchen counter, dishwasher, toilet, bathtub, shower, mirror, towel, curtain,
blinds, rug, stairs, railing, column, pipe, vent, fire extinguisher, coat, shoes, helmet, ball, toy""".replace("\n", " ").split(",")]
COMMAND = re.compile(r"^\s*(please\s+)?((can|could)\s+you\s+)?(please\s+)?(where('s| is)\s+|((go|walk|run|move|head|navigate|get|take me|bring me|show me|find|look at)\b\s*"
                     r"(back\s+|over\s+)?((to|towards?|at|by)\s+)?))?", re.I)


def words(phrase: str) -> str:
    """'Please walk over to the treadmill!' -> 'the treadmill'."""
    return COMMAND.sub("", phrase.strip(), count=1).strip(" .!?") or phrase.strip(" .!?")


class Finder:
    def __init__(self, scan, weights=WEIGHTS, log=lambda _: None):
        self.scan, self.weights, self.log, self.net = Path(scan), weights, log, None
        self.cams = json.loads((self.scan / "robot" / "cameras_metric.json").read_text())
        self.cache = self.scan / "objects" / "places.npz"

    def _load(self):
        if self.net is None:
            from ultralytics import YOLOE
            self.net = YOLOE(self.weights).model.eval()
        return self.net

    def text(self, phrases):
        import torch
        with torch.no_grad():
            return self._load().get_text_pe(list(phrases), cache_clip_model=True)[0].numpy()

    def look(self):
        """Describes the regions of the photos. Once per scan."""
        if self.cache.exists():
            return dict(np.load(self.cache))
        import cv2
        import torch
        from segment_objects import quarter_turns
        net, every = self._load(), max(1, round(len(self.cams) / PHOTOS))
        head, seen = net.model[-1], {}
        hook = head.register_forward_pre_hook(lambda _, a: seen.update(x=a[0][:3]))
        everyday = torch.from_numpy(self.text(EVERYDAY))
        out, todo = [], range(0, len(self.cams), every)
        for n, i in enumerate(todo):
            c = self.cams[i]
            img = cv2.imread(str(self.scan / "frames" / c["name"]))
            if img is None:
                raise FileNotFoundError(self.scan / "frames" / c["name"])
            img = np.ascontiguousarray(np.rot90(img, -quarter_turns(c["R"])))
            r = SIZE / max(img.shape[:2])
            w, h = round(img.shape[1] * r), round(img.shape[0] * r)
            x = cv2.copyMakeBorder(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), 0, -h % 32, 0, -w % 32, cv2.BORDER_CONSTANT, value=(114,) * 3)
            with torch.no_grad():
                net.predict(torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255, tpe=everyday[None])
                maps = seen["x"]
                # the detector's own score for a phrase t is sigmoid(v @ t + bias), so v and bias are all there is to keep
                v = torch.cat([(b.norm(a(f)) * b.logit_scale.exp()).flatten(2)[0] for a, b, f in zip(head.one2one_cv3, head.one2one_cv4, maps)], 1)
                bias = torch.cat([b.bias.expand(f.shape[2] * f.shape[3]) for b, f in zip(head.one2one_cv4, maps)])
                box = torch.cat([a(f).flatten(2) for a, f in zip(head.one2one_cv2, maps)], 2)
                box = head._get_decode_boxes({"boxes": box, "feats": maps})[0]                       # centre and size
                best = torch.topk((everyday @ v + bias).max(0).values, KEEP).indices
            box = box[:, best].T.numpy() / [w, h, w, h]
            out.append((np.full(KEEP, i), v[:, best].T.numpy().astype(np.float16), bias[best].numpy(),
                        np.concatenate([box[:, :2] - box[:, 2:] / 2, box[:, :2] + box[:, 2:] / 2], 1).astype(np.float32)))
            if n % 5 == 0:
                self.log(n / len(todo))
        hook.remove()
        seen = dict(zip(("frame", "vector", "bias", "box"), (np.concatenate(a) for a in zip(*out))))
        seen["everyday"], seen["at"] = everyday.numpy(), self._lift(seen["frame"], seen["box"])
        self.cache.parent.mkdir(exist_ok=True)
        part = self.cache.with_name("places.part.npz")
        np.savez(part, **seen)
        part.replace(self.cache)
        return seen

    def _lift(self, frame, box, reach=6.0):
        """The 3D point in the middle of every region (NaN if the scan has nothing there)."""
        import open3d as o3d
        from segment_objects import quarter_turns
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.io.read_triangle_mesh(str(self.scan / "robot" / "mesh_metric.ply"))))
        g = np.stack(np.meshgrid(np.linspace(0.3, 0.7, 7), np.linspace(0.3, 0.7, 7)), -1).reshape(-1, 2)
        at = np.full((len(box), 3), np.nan, np.float32)
        for i in np.unique(frame):
            c, mine = self.cams[i], np.flatnonzero(frame == i)
            b = box[mine]
            p = b[:, None, :2] + (b[:, None, 2:] - b[:, None, :2]) * g                       # 0..1 in the upright photo
            for _ in range(quarter_turns(c["R"])):
                p = np.stack([p[..., 1], 1 - p[..., 0]], -1)                                 # back to how the camera held it
            d = np.stack([(p[..., 0] * c["w"] - c.get("cx", c["w"] / 2)) / c["fx"], (p[..., 1] * c["h"] - c.get("cy", c["h"] / 2)) / c["fy"],
                          np.ones(p.shape[:2])], -1) @ np.array(c["R"])
            o = np.broadcast_to(np.array(c["C"]), d.shape)
            t = scene.cast_rays(o3d.core.Tensor(np.concatenate([o, d], -1).astype(np.float32)))["t_hit"].numpy()
            for k, j in enumerate(mine):
                ok = t[k] < reach
                if ok.sum() > 15:
                    at[j] = np.median((o[k] + d[k] * t[k][:, None])[ok], 0)
        return at

    def find(self, phrase, radius=0.6, top=40):
        """{"found", "phrase", "sure" (0-1), "at" [x, y, z] in the map, "photo", "box" (0-1, upright), "photos" that agree}"""
        s, name = self.look(), words(phrase)
        t = self.text([name])[0]
        score = s["vector"].astype(np.float32) @ t + s["bias"]
        said = [bool(re.search(rf"\b{re.escape(w)}\b", name, re.I)) for w in EVERYDAY]                 # "the red pillow" is a pillow
        rival = ~(np.array(said) | (s["everyday"] @ t > 0.9))
        lead = score - (s["vector"].astype(np.float32) @ s["everyday"][rival].T).max(1) - s["bias"]
        sure = 1 / (1 + np.exp(-score))
        weight = np.where(np.isfinite(s["at"][:, 0]), sure / (1 + np.exp(-2 * lead)), 0)
        best = np.argsort(-weight)[:top]
        best = best[weight[best] > 0.15 * weight[best[0]]]
        no = {"found": False, "phrase": name, "sure": round(float(sure[best].max()) if len(best) else 0.0, 3)}
        if not len(best) or weight[best[0]] <= 0:
            return no
        at, w = s["at"][best], weight[best] ** 2                                             # a few good looks beat many poor ones
        far = np.linalg.norm(at[:, None] - at[None], axis=-1)
        near = far[(np.exp(-(far / radius) ** 2) * w).sum(1).argmax()] < radius
        first, photos = best[near][0], len(set(s["frame"][best[near]].tolist()))
        if sure[first] < SURE or photos < min(AGREE, len(self.cams)):
            return no
        return {"found": True, "phrase": name, "sure": round(float(sure[first]), 3), "at": [round(float(x), 3) for x in np.average(at[near], axis=0, weights=w[near])],
                "photo": self.cams[int(s["frame"][first])]["name"], "box": [round(float(x), 4) for x in s["box"][first]], "photos": photos}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan_dir", type=Path); ap.add_argument("phrases", nargs="*")
    ap.add_argument("--weights", default=WEIGHTS); ap.add_argument("--serve", action="store_true")
    a = ap.parse_args()
    f = Finder(a.scan_dir, a.weights, lambda done: print(f"looking {done:.2f}", flush=True))
    t0 = time.time()
    f.look()
    if not a.serve:
        print(f"{len(f.look()['frame'])} regions ({time.time() - t0:.0f} s)", flush=True)
    for phrase in (sys.stdin if a.serve else a.phrases):
        if phrase.strip():
            print(json.dumps(f.find(phrase)), flush=True)


if __name__ == "__main__":
    main()
