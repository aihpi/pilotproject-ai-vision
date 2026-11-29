"""Material memory: what one item of each material (QR text) looks like, learned over many images.

Groups in one image are small (often 1-3 objects), so per-image statistics cannot tell materials apart
that share a colour. The same materials recur across images, so the memory keeps reference objects per
material (colour and canonical silhouette) from confident results and uses them for the next images.

Learning: only objects that are not flagged ambiguous and whose group does not need a check.
Use (assign_mode "memory"): colour clustering first; then every object whose clustered material has
references may move to the material with the lowest
    colour distance (median over refs, scaled Lab) / 3 + silhouette distance (median) + lambda x proximity
among the materials in the image that have at least min_refs references, but only if that cost beats
the clustered material's cost by memory_margin. Objects of materials without enough references keep the
clustering result.
"""
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .appearance import assign_by_appearance, _LAB_SCALE
from .state import _dpos, _canonical_silhouette, _silhouette_distance, _SILHOUETTE_SIZE

MEMORY_VERSION = 1
_MAX_SIL_REFS = 40  # silhouette comparisons per material (cost)


class MaterialMemory:
    def __init__(self, size=60):
        self.size = size
        self.refs = defaultdict(lambda: deque(maxlen=size))  # text -> deque of (lab, silhouette)
        self._undo = {}  # text -> copy of its references before the last learn(), for forget_last()

    def count(self, text):
        return len(self.refs.get(text, ()))

    @staticmethod
    def entries(groups):
        """Confident reference entries (text, lab, silhouette) of one analysed image."""
        out = []
        for g in groups:
            text = (g.get("qr") or {}).get("text")
            if not text or g.get("needs_check"):
                continue
            for o in g["items"]:
                if o.get("ambiguous") or o.get("contour") is None:
                    continue
                sil = _canonical_silhouette(o["contour"])
                if sil is not None:
                    out.append((text, np.asarray(o["lab"], np.float32), sil))
        return out

    def add_entries(self, entries):
        # keep the previous state of every touched material: a full deque drops old entries on append,
        # so popping the new ones would not bring those back
        self._undo = {}
        for text, lab, sil in entries:
            if text not in self._undo:
                self._undo[text] = list(self.refs[text])
            self.refs[text].append((lab, sil))

    def learn(self, groups):
        """Add confident objects of an analysed image (groups as returned by the pipeline)."""
        self.add_entries(self.entries(groups))

    def forget_last(self):
        """Undo the last learn() call (e.g. when the user corrects that image)."""
        for text, before in self._undo.items():
            self.refs[text] = deque(before, maxlen=self.size)
        self._undo = {}

    def reset(self):
        self.refs.clear()
        self._undo = {}

    def cost(self, o, text, sil=None):
        refs = self.refs[text]
        col = np.median([np.linalg.norm((o["lab"] - lab) / _LAB_SCALE) for lab, _ in refs]) / 3.0
        if sil is None and o.get("contour") is not None:
            sil = _canonical_silhouette(o["contour"])
        if sil is None:
            return float(col) + 1.0
        recent = list(refs)[-_MAX_SIL_REFS:]
        shp = np.median([_silhouette_distance(sil, s) for _, s in recent])
        return float(col + shp)

    # --- persistence ---
    def save(self, path):
        data = {"version": MEMORY_VERSION, "size": self.size, "silhouette": _SILHOUETTE_SIZE, "materials": {
            t: [{"lab": lab.tolist(), "sil": np.packbits(s).tolist()} for lab, s in refs]
            for t, refs in self.refs.items()}}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)  # atomic: a crash never leaves a half-written memory file

    @classmethod
    def load(cls, path, size=60):
        mem = cls(size)
        p = Path(path)
        if not p.exists():
            return mem
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return mem  # unreadable file: start fresh rather than fail the app
        if data.get("version") != MEMORY_VERSION or data.get("silhouette") != _SILHOUETTE_SIZE:
            return mem  # incompatible file: start fresh
        n = _SILHOUETTE_SIZE * _SILHOUETTE_SIZE
        for t, refs in data["materials"].items():
            for r in refs:
                sil = np.unpackbits(np.array(r["sil"], np.uint8))[:n].reshape(_SILHOUETTE_SIZE, _SILHOUETTE_SIZE)
                mem.refs[t].append((np.array(r["lab"], np.float32), sil.astype(bool)))
        return mem


def assign_with_memory(objs, qrs, W, H, config, memory):
    base = assign_by_appearance(objs, qrs, W, H, config)
    if memory is None or not objs or not qrs:
        return base

    texts = []
    for q in qrs:
        if q.get("text") and q["text"] not in texts:
            texts.append(q["text"])
    known = [t for t in texts if memory.count(t) >= config.memory_min_refs]
    if not known:
        return base

    codes_of = {t: [k for k, q in enumerate(qrs) if q.get("text") == t] for t in texts}
    code_of_obj = {}
    for k, g in enumerate(base["groups"]):
        for o in g["items"]:
            code_of_obj[o["id"]] = k

    groups = [{"qr": q, "items": []} for q in qrs]
    for o in objs:
        k0 = code_of_obj[o["id"]]
        t0 = qrs[k0].get("text")
        if t0 not in known:
            groups[k0]["items"].append(o)  # material without memory yet: keep the clustering result
            continue
        dist = {k: _dpos(0, q, [o["dist_tf"]], W, H, config) for k, q in enumerate(qrs)}
        sil = _canonical_silhouette(o["contour"]) if o.get("contour") is not None else None
        cost = {t: memory.cost(o, t, sil) + config.memory_lambda * min(dist[k] for k in codes_of[t])
                for t in known}
        best_t = min(cost, key=cost.get)
        # override the clustering only when the memory is clearly more convinced; with few or widely
        # varying references (soft or multi-coloured items) the margin keeps the clustering result
        if best_t != t0 and cost[best_t] + config.memory_margin < cost[t0]:
            groups[min(codes_of[best_t], key=lambda k: dist[k])]["items"].append(o)
        else:
            groups[k0]["items"].append(o)
    return {"groups": groups, "rejected": base["rejected"]}
