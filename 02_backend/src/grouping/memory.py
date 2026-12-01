"""Material memory: what one item of each material (QR text) looks like, learned over many images.

Groups in one image are small (often 1-3 objects), so per-image statistics cannot tell materials apart
that share a colour. The same materials recur across images, so the memory keeps reference objects per
material (colour and canonical silhouette) from confident results and uses them for the next images.

Learning: only objects that are not flagged ambiguous and whose group does not need a check.
Active learning: a person can confirm the counts of an image; its references become "verified" and are
never pushed out by self-learned ones (the oldest self-learned references are replaced first).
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

from .appearance import assign_by_appearance, colour_of, _LAB_SCALE
from .state import _dpos, _canonical_silhouette, _silhouette_distance, _SILHOUETTE_SIZE

MEMORY_VERSION = 2
_MAX_SIL_REFS = 40  # silhouette comparisons per material (cost)


def _pack(refs):
    return [{"lab": lab.tolist(), "sil": np.packbits(s).tolist()} for lab, s in refs]


def _unpack(items):
    n = _SILHOUETTE_SIZE * _SILHOUETTE_SIZE
    out = []
    for r in items:
        sil = np.unpackbits(np.array(r["sil"], np.uint8))[:n].reshape(_SILHOUETTE_SIZE, _SILHOUETTE_SIZE)
        out.append((np.array(r["lab"], np.float32), sil.astype(bool)))
    return out


class MaterialMemory:
    """Two stores per material: references learned from the pipeline's own confident results (recent,
    replaced over time) and references a person confirmed (verified, never pushed out by unconfirmed ones).
    Active learning: "confirm" moves the last image's references into the verified store."""

    def __init__(self, size=60):
        self.size = size
        self.refs = defaultdict(lambda: deque(maxlen=size))      # text -> (lab, silhouette), self-learned
        self.verified = defaultdict(lambda: deque(maxlen=size))  # text -> (lab, silhouette), confirmed
        self._undo = {}   # (store, text) -> its references before the last change, for forget_last()
        self._last = []   # (text, entry) added by the last learn(), for confirm_last()
        self._last_image = None  # (groups, config) of the last learn(), for confirm_last()

    def count(self, text):
        return len(self.refs.get(text, ())) + len(self.verified.get(text, ()))

    def count_verified(self, text):
        return len(self.verified.get(text, ()))

    def _pool(self, text):
        # confirmed references count together with the self-learned ones; confirming protects them from
        # being pushed out (comparing with confirmed ones only was measured worse: fewer, less varied refs)
        return list(self.refs.get(text, ())) + list(self.verified.get(text, ()))

    def _remember(self, store, text):
        key = (store, text)
        if key not in self._undo:
            self._undo[key] = list((self.refs if store == "u" else self.verified)[text])

    @staticmethod
    def entries(groups, config=None, include_flagged=False):
        """Reference entries (text, lab, silhouette) of one analysed image: confident objects only,
        or all objects when a person confirmed the counts (include_flagged)."""
        out = []
        for g in groups:
            text = (g.get("qr") or {}).get("text")
            if not text or (g.get("needs_check") and not include_flagged):
                continue
            for o in g["items"]:
                if (o.get("ambiguous") and not include_flagged) or o.get("contour") is None:
                    continue
                sil = _canonical_silhouette(o["contour"])
                if sil is not None:
                    out.append((text, np.asarray(colour_of(o, config), np.float32), sil))
        return out

    def add_entries(self, entries):
        # keep the previous state of every touched material: a full deque drops old entries on append,
        # so popping the new ones would not bring those back
        self._undo, self._last = {}, []
        for text, lab, sil in entries:
            self._remember("u", text)
            entry = (lab, sil)
            self.refs[text].append(entry)
            self._last.append((text, entry))

    def learn(self, groups, config=None):
        """Add confident objects of an analysed image (groups as returned by the pipeline)."""
        self.add_entries(self.entries(groups, config))
        self._last_image = (groups, config)  # a confirmation stores all objects of this image

    def confirm_last(self):
        """A person confirmed the counts of the last image: all its objects become verified references,
        also those the pipeline was unsure about (please check) - the person has checked them."""
        if not getattr(self, "_last_image", None):
            return 0
        groups, config = self._last_image
        # the self-learned references of this image move over; flagged objects are added
        for text, entry in self._last:
            self._remember("u", text)
            kept = [e for e in self.refs[text] if e is not entry]
            if len(kept) < len(self.refs[text]):
                self.refs[text] = deque(kept, maxlen=self.size)
        moved = 0
        for text, lab, sil in self.entries(groups, config, include_flagged=True):
            self._remember("v", text)
            self.verified[text].append((lab, sil))
            moved += 1
        self._last, self._last_image = [], None
        return moved

    def forget_last(self):
        """Undo the last learn() and a confirmation of it (e.g. when the counts were wrong)."""
        for (store, text), before in self._undo.items():
            (self.refs if store == "u" else self.verified)[text] = deque(before, maxlen=self.size)
        self._undo, self._last, self._last_image = {}, [], None

    def reset(self):
        self.refs.clear()
        self.verified.clear()
        self._undo, self._last, self._last_image = {}, [], None

    def cost(self, o, text, sil=None, config=None):
        refs = self._pool(text)
        c = colour_of(o, config)
        col = np.median([np.linalg.norm((c - lab) / _LAB_SCALE) for lab, _ in refs]) / 3.0
        if sil is None and o.get("contour") is not None:
            sil = _canonical_silhouette(o["contour"])
        if sil is None:
            return float(col) + 1.0
        recent = refs[-_MAX_SIL_REFS:]
        shp = np.median([_silhouette_distance(sil, s) for _, s in recent])
        return float(col + shp)

    # --- persistence ---
    def save(self, path):
        texts = set(self.refs) | set(self.verified)
        data = {"version": MEMORY_VERSION, "size": self.size, "silhouette": _SILHOUETTE_SIZE, "materials": {
            t: {"recent": _pack(self.refs.get(t, ())), "verified": _pack(self.verified.get(t, ()))}
            for t in texts}}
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
        if data.get("silhouette") != _SILHOUETTE_SIZE or data.get("version") not in (1, MEMORY_VERSION):
            return mem  # incompatible file: start fresh
        for t, m in data["materials"].items():
            if data["version"] == 1:  # old files: everything was self-learned
                mem.refs[t].extend(_unpack(m))
            else:
                mem.refs[t].extend(_unpack(m["recent"]))
                mem.verified[t].extend(_unpack(m["verified"]))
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
        cost = {t: memory.cost(o, t, sil, config) + config.memory_lambda * min(dist[k] for k in codes_of[t])
                for t in known}
        best_t = min(cost, key=cost.get)
        # override the clustering only when the memory is clearly more convinced; with few or widely
        # varying references (soft or multi-coloured items) the margin keeps the clustering result
        if best_t != t0 and cost[best_t] + config.memory_margin < cost[t0]:
            groups[min(codes_of[best_t], key=lambda k: dist[k])]["items"].append(o)
        else:
            groups[k0]["items"].append(o)
    rejected = list(base["rejected"])
    th = getattr(config, "memory_reject_cost", None)
    all_texts = {q.get("text") for q in qrs if q.get("text")}
    if th is not None and all_texts and len(known) == len(all_texts):
        # measured on conference captures: 3 of 7 false detections removed, no correct object lost
        for g in groups:
            keep = []
            for o in g["items"]:
                sil = _canonical_silhouette(o["contour"]) if o.get("contour") is not None else None
                if min(memory.cost(o, t, sil, config) for t in known) > th:
                    rejected.append(o)
                else:
                    keep.append(o)
            g["items"] = keep
    if config.min_one_per_code:
        _fill_empty_materials(groups, qrs, texts, codes_of, known, W, H, config, memory)
    return {"groups": groups, "rejected": rejected, "clarity": base.get("clarity", {})}


def _fill_empty_materials(groups, qrs, texts, codes_of, known, W, H, config, memory):
    """Setup rule 'every code has at least one object' after the memory step: the clustering fills every
    material, but the memory can move all objects of a material away. An empty material takes the object
    that fits it best from a material with more than one object (memory cost if the material is known,
    else distance to its code)."""
    def dist(o, t):
        return min(_dpos(0, qrs[k], [o["dist_tf"]], W, H, config) for k in codes_of[t])

    for t in texts:
        size = {u: sum(len(groups[k]["items"]) for k in codes_of[u]) for u in texts}
        if size[t]:
            continue
        donors = [(k, o) for u in texts if size[u] > 1 for k in codes_of[u] for o in groups[k]["items"]]
        if not donors:
            continue
        if t in known:
            fit = lambda o: memory.cost(o, t, None, config) + config.memory_lambda * dist(o, t)  # noqa: E731
        else:
            fit = lambda o: dist(o, t)  # noqa: E731
        k, o = min(donors, key=lambda d: fit(d[1]))
        groups[k]["items"] = [x for x in groups[k]["items"] if x is not o]  # by identity: objects hold arrays
        groups[min(codes_of[t], key=lambda c: _dpos(0, qrs[c], [o["dist_tf"]], W, H, config))]["items"].append(o)
