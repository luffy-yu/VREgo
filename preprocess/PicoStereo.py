# -*- coding: utf-8 -*-
"""
Stereo observations for object triangulation on PICO episodes.

Why this exists
---------------
The reference pipeline (HumanEgo) recovers object positions by triangulating tracked keypoints over the ~2 s before the
hands arrive, relying on the wearer WALKING UP to the scene for parallax (preprocess/
CamTriangulator.py). An Aria has one RGB camera, so that is its only option. A recording made
standing still gives it nothing: on the EgoKit mug episode the head moves 45 mm in that window
and the triangulated mug comes out 9 cm BEHIND the camera.

The PICO has a calibrated stereo pair, 64 mm apart, already rectified and row-aligned
(identical intrinsics, zero relative rotation). So every frame of that window carries a second
view with a known baseline, whether or not the head moves.

How it plugs in
---------------
Upstream's triangulator is left exactly as it is. Its engine is handed, for each keypoint, a
list of views (camera pose, intrinsics, pixel, visibility); `StereoTriangulatorEngine` appends
to that list the same keypoint as seen by the OTHER EYE at each of those instants, and then
calls the original DLT + bundle adjustment. Motion parallax, where there is any, is still used;
stereo is added to it.

The other-eye pixel is found by normalized cross-correlation along the same image row at
native resolution, restricted to the object's own pixels (the keypoints sit on its outline),
with a uniqueness test; a keypoint that does not match cleanly simply contributes no stereo
view for that frame. scripts/check_pico_stereo.py measures the matcher against the headset's
hand tracking.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from preprocess.CamTriangulator import CamTriangulatorEngine
from preprocess.PicoSource import PicoEpisode


@dataclass
class StereoRig:
    """Geometry of the eye pair, at the pipeline's image size and at native size."""
    K_pipe_right: np.ndarray            # right-eye intrinsics at the pipeline image size
    T_left_from_right: np.ndarray       # right-camera coordinates -> left-camera coordinates
    scale: float                        # native pixels per pipeline pixel
    fx_native: float
    baseline: float                     # meters, along +x of the left camera
    half: int = 12                      # template half-size, native px
    z_range: Tuple[float, float] = (0.15, 2.5)
    min_ncc: float = 0.6
    min_margin: float = 0.03            # best score must beat any rival peak by this much

    @classmethod
    def from_episodes(cls, left: PicoEpisode, right: PicoEpisode, w: int, h: int, **kw) -> "StereoRig":
        T_r_from_l = np.linalg.inv(right.T_device_camera()) @ left.T_device_camera()
        R, t = T_r_from_l[:3, :3], T_r_from_l[:3, 3]
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
        Kl = left.K_for_size(left.w_native, left.h_native)
        Kr = right.K_for_size(right.w_native, right.h_native)
        if float(np.linalg.norm(t)) < 1e-3:
            raise ValueError("the two eyes share one calibration (no baseline): this episode has no second view")
        # The row search below is only valid for a rectified pair. Check, do not assume.
        if ang > 0.05 or abs(t[1]) > 5e-4 or abs(t[2]) > 2e-3 or not np.allclose(Kl, Kr, atol=0.5):
            raise ValueError(f"eye pair is not rectified/row-aligned (relative rotation {ang:.3f} deg, "
                             f"t = {t}); PicoStereo's row search does not apply")
        if t[0] >= 0:
            raise ValueError(f"right camera is not to the right of the left one (t = {t})")
        return cls(K_pipe_right=right.K_for_size(w, h), T_left_from_right=np.linalg.inv(T_r_from_l),
                   scale=left.w_native / float(w), fx_native=float(Kl[0, 0]), baseline=float(-t[0]), **kw)

    # pixel-center convention, as PicoEpisode.K_for_size
    def to_native(self, uv: np.ndarray) -> np.ndarray:
        return (np.asarray(uv, dtype=np.float64) + 0.5) * self.scale - 0.5

    def to_pipe(self, uv: np.ndarray) -> np.ndarray:
        return (np.asarray(uv, dtype=np.float64) + 0.5) / self.scale - 0.5

    def match(self, gray_l: np.ndarray, gray_r: np.ndarray, uv_pipe: np.ndarray,
              mask_l: Optional[np.ndarray] = None) -> Tuple[Optional[np.ndarray], float, float]:
        """Find a left-image point in the right image.

        `mask_l` (native size, non-zero = object) restricts the comparison to the object's own
        pixels. Keypoints sit on the object's OUTLINE, so half of an unmasked window is
        background at a different depth -- and the match then follows whichever half has more
        texture.

        Returns (uv in the right image at pipeline size, NCC score, depth in meters), or
        (None, score, 0) when there is no clean match.
        """
        u, v = self.to_native(uv_pipe)
        hgt, wid = gray_l.shape
        p = self.half
        ui, vi = int(round(u)), int(round(v))
        if ui - p < 0 or vi - p < 0 or ui + p >= wid or vi + p >= hgt:
            return None, 0.0, 0.0
        tmpl = gray_l[vi - p:vi + p + 1, ui - p:ui + p + 1].astype(np.float64)
        wgt = np.ones_like(tmpl)
        if mask_l is not None:
            m = (mask_l[vi - p:vi + p + 1, ui - p:ui + p + 1] > 0).astype(np.float64)
            if m.sum() >= 0.2 * m.size:                     # enough of the object in the window to match on
                wgt = m
        n = wgt.sum()
        t0 = tmpl - (tmpl * wgt).sum() / n
        t_norm = np.sqrt((wgt * t0 * t0).sum())
        if t_norm / np.sqrt(n) < 2.0:                       # no texture: any match would be noise
            return None, 0.0, 0.0
        d_min = self.fx_native * self.baseline / self.z_range[1]
        d_max = self.fx_native * self.baseline / self.z_range[0]
        x_lo = max(p, int(np.floor(ui - d_max)))            # candidate centers in the right image
        x_hi = min(wid - p - 1, int(np.ceil(ui - d_min)))
        if x_hi - x_lo < 3:
            return None, 0.0, 0.0
        strip = gray_r[vi - p:vi + p + 1, x_lo - p:x_hi + p + 1].astype(np.float64)
        win = np.lib.stride_tricks.sliding_window_view(strip, tmpl.shape)[0]      # (candidates, 2p+1, 2p+1)
        mean = (win * wgt).sum(axis=(1, 2)) / n
        w0 = win - mean[:, None, None]
        den = np.sqrt((wgt * w0 * w0).sum(axis=(1, 2))) * t_norm
        ncc = np.where(den > 1e-9, (wgt * w0 * t0).sum(axis=(1, 2)) / np.maximum(den, 1e-9), -1.0)   # k <-> x_lo + k
        k = int(np.argmax(ncc))
        best = float(ncc[k])
        if best < self.min_ncc or k == 0 or k == len(ncc) - 1:      # weak, or pinned to an end of the range
            return None, best, 0.0
        rival = np.concatenate([ncc[:max(0, k - 4)], ncc[k + 5:]])
        if rival.size and float(rival.max()) > best - self.min_margin:
            return None, best, 0.0                          # ambiguous (repeated texture)
        a, b, c = ncc[k - 1], ncc[k], ncc[k + 1]            # sub-pixel peak by parabola
        den2 = a - 2.0 * b + c
        off = float(np.clip(0.5 * (a - c) / den2, -0.5, 0.5)) if abs(den2) > 1e-9 else 0.0
        x_r = x_lo + k + off + (u - ui)                     # carry the left point's own sub-pixel part
        disparity = u - x_r
        if disparity <= 0:
            return None, best, 0.0
        return self.to_pipe(np.array([x_r, v])), best, self.fx_native * self.baseline / disparity


@dataclass
class StereoContext:
    rig: StereoRig
    # c2w bytes of a left view -> (left gray, right gray, object mask or None), all at native size
    pairs: Dict[bytes, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]
    cache: dict = field(default_factory=dict)
    scores: List[float] = field(default_factory=list)
    depths: List[float] = field(default_factory=list)
    tried: int = 0
    rejected: int = 0                   # matches thrown out because they disagreed with the others
    # one record per object, in the order the triangulator processed them (sorted keys): how
    # each of its keypoints was located (StereoTriangulatorEngine.complete_object)
    objects: List[dict] = field(default_factory=list)

    def summary(self) -> dict:
        d = np.array(self.depths) if self.depths else np.zeros(0)
        return {"views_tried": self.tried, "views_matched": len(self.depths), "views_rejected": self.rejected,
                "match_rate": (len(self.depths) / self.tried) if self.tried else 0.0,
                "ncc_median": float(np.median(self.scores)) if self.scores else None,
                "depth_m_median": float(np.median(d)) if d.size else None,
                "depth_m_min": float(d.min()) if d.size else None, "depth_m_max": float(d.max()) if d.size else None,
                "baseline_m": self.rig.baseline, "keypoints": list(self.objects)}


class StereoTriangulatorEngine(CamTriangulatorEngine):
    """CamTriangulatorEngine that also sees through the other eye.

    `context` is set by PicoPreprocess before upstream's manager constructs the engine (the
    manager builds it with the config only).
    """
    context: Optional[StereoContext] = None

    def _augment(self, poses, Ks, obs_uv, vis):
        ctx = type(self).context
        if ctx is None:
            return poses, Ks, obs_uv, vis
        obs_uv, vis = np.asarray(obs_uv, dtype=np.float64), np.asarray(vis, dtype=np.float64)
        key = (obs_uv.tobytes(), vis.tobytes())
        if key in ctx.cache:                                # DLT and BA are called with the same views
            return ctx.cache[key]
        poses2, Ks2, uv2, vis2 = list(poses), list(Ks), [u for u in obs_uv], [v for v in vis]
        found = []                                          # (view, right-eye pixel, score, depth, point in the world)
        for i in range(len(poses)):
            if vis[i] == 0:
                continue
            T_l = np.asarray(poses[i], dtype=np.float64)
            pair = ctx.pairs.get(T_l.tobytes())
            if pair is None:
                continue
            ctx.tried += 1
            uv_r, score, depth = ctx.rig.match(pair[0], pair[1], obs_uv[i], pair[2])
            if uv_r is None:
                continue
            ray = np.linalg.inv(np.asarray(Ks[i], dtype=np.float64)) @ np.array([obs_uv[i][0], obs_uv[i][1], 1.0])
            found.append((i, uv_r, score, depth, T_l[:3, :3] @ (ray * depth) + T_l[:3, 3]))

        # The object stands still in these frames, so every eye pair must put this keypoint in
        # the same place. A pair that puts it somewhere else is a wrong match (blur while the
        # wearer is still walking, a repeated pattern), and one of those is enough to drag the
        # keypoint, and with it the object's position, by decimetres: on a pilot take two of a
        # cube's twenty keypoints ended 31 and 102 cm away. Keep the pairs that agree with the
        # median; with only two, both must agree with each other.
        if len(found) >= 2:
            pts = np.array([f[4] for f in found])
            ok = np.linalg.norm(pts - np.median(pts, axis=0), axis=1) < self.CONSENSUS_M
            if len(found) == 2 and np.linalg.norm(pts[0] - pts[1]) >= self.CONSENSUS_M:
                ok[:] = False
            ctx.rejected += int((~ok).sum())
            found = [f for f, keep in zip(found, ok) if keep]
        for i, uv_r, score, depth, _ in found:
            poses2.append(np.asarray(poses[i], dtype=np.float64) @ ctx.rig.T_left_from_right)
            Ks2.append(ctx.rig.K_pipe_right)
            uv2.append(uv_r)
            vis2.append(1.0)
            ctx.scores.append(score)
            ctx.depths.append(depth)
        out = (poses2, Ks2, np.array(uv2), np.array(vis2))
        ctx.cache[key] = out
        return out

    MIN_STEREO_VIEWS = 2          # with fewer, the keypoint has no usable second-eye view ...
    MIN_TRAVEL_M = 0.15           # ... and camera motion alone needs at least this much of it
    CONSENSUS_M = 0.03            # eye pairs of one keypoint must agree to within this
    PLANE_MIN_POINTS = 4          # stereo-located keypoints needed to carry the others
    PLANE_MAX_RMS_M = 0.01        # ... which must lie this close to one plane
    PLANE_MIN_SPREAD_M = 0.02     # ... and be spread at least this much in two directions
    EDGE_MAX_GAP_M = 0.01         # a line of sight "meets" its neighbors' line if it passes this close

    def __init__(self, cfg):
        super().__init__(cfg)
        self._held: List[dict] = []         # keypoints of the current object with no second-eye view
        self._order: List[str] = []         # per keypoint of the current object: "located" | "held" | "failed"

    def triangulate_dlt(self, poses, Ks, obs_uv, vis):      # upstream's is a staticmethod; same call shape
        if type(self).context is None:
            return CamTriangulatorEngine.triangulate_dlt(poses, Ks, obs_uv, vis)
        poses2, Ks2, uv2, vis2 = self._augment(poses, Ks, obs_uv, vis)
        if len(poses2) - len(poses) < self.MIN_STEREO_VIEWS:
            # No usable second-eye view of this keypoint: it sits on an edge that runs along the
            # line between the eyes (every position along such an edge looks the same to the
            # other eye), or on a featureless patch. Hold it back -- upstream skips a keypoint
            # whose result is all zeros -- and let complete_object() place it once the object's
            # other keypoints are known.
            keep = [i for i in range(len(poses)) if vis[i]]
            self._held.append({"poses": [np.asarray(poses[i], dtype=np.float64) for i in keep],
                               "Ks": [np.asarray(Ks[i], dtype=np.float64) for i in keep],
                               "uv": np.asarray([obs_uv[i] for i in keep], dtype=np.float64)})
            self._order.append("held")
            return np.zeros(3), 0.0
        p3d, cond = CamTriangulatorEngine.triangulate_dlt(poses2, Ks2, uv2, vis2)
        self._order.append("failed" if np.allclose(p3d, 0.0) else "located")
        return p3d, cond

    def ba_refine(self, p3d, poses, Ks, obs_uv, vis):
        if type(self).context is None:
            return super().ba_refine(p3d, poses, Ks, obs_uv, vis)
        poses2, Ks2, uv2, vis2 = self._augment(poses, Ks, obs_uv, vis)
        x = self._refine_checked(p3d, poses2, Ks2, uv2, vis2)
        if np.allclose(x, 0.0) and self._order:
            self._order[-1] = "failed"                      # upstream calls this right after triangulate_dlt
        return x

    def _refine_checked(self, p3d, poses, Ks, uv, vis) -> np.ndarray:
        try:
            x = CamTriangulatorEngine.ba_refine(self, p3d, poses, Ks, uv, vis)
        except (ValueError, IndexError):
            # Upstream's residual drops a view whenever the point falls behind that camera, so
            # its length can change between iterations and scipy aborts. That only happens when
            # the views disagree badly (a mismatch, or an object that moved): discard the point.
            # Upstream skips a keypoint whose result is all zeros.
            return np.zeros(3)
        for T, v in zip(poses, vis):                        # a usable point is in front of every camera that saw it
            w2c = np.linalg.inv(T)
            if v and (w2c[:3, :3] @ x + w2c[:3, 3])[2] <= 0.05:
                return np.zeros(3)
        return x

    # ------------------------------------------------------------------ held-back keypoints
    def _fit_plane(self, pts: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """Plane through the stereo-located keypoints: (point on it, unit normal, rms distance),
        or None if they do not define one well enough to carry other keypoints."""
        if len(pts) < self.PLANE_MIN_POINTS:
            return None

        def fit(p):
            centre = p.mean(axis=0)
            _, sv, vt = np.linalg.svd(p - centre)
            return centre, vt[2], sv

        c, n, s = fit(pts)
        res = np.abs((pts - c) @ n)
        keep = res <= max(2.5 * 1.4826 * float(np.median(res)), 0.005)
        if not keep.all() and keep.sum() >= self.PLANE_MIN_POINTS:      # one refit without the strays
            pts = pts[keep]
            c, n, s = fit(pts)
        rms, spread = float(s[2] / np.sqrt(len(pts))), float(s[1] / np.sqrt(len(pts)))
        if rms > self.PLANE_MAX_RMS_M or spread < self.PLANE_MIN_SPREAD_M:
            return None
        return c, n, rms

    @staticmethod
    def _on_plane(kp: dict, c: np.ndarray, n: np.ndarray, reach: float) -> Optional[np.ndarray]:
        """Where the keypoint's line of sight meets the plane: the median over the views that
        saw it (the object stands still, so they should all meet it at the same place)."""
        hits = []
        for T, K, uv in zip(kp["poses"], kp["Ks"], kp["uv"]):
            d = T[:3, :3] @ (np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0]))
            d /= np.linalg.norm(d)
            den = float(n @ d)
            if abs(den) < 0.15:                             # grazing: the crossing point is ill-defined
                continue
            t = float(n @ (c - T[:3, 3])) / den
            if t > 0.05:
                hits.append(T[:3, 3] + t * d)
        if not hits:
            return None
        p = np.median(np.array(hits), axis=0)
        return p if float(np.linalg.norm(p - c)) <= reach else None

    def _on_edge(self, kp: dict, a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
        """Where the keypoint's line of sight passes the straight line through its two located
        neighbors on the outline -- if it does pass it: on a straight edge it meets that line,
        on a curved outline it misses it and the answer is None."""
        u = b - a
        c = float(u @ u)
        if c < 1e-8:
            return None
        hits = []
        for T, K, uv in zip(kp["poses"], kp["Ks"], kp["uv"]):
            d = T[:3, :3] @ (np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0]))
            d /= np.linalg.norm(d)
            w0 = T[:3, 3] - a
            bb, d0, e = float(d @ u), float(d @ w0), float(u @ w0)
            den = c - bb * bb
            if den < 1e-6 * c:                              # looking along the edge
                continue
            t, s = (bb * e - c * d0) / den, (e - bb * d0) / den
            p = T[:3, 3] + t * d
            if t > 0.05 and -0.25 <= s <= 1.25 and float(np.linalg.norm(p - (a + s * u))) <= self.EDGE_MAX_GAP_M:
                hits.append(p)
        if len(hits) < max(1, len(kp["poses"]) // 2):       # most views must agree that it is on the edge
            return None
        return np.median(np.array(hits), axis=0)

    def _by_motion(self, kp: dict) -> Optional[np.ndarray]:
        """Upstream's own triangulation from the moving camera, if it moved enough."""
        seen = np.array([T[:3, 3] for T in kp["poses"]])
        if len(seen) < 2 or float(np.linalg.norm(seen.max(axis=0) - seen.min(axis=0))) < self.MIN_TRAVEL_M:
            return None
        vis = np.ones(len(seen))
        p3d, _ = CamTriangulatorEngine.triangulate_dlt(kp["poses"], kp["Ks"], kp["uv"], vis)
        if np.allclose(p3d, 0.0):
            return None
        x = self._refine_checked(p3d, kp["poses"], kp["Ks"], kp["uv"], vis)
        return None if np.allclose(x, 0.0) else x

    def complete_object(self, located: List[np.ndarray]) -> List[np.ndarray]:
        """Place the keypoints that had no second-eye view, now that the others are known.

        Called by the triangulator once per object, after its keypoint loop, with the points
        that were located. A held-back keypoint is put, in order of preference,

            on the plane   of the stereo-located keypoints, where its line of sight crosses
                           it -- if those lie on one plane (a tray, a plate);
            on the edge    between its two located neighbors on the outline, where its line of
                           sight meets the straight line through them (a box's edges);
            by head motion upstream's triangulation, if the head traveled MIN_TRAVEL_M;
            nowhere        dropped, as upstream drops a keypoint it cannot triangulate.

        Why head motion comes last: on the pilot takes a white tray's long edges had no stereo
        match in any frame, the head moved 4-6 cm in the 30-frame window, and triangulating
        those twelve keypoints from that motion put them up to 14 cm too deep -- the tray's
        position, the mean of its keypoints, moved by 1-3 cm per take. Their lines of sight cut
        by the plane of the eight stereo-located keypoints reproduce the tray's outline to a
        few millimeters.
        """
        ctx = type(self).context
        held, order = self._held, self._order
        self._held, self._order = [], []
        located = [np.asarray(p, dtype=np.float64) for p in located]
        stats = {"stereo": len(located), "on_plane": 0, "on_edge": 0, "by_motion": 0, "dropped": 0, "plane_rms_mm": None}
        if ctx is None or order.count("located") != len(located):
            return located                                  # not a stereo run, or not called in step: change nothing
        ctx.objects.append(stats)
        if not held or not located:
            stats["dropped"] = len(held)
            return located
        P = np.array(located)
        # A located keypoint with no other anywhere near it (a consistent mismatch) carries
        # nothing. "Near" is judged against each keypoint's NEAREST neighbor, not against the
        # middle of the object: a tray located only along its two short edges is two groups
        # 25 cm apart, and neither group is a stray.
        if len(P) >= 3:
            gaps = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
            np.fill_diagonal(gaps, np.inf)
            nearest = gaps.min(axis=1)
            sound = nearest <= max(4.0 * float(np.median(nearest)), 0.05)
        else:
            sound = np.ones(len(P), dtype=bool)
        plane = self._fit_plane(P[sound])
        if plane is not None:
            stats["plane_rms_mm"] = 1000.0 * plane[2]
            reach = 2.5 * float(np.linalg.norm(P[sound] - plane[0], axis=1).max()) + 0.02
        slots = [i for i, s in enumerate(order) if s != "failed"]           # outline positions that have a keypoint
        loc_at = {}                                                         # outline position -> index into P
        for i, pos in enumerate(p for p in slots if order[p] == "located"):
            if sound[i]:
                loc_at[pos] = i
        ring = sorted(loc_at)
        placed = []
        for pos in (p for p in slots if order[p] == "held"):
            kp = held[len(placed)]
            p, how = (self._on_plane(kp, plane[0], plane[1], reach), "on_plane") if plane is not None else (None, "")
            if p is None and len(ring) >= 2:                # the located keypoints before and after it on the outline
                after = next((r for r in ring if r > pos), ring[0])
                before = next((r for r in reversed(ring) if r < pos), ring[-1])
                if after != before:
                    p, how = self._on_edge(kp, P[loc_at[before]], P[loc_at[after]]), "on_edge"
            if p is None:
                p, how = self._by_motion(kp), "by_motion"
            stats[how if p is not None else "dropped"] += 1
            placed.append(p)
        out, it_located, it_placed = [], iter(located), iter(placed)
        for status in order:                                # keep the keypoints in outline order
            p = next(it_located) if status == "located" else (next(it_placed) if status == "held" else None)
            if p is not None:
                out.append(p)
        return out


def build_context(left: PicoEpisode, image_paths: List[str], w: int, h: int, **rig_kw) -> StereoContext:
    """Load both eyes, at native resolution, for the frames the triangulator will use.

    `image_paths` are the pipeline's .../all_data/<frame>/rgb.png paths; each frame's
    aria_cam_rgb.json next to it holds the left camera pose the triangulator will pass in.
    """
    right = PicoEpisode(left.episode_dir, eye="right")
    rig = StereoRig.from_episodes(left, right, w, h, **rig_kw)
    wanted = {int(os.path.basename(os.path.dirname(p))): p for p in image_paths}
    lo, hi = min(wanted), max(wanted)
    grays: Dict[int, List[np.ndarray]] = {}
    for ep in (left, right):                                 # native size: twice the disparity of the pipeline image
        for idx, img in ep.frames(start=lo, end=hi):
            if idx in wanted:
                grays.setdefault(idx, []).append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    pairs = {}
    for idx, p in wanted.items():
        if len(grays.get(idx, [])) != 2:
            continue
        cam = json.load(open(p.replace("rgb.png", "aria_cam_rgb.json")))
        # union of this frame's object masks (stage 3 wrote one per object), brought to native size
        mask = None
        for mp in sorted(glob.glob(os.path.join(os.path.dirname(p), "mask_obj*.png"))):
            m = cv2.imread(mp, 0)
            if m is not None:
                mask = m if mask is None else np.maximum(mask, m)
        if mask is not None:
            mask = cv2.resize(mask, (left.w_native, left.h_native), interpolation=cv2.INTER_NEAREST)
        pairs[np.array(cam["c2w"], dtype=np.float64).tobytes()] = (grays[idx][0], grays[idx][1], mask)
    return StereoContext(rig=rig, pairs=pairs)
