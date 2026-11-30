# -*- coding: utf-8 -*-
"""
Rigid objects for scenes described by `sim.objects` in a config (cfg/sim/cube_tray.yaml,
cfg/sim/cube_stack.yaml).

    sim:
      objects:
        obj1: {kind: box, name: cube, size: [0.05, 0.05, 0.05], mass: 0.038, ...}
        obj2: {kind: tray, ...}

The keys are the POLICY's object keys -- the order the task's preprocessing config lists its
prompts in -- so obj1 here is obj1 in the training data.

Every kind is built with its origin at the center of its underside, +z up, so a body at
`z = table height` stands on the table. Three kinds:

    box            one box: what is seen is what is touched.
    tray           a floor slab with four walls. Things put in it rest on the floor.
    studded_block  a base plate, a block on it, studs on the block (a LEGO brick on its
                   plate). Things put on it rest on the studs.

Each kind also says, for scoring (sim/run_sim.py): what it stands on (`footprint`), and the
surface it offers to another object (`support`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import mujoco
import numpy as np

GROUP_SCENE, GROUP_HIDDEN = 0, 3            # as sim/scene.py: group 0 is drawn, group 3 only collides

_BOX, _CYL = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER


@dataclass
class Support:
    """A level surface another object can be put on, in the owner's frame."""
    z: float                     # height of the surface above the owner's underside
    half: np.ndarray             # half extents (x, y) of the area that carries weight
    walled: bool                 # True: the area is enclosed (a tray), the whole footprint must be inside it


@dataclass
class Shape:
    kind: str
    footprint: np.ndarray        # half extents (x, y) of what the object stands on
    height: float                # overall height
    support: Optional[Support]


def shape_of(o: dict) -> Shape:
    kind = str(o["kind"]).lower()
    if kind == "box":
        sx, sy, sz = (float(v) for v in o["size"])
        return Shape(kind, np.array([sx, sy]) / 2.0, sz, Support(sz, np.array([sx, sy]) / 2.0, False))
    if kind == "tray":
        outer, inner = np.asarray(o["outer"], dtype=np.float64), np.asarray(o["inner"], dtype=np.float64)
        return Shape(kind, outer / 2.0, float(o["rim_height"]),
                     Support(float(o["floor_thickness"]), inner / 2.0, True))
    if kind == "studded_block":
        base, body, st = o["base"], o["body"], o["studs"]
        top = float(base[2]) + float(body[2]) + float(st["height"])
        n = np.asarray(st.get("count", [2, 2]), dtype=np.float64)
        # the studs' outer edges bound the area a flat underside can rest on
        half = (n - 1.0) * float(st["spacing"]) / 2.0 + float(st["diameter"]) / 2.0
        return Shape(kind, np.array([base[0], base[1]], dtype=np.float64) / 2.0, top, Support(top, half, False))
    raise ValueError(f"unknown object kind '{kind}' (box | tray | studded_block)")


def _friction(o: dict) -> list:
    return [float(o.get("friction", 1.0)), 0.02, 0.001]


def add_object(wb, name: str, o: dict, xy, yaw: float, z_table: float):
    """Add one object to the world body `wb` of an MjSpec, standing on the table at `xy`."""
    kind = str(o["kind"]).lower()
    body = wb.add_body(name=name, pos=[float(xy[0]), float(xy[1]), z_table],
                       quat=[np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])
    if not bool(o.get("fixed", False)):
        body.add_freejoint(name=f"{name}_free")
    fric, mass = _friction(o), float(o["mass"])
    solid = dict(friction=fric, condim=4, solref=[0.01, 1.0])

    if kind == "box":
        hx, hy, hz = (float(v) / 2.0 for v in o["size"])
        body.add_geom(name=f"{name}_geom", type=_BOX, size=[hx, hy, hz], pos=[0.0, 0.0, hz], mass=mass,
                      rgba=o.get("rgba", [0.2, 0.6, 0.25, 1.0]), group=GROUP_SCENE, **solid)

    elif kind == "tray":
        (L, W), (l, w) = (float(v) for v in o["outer"]), (float(v) for v in o["inner"])
        H, tf = float(o["rim_height"]), float(o["floor_thickness"])
        rgba = o.get("rgba", [0.95, 0.95, 0.93, 1.0])
        wx, wy, wh = (L - l) / 2.0, (W - w) / 2.0, H - tf            # wall thicknesses and height
        parts = [("floor", [L / 2.0, W / 2.0, tf / 2.0], [0.0, 0.0, tf / 2.0])]
        for s in (-1.0, 1.0):
            parts.append((f"wall_x{'p' if s > 0 else 'n'}", [wx / 2.0, W / 2.0, wh / 2.0],
                          [s * (l / 2.0 + wx / 2.0), 0.0, tf + wh / 2.0]))
            parts.append((f"wall_y{'p' if s > 0 else 'n'}", [l / 2.0, wy / 2.0, wh / 2.0],
                          [0.0, s * (w / 2.0 + wy / 2.0), tf + wh / 2.0]))
        vol = np.array([8.0 * p[1][0] * p[1][1] * p[1][2] for p in parts])
        for (part, half, pos), v in zip(parts, vol):
            body.add_geom(name=f"{name}_{part}", type=_BOX, size=half, pos=pos, mass=mass * v / vol.sum(),
                          rgba=rgba, group=GROUP_SCENE, **solid)

    elif kind == "studded_block":
        base, blk, st = [float(v) for v in o["base"]], [float(v) for v in o["body"]], o["studs"]
        d, sh, sp = float(st["diameter"]), float(st["height"]), float(st["spacing"])
        nx, ny = (int(v) for v in st.get("count", [2, 2]))
        v_base, v_blk = base[0] * base[1] * base[2], blk[0] * blk[1] * blk[2]
        v_stud = np.pi * (d / 2.0) ** 2 * sh
        v_all = v_base + v_blk + nx * ny * v_stud
        # The base plate is a body of its own, rigidly attached (no joint). Object masks are
        # "every geom of the object's body" (sim/world.py), and the plate must not be in the
        # block's: in the recordings the prompt returns the colored block alone, so the block's
        # keypoints, and with them its position, are the block's and not the wider plate's.
        plate = body if bool(o.get("base_in_mask", False)) else body.add_body(name=f"{name}_base")
        plate.add_geom(name=f"{name}_base_geom", type=_BOX, size=[base[0] / 2.0, base[1] / 2.0, base[2] / 2.0],
                       pos=[0.0, 0.0, base[2] / 2.0], mass=mass * v_base / v_all,
                       rgba=o.get("base_rgba", [0.08, 0.08, 0.08, 1.0]), group=GROUP_SCENE, **solid)
        rgba = o.get("rgba", [0.78, 0.10, 0.10, 1.0])
        body.add_geom(name=f"{name}_geom", type=_BOX, size=[blk[0] / 2.0, blk[1] / 2.0, blk[2] / 2.0],
                      pos=[0.0, 0.0, base[2] + blk[2] / 2.0], mass=mass * v_blk / v_all, rgba=rgba,
                      group=GROUP_SCENE, **solid)
        z_stud = base[2] + blk[2] + sh / 2.0
        for i in range(nx):
            for j in range(ny):
                p = [(i - (nx - 1) / 2.0) * sp, (j - (ny - 1) / 2.0) * sp, z_stud]
                # DRAWN as a cylinder, TOUCHED as the square around it. MuJoCo reports one
                # contact point for a box on a cylinder's flat end, wherever its solver lands;
                # a box on a box gives the corners of the overlap, which is what makes a cube
                # sit still on four studs. Along the block's axes the square reaches exactly as
                # far as the stud does, so the limit of balance there is the real one.
                body.add_geom(name=f"{name}_stud{i}{j}", type=_CYL, size=[d / 2.0, sh / 2.0, 0.0], pos=p, mass=0.0,
                              density=0.0, rgba=rgba, contype=0, conaffinity=0, group=GROUP_SCENE)
                body.add_geom(name=f"{name}_stud{i}{j}_c", type=_BOX, size=[d / 2.0, d / 2.0, sh / 2.0], pos=p,
                              mass=mass * v_stud / v_all, rgba=[0.9, 0.3, 0.3, 0.3], group=GROUP_HIDDEN, **solid)
    else:
        raise ValueError(f"unknown object kind '{kind}'")
    return body


# ---------------------------------------------------------------------------------------
# Where one object is relative to another (scoring)
# ---------------------------------------------------------------------------------------
def tilt_deg(T: np.ndarray, any_face: bool) -> float:
    """Angle between the object's vertical and the world's. `any_face`: a box may lie on any
    of its faces and still be level."""
    col = np.abs(T[2, :3])
    return float(np.degrees(np.arccos(np.clip(col.max() if any_face else T[2, 2], -1.0, 1.0))))


def box_bottom(T: np.ndarray, size) -> tuple:
    """(lowest height, the four lowest corners in the world) of a box whose origin is the
    center of its underside, in whatever attitude it lies."""
    half = np.asarray(size, dtype=np.float64) / 2.0
    corners = np.array([[sx * half[0], sy * half[1], half[2] + sz * half[2]]
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    world = (T[:3, :3] @ corners.T).T + T[:3, 3]
    order = np.argsort(world[:, 2])
    return float(world[order[0], 2]), world[order[:4]]


def placement(T_obj: np.ndarray, o: dict, T_on: np.ndarray, on: dict, tol: Dict[str, float]) -> dict:
    """Does object `o` (pose T_obj) rest on object `on` (pose T_on)?

    Rests = level, its underside at the height of the surface `on` offers, and
        on a walled surface (a tray's floor): its whole underside inside the walls;
        on an open one (a block's studs, a box's top): its center over the carrying area.
    """
    shp, sup_shape = shape_of(o), shape_of(on)
    sup = sup_shape.support
    is_box = shp.kind == "box"
    size = o["size"] if is_box else [2 * shp.footprint[0], 2 * shp.footprint[1], shp.height]
    bottom_z, low = box_bottom(T_obj, size)
    surface_z = float((T_on @ np.array([0.0, 0.0, sup.z, 1.0]))[2])
    inv_on = np.linalg.inv(T_on)
    low_local = (inv_on[:3, :3] @ low.T).T + inv_on[:3, 3]                 # underside corners in the support's frame
    centre = np.array([T_obj[:3, :3] @ np.array([0.0, 0.0, shp.height / 2.0]) + T_obj[:3, 3]])
    c_local = ((inv_on[:3, :3] @ centre.T).T + inv_on[:3, 3])[0]
    margin = sup.half - np.abs(low_local[:, :2]).max(axis=0)                 # > 0: inside, per axis
    tilt = tilt_deg(T_obj, any_face=is_box)
    tilt_on = tilt_deg(T_on, any_face=False)
    gap = bottom_z - surface_z
    level = tilt <= tol["tilt_deg"] and tilt_on <= tol["tilt_deg"]
    at_height = abs(gap) <= tol["height"]
    if sup.walled:
        inside = bool((margin >= -tol["edge"]).all())
    else:
        inside = bool((np.abs(c_local[:2]) <= sup.half + tol["edge"]).all())
    return {"placed": bool(level and at_height and inside), "level": bool(level), "at_height": bool(at_height),
            "inside": inside, "offset_xy": c_local[:2].tolist(), "gap": float(gap), "tilt_deg": tilt,
            "support_tilt_deg": tilt_on, "margin_xy": margin.tolist()}
