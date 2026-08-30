"""
Step 7: Close adjacent-surface Z seams (slice + smooth), then add roll.

Phase A — overlapping parallel/anti-parallel roads that should share one
carriageway are aligned on the overlapping station range only. Regular-road
endpoints stay pinned to their junctions (ring / intersection graph). Simple
through-junctions (few connections) may take a sloped or averaged Z so their
connectors sit on that same surface. Complex intersections are not moved;
neighbors slice toward them instead.

Phase B — regular roads get OpenDRIVE superelevation so remaining residual
offset becomes a cross-slope. Roll tapers to 0 at both ends.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from lxml import etree

from scipy.spatial import cKDTree
from scipy.signal import savgol_filter

from config import (
    OUTPUT_XODR,
    ALIGN_CARRIAGEWAY_PLANE,
    ALIGN_ADJACENT_Z,
    PLANE_SAMPLE_M,
    PLANE_MIN_LEN_M,
    PLANE_MAX_LATERAL_M,
    PLANE_HDG_TOL_DEG,
    PLANE_MAX_CROSS_SLOPE,
    PLANE_JUNCTION_TAPER_M,
    ADJ_MAX_LATERAL_M,
    ADJ_MIN_OVERLAP_M,
    ADJ_MIN_OVERLAP_FRAC,
    ADJ_MIN_GAP_M,
    ADJ_BLEND_M,
    ADJ_MAX_ITERS,
    ADJ_SIMPLE_JUNC_CONN,
    ADJ_SATELLITE_LINK_M,
    ADJ_LINEARIZE_MAX_M,
    MAX_GRADE_PCT,
)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _poly3(a, b, c, d, p):
    return a + b * p + c * p * p + d * p * p * p


def _dpoly3(a, b, c, d, p):
    return b + 2.0 * c * p + 3.0 * d * p * p


def eval_elevation(elevs, s):
    """elevs: list of (s0, a, b, c, d) sorted by s0."""
    if not elevs:
        return 0.0
    entry = elevs[0]
    for e in elevs:
        if e[0] <= s:
            entry = e
        else:
            break
    s0, a, b, c, d = entry
    ds = s - s0
    return a + b * ds + c * ds * ds + d * ds * ds * ds


def _eval_geometry(geom, s_abs):
    """Return (x, y, hdg) at absolute road station s on one planView geometry."""
    s0 = float(geom.get("s", 0))
    x0 = float(geom.get("x", 0))
    y0 = float(geom.get("y", 0))
    hdg0 = float(geom.get("hdg", 0))
    length = float(geom.get("length", 0))
    sl = max(0.0, min(s_abs - s0, max(length, 1e-9)))

    line = geom.find("line")
    if line is not None:
        return (
            x0 + sl * math.cos(hdg0),
            y0 + sl * math.sin(hdg0),
            hdg0,
        )

    arc = geom.find("arc")
    if arc is not None:
        curv = float(arc.get("curvature", 0))
        if abs(curv) < 1e-12:
            return (x0 + sl * math.cos(hdg0), y0 + sl * math.sin(hdg0), hdg0)
        r = 1.0 / curv
        dh = sl * curv
        hdg = hdg0 + dh
        x = x0 + r * (math.sin(hdg) - math.sin(hdg0))
        y = y0 - r * (math.cos(hdg) - math.cos(hdg0))
        return x, y, hdg

    pp = geom.find("paramPoly3")
    if pp is not None:
        aU, bU, cU, dU = (float(pp.get(k, 0)) for k in ("aU", "bU", "cU", "dU"))
        aV, bV, cV, dV = (float(pp.get(k, 0)) for k in ("aV", "bV", "cV", "dV"))
        p = sl / length if pp.get("pRange", "normalized") == "normalized" else sl
        u = _poly3(aU, bU, cU, dU, p)
        v = _poly3(aV, bV, cV, dV, p)
        du = _dpoly3(aU, bU, cU, dU, p)
        dv = _dpoly3(aV, bV, cV, dV, p)
        x = x0 + u * math.cos(hdg0) - v * math.sin(hdg0)
        y = y0 + u * math.sin(hdg0) + v * math.cos(hdg0)
        hdg = hdg0 + math.atan2(dv, du)
        return x, y, hdg

    return x0 + sl * math.cos(hdg0), y0 + sl * math.sin(hdg0), hdg0


def _left_vec(hdg):
    """OpenDRIVE +t (left of travel)."""
    return -math.sin(hdg), math.cos(hdg)


# ---------------------------------------------------------------------------
# Road record
# ---------------------------------------------------------------------------

@dataclass
class RoadGeom:
    el: etree._Element
    rid: str
    length: float
    pred: str
    succ: str
    elevs: list
    geoms: list
    is_junc: bool = False
    junc_id: str = ""
    samples: list = field(default_factory=list)  # (s, x, y, hdg, z)

    def pose(self, s):
        s = min(max(s, 0.0), self.length)
        geom = self.geoms[0]
        for g in self.geoms:
            if float(g.get("s", 0)) <= s:
                geom = g
            else:
                break
        x, y, hdg = _eval_geometry(geom, s)
        return x, y, hdg, eval_elevation(self.elevs, s)


def _link_junc(road_el, tag):
    link = road_el.find("link")
    if link is None:
        return ""
    el = link.find(f"{tag}[@elementType='junction']")
    return el.get("elementId", "") if el is not None else ""


def parse_roads(root, regular_only=True, min_len=None):
    if min_len is None:
        min_len = PLANE_MIN_LEN_M
    roads = []
    for road in root.findall("road"):
        is_junc = road.get("junction", "-1") != "-1"
        if regular_only and is_junc:
            continue
        length = float(road.get("length", 0))
        if length < min_len:
            continue
        elevs = []
        for e in road.findall("./elevationProfile/elevation"):
            elevs.append((
                float(e.get("s", 0)),
                float(e.get("a", 0)),
                float(e.get("b", 0)),
                float(e.get("c", 0)),
                float(e.get("d", 0)),
            ))
        elevs.sort(key=lambda t: t[0])
        geoms = list(road.findall("./planView/geometry"))
        if not geoms or not elevs:
            continue
        rg = RoadGeom(
            el=road,
            rid=road.get("id", ""),
            length=length,
            pred=_link_junc(road, "predecessor"),
            succ=_link_junc(road, "successor"),
            elevs=elevs,
            geoms=geoms,
            is_junc=is_junc,
            junc_id=road.get("junction", "-1") if is_junc else "",
        )
        n = max(3, int(math.ceil(length / PLANE_SAMPLE_M)) + 1)
        ss = np.linspace(0.0, length, n)
        rg.samples = [(float(s),) + rg.pose(float(s)) for s in ss]
        roads.append(rg)
    return roads


# ---------------------------------------------------------------------------
# Roll from nearest parallel neighbor (elevation unchanged)
# ---------------------------------------------------------------------------

def _hdg_diff(a, b):
    d = abs(a - b) % (2.0 * math.pi)
    return min(d, 2.0 * math.pi - d)


def _parallel_or_opposite(ha, hb):
    d = _hdg_diff(ha, hb)
    tol = math.radians(PLANE_HDG_TOL_DEG)
    return d <= tol or abs(d - math.pi) <= tol


def _taper_w(s, length, taper):
    if taper <= 0 or length <= 2.0 * taper:
        return 1.0
    if s < taper:
        return s / taper
    if s > length - taper:
        return (length - s) / taper
    return 1.0


# ---------------------------------------------------------------------------
# Phase A: adjacent-surface Z (overlap slice + smooth)
# ---------------------------------------------------------------------------

def _junction_nconn(root) -> dict[str, int]:
    counts: dict[str, int] = {}
    for junc in root.findall("junction"):
        counts[junc.get("id", "")] = len(junc.findall("connection"))
    return counts


def _refresh_from_xml(rg: RoadGeom, sample_m: float):
    elevs = []
    for e in rg.el.findall("./elevationProfile/elevation"):
        elevs.append((
            float(e.get("s", 0)),
            float(e.get("a", 0)),
            float(e.get("b", 0)),
            float(e.get("c", 0)),
            float(e.get("d", 0)),
        ))
    elevs.sort(key=lambda t: t[0])
    rg.elevs = elevs
    n = max(3, int(math.ceil(rg.length / sample_m)) + 1)
    ss = np.linspace(0.0, rg.length, n)
    rg.samples = [(float(s),) + rg.pose(float(s)) for s in ss]


def _frozen_junctions(roads: list[RoadGeom], nconn: dict[str, int]) -> set[str]:
    """Complex intersections plus satellites reached by a short link.

    A 20–30 m through-road (e.g. 3172) between J48 and a real intersection
    is part of that intersection. Moving the satellite breaks the ring.
    """
    complex_ids = {j for j, n in nconn.items() if n > ADJ_SIMPLE_JUNC_CONN}
    frozen = set(complex_ids)
    for r in roads:
        if r.is_junc or r.length > ADJ_SATELLITE_LINK_M:
            continue
        ends = [e for e in (r.pred, r.succ) if e]
        if any(e in complex_ids for e in ends):
            frozen.update(ends)
    return frozen


def _is_simple_junc(rg: RoadGeom, nconn: dict[str, int],
                    frozen: set[str] | None = None) -> bool:
    if not rg.is_junc:
        return False
    if frozen and rg.junc_id in frozen:
        return False
    return nconn.get(rg.junc_id, 99) <= ADJ_SIMPLE_JUNC_CONN


def find_overlap_slices(roads: list[RoadGeom]) -> list[dict]:
    by_id = {r.rid: r for r in roads}
    xy = []
    meta = []
    for r in roads:
        for i, (_s, x, y, _h, _z) in enumerate(r.samples):
            xy.append((x, y))
            meta.append((r.rid, i))
    if not xy:
        return []
    tree = cKDTree(np.asarray(xy))
    hits: dict[tuple[str, str], list] = {}
    hdg_tol = math.radians(PLANE_HDG_TOL_DEG)

    for r in roads:
        for s, x, y, h, z in r.samples:
            idxs = tree.query_ball_point([x, y], r=ADJ_MAX_LATERAL_M)
            best: dict[str, tuple] = {}
            for idx in idxs:
                oid, oi = meta[int(idx)]
                if oid == r.rid:
                    continue
                o = by_id[oid]
                s2, x2, y2, h2, z2 = o.samples[oi]
                dist = math.hypot(x2 - x, y2 - y)
                dhdg = _hdg_diff(h, h2)
                same_dir = dhdg <= hdg_tol
                opp_dir = abs(dhdg - math.pi) <= hdg_tol
                if not same_dir and not opp_dir:
                    continue
                lx, ly = _left_vec(h)
                t_sep = (x2 - x) * lx + (y2 - y) * ly
                # Same-direction matches must sit beside the road. Opposite
                # carriageways often share a reference line (t≈0) and must
                # still be accepted.
                if same_dir and abs(t_sep) < 0.35 * max(dist, 0.35):
                    continue
                prev = best.get(oid)
                if prev is None or dist < prev[0]:
                    best[oid] = (dist, s2, z2)
            for oid, (dist, s2, z2) in best.items():
                key = (r.rid, oid) if r.rid < oid else (oid, r.rid)
                rec = (s, s2, z, z2, dist) if r.rid < oid else (s2, s, z2, z, dist)
                hits.setdefault(key, []).append(rec)

    slices = []
    for (ida, idb), recs in hits.items():
        if len(recs) < 3:
            continue
        a, b = by_id[ida], by_id[idb]
        sa = [t[0] for t in recs]
        sb = [t[1] for t in recs]
        dz = [abs(t[2] - t[3]) for t in recs]
        olap = max(max(sa) - min(sa), max(sb) - min(sb))
        minlen = min(a.length, b.length)
        if olap < ADJ_MIN_OVERLAP_M and olap < ADJ_MIN_OVERLAP_FRAC * minlen:
            continue
        max_dz = float(max(dz))
        if max_dz < ADJ_MIN_GAP_M:
            continue
        slices.append({
            "a": a,
            "b": b,
            "recs": recs,
            "olap": olap,
            "max_dz": max_dz,
            "mean_dz": float(np.mean(dz)),
            "sa0": float(min(sa)),
            "sa1": float(max(sa)),
            "sb0": float(min(sb)),
            "sb1": float(max(sb)),
        })
    slices.sort(key=lambda s: -s["max_dz"])
    return slices


def _pair_targets(slc: dict, nconn: dict[str, int], frozen: set[str]):
    a, b = slc["a"], slc["b"]
    a_pin_all = a.is_junc and not _is_simple_junc(a, nconn, frozen)
    b_pin_all = b.is_junc and not _is_simple_junc(b, nconn, frozen)
    ta, tb = [], []
    for sa, sb, za, zb, _dist in slc["recs"]:
        wa = wb = 1.0
        if not a.is_junc and sa < 0.75 and a.pred:
            wa = 1e6
        if not a.is_junc and sa > a.length - 0.75 and a.succ:
            wa = 1e6
        if not b.is_junc and sb < 0.75 and b.pred:
            wb = 1e6
        if not b.is_junc and sb > b.length - 0.75 and b.succ:
            wb = 1e6
        if a_pin_all:
            wa = 1e6
        if b_pin_all:
            wb = 1e6
        if wa > 1e5 and wb > 1e5:
            continue
        zt = (wa * za + wb * zb) / (wa + wb)
        ta.append((sa, zt))
        tb.append((sb, zt))
    return ta, tb


def _interp_z(targets: list[tuple[float, float]], s: float, fallback: float) -> float:
    if not targets:
        return fallback
    targets = sorted(targets, key=lambda t: t[0])
    if s <= targets[0][0]:
        return targets[0][1]
    if s >= targets[-1][0]:
        return targets[-1][1]
    for i in range(1, len(targets)):
        s0, z0 = targets[i - 1]
        s1, z1 = targets[i]
        if s0 <= s <= s1:
            t = (s - s0) / max(s1 - s0, 1e-9)
            return z0 + t * (z1 - z0)
    return fallback


def _apply_slice(ss, zs, s0, s1, targets, blend):
    out = list(zs)
    for i, s in enumerate(ss):
        if s0 <= s <= s1:
            out[i] = _interp_z(targets, s, zs[i])
        elif blend > 0 and s0 - blend <= s < s0:
            w = (s - (s0 - blend)) / blend
            out[i] = zs[i] * (1.0 - w) + _interp_z(targets, s0, zs[i]) * w
        elif blend > 0 and s1 < s <= s1 + blend:
            w = ((s1 + blend) - s) / blend
            out[i] = zs[i] * (1.0 - w) + _interp_z(targets, s1, zs[i]) * w
    return out


def _merge_slices(ss, zs, jobs, blend):
    """Average every slice target that covers a station (no last-write wins)."""
    out = list(zs)
    for i, s in enumerate(ss):
        vals = []
        weights = []
        for s0, s1, targets in jobs:
            if s0 <= s <= s1:
                vals.append(_interp_z(targets, s, zs[i]))
                weights.append(1.0)
            elif blend > 0 and s0 - blend <= s < s0:
                w = (s - (s0 - blend)) / blend
                vals.append(_interp_z(targets, s0, zs[i]))
                weights.append(w)
            elif blend > 0 and s1 < s <= s1 + blend:
                w = ((s1 + blend) - s) / blend
                vals.append(_interp_z(targets, s1, zs[i]))
                weights.append(w)
        if vals:
            out[i] = sum(v * w for v, w in zip(vals, weights)) / sum(weights)
    return out


def _enforce_grade(xs, ys, zs, max_grade):
    out = list(zs)
    lim = max_grade / 100.0
    for i in range(1, len(out)):
        ds = math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
        if ds < 1e-6:
            continue
        dz = out[i] - out[i - 1]
        if abs(dz) > lim * ds:
            out[i] = out[i - 1] + math.copysign(lim * ds, dz)
    for i in range(len(out) - 2, -1, -1):
        ds = math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])
        if ds < 1e-6:
            continue
        dz = out[i] - out[i + 1]
        if abs(dz) > lim * ds:
            out[i] = out[i + 1] + math.copysign(lim * ds, dz)
    out[0] = zs[0]
    out[-1] = zs[-1]
    return out


def _smooth_profile(rg: RoadGeom, zs, pin0, pin1):
    ss = [s for s, *_ in rg.samples]
    xs = [x for _s, x, _y, _h, _z in rg.samples]
    ys = [y for _s, _x, y, _h, _z in rg.samples]
    out = list(zs)
    out[0] = pin0
    out[-1] = pin1
    if len(out) >= 7:
        win = min(11, len(out) if len(out) % 2 == 1 else len(out) - 1)
        if win >= 5:
            sm = savgol_filter(out, win, 2)
            out = list(sm)
            out[0] = pin0
            out[-1] = pin1
    out = _enforce_grade(xs, ys, out, MAX_GRADE_PCT)
    out[0] = pin0
    out[-1] = pin1
    return list(zip(ss, out))


def apply_elevation(rg: RoadGeom, samples):
    elev_parent = _ensure_child_after(rg.el, "elevationProfile", ["planView", "type"])
    _write_cubic_profile(elev_parent, "elevation", samples, rg.length)
    _refresh_from_xml(rg, PLANE_SAMPLE_M)


def _linearize_short_roads(roads: list[RoadGeom]) -> int:
    """Replace short-road Z wiggles with a single ramp between endpoints."""
    n = 0
    for rg in roads:
        if rg.is_junc or rg.length > ADJ_LINEARIZE_MAX_M or not rg.samples:
            continue
        z0 = rg.samples[0][-1]
        z1 = rg.samples[-1][-1]
        ss = [s for s, *_ in rg.samples]
        zs = [z0 + (z1 - z0) * (s / rg.length) for s in ss]
        old = [z for *_r, z in rg.samples]
        if max(abs(a - b) for a, b in zip(zs, old)) < 1e-4:
            continue
        apply_elevation(rg, list(zip(ss, zs)))
        n += 1
    return n


def align_adjacent_z(roads: list[RoadGeom], nconn: dict[str, int]) -> dict:
    by_id = {r.rid: r for r in roads}
    frozen = _frozen_junctions(roads, nconn)
    n_slices = 0
    n_roads = 0
    worst_in = 0.0
    worst_out = 0.0
    moved_juncs: set[str] = set()

    for it in range(ADJ_MAX_ITERS):
        slices = find_overlap_slices(roads)
        if not slices:
            break
        if it == 0:
            n_slices = len(slices)
            worst_in = slices[0]["max_dz"]
        pending: dict[str, list] = {}
        for slc in slices:
            ta, tb = _pair_targets(slc, nconn, frozen)
            if ta:
                pending.setdefault(slc["a"].rid, []).append((slc["sa0"], slc["sa1"], ta))
            if tb:
                pending.setdefault(slc["b"].rid, []).append((slc["sb0"], slc["sb1"], tb))
        if not pending:
            break

        changed = 0
        for rid, jobs in pending.items():
            rg = by_id[rid]
            ss = [s for s, *_ in rg.samples]
            zs = [z for *_rest, z in rg.samples]
            new_z = _merge_slices(ss, zs, jobs, ADJ_BLEND_M)
            if max(abs(a - b) for a, b in zip(new_z, zs)) < 1e-4:
                continue
            if rg.is_junc:
                if not _is_simple_junc(rg, nconn, frozen):
                    continue
                apply_elevation(rg, list(zip(ss, new_z)))
                moved_juncs.add(rg.junc_id)
            else:
                pin0 = zs[0] if rg.pred else new_z[0]
                pin1 = zs[-1] if rg.succ else new_z[-1]
                apply_elevation(rg, _smooth_profile(rg, new_z, pin0, pin1))
            changed += 1
        n_roads += changed

        # Re-pin regular approaches if a simple junction moved.
        if moved_juncs:
            junc_z = {}
            for rg in roads:
                if rg.junc_id in moved_juncs and rg.samples:
                    z0 = rg.samples[0][-1]
                    z1 = rg.samples[-1][-1]
                    junc_z.setdefault(rg.junc_id, []).extend([z0, z1])
            junc_z = {j: float(np.mean(vs)) for j, vs in junc_z.items()
                      if j not in frozen}
            for rg in roads:
                if rg.is_junc:
                    continue
                z0 = rg.samples[0][-1]
                z1 = rg.samples[-1][-1]
                n0 = junc_z.get(rg.pred, z0)
                n1 = junc_z.get(rg.succ, z1)
                if abs(n0 - z0) < 1e-4 and abs(n1 - z1) < 1e-4:
                    continue
                zs = [z for *_r, z in rg.samples]
                apply_elevation(rg, _smooth_profile(rg, zs, n0, n1))
                changed += 1

        if changed == 0:
            break

    n_lin = _linearize_short_roads(roads)
    slices = find_overlap_slices(roads)
    worst_out = slices[0]["max_dz"] if slices else 0.0
    return {
        "n_slices": n_slices,
        "n_roads": n_roads,
        "n_juncs": len(moved_juncs),
        "n_linear": n_lin,
        "worst_in": worst_in,
        "worst_out": worst_out,
        "remain": len(slices),
    }


def _build_neighbor_index(roads: list[RoadGeom]):
    xy = []
    meta = []  # (rid, x, y, hdg, z)
    for r in roads:
        for _s, x, y, hdg, z in r.samples:
            xy.append((x, y))
            meta.append((r.rid, x, y, hdg, z))
    if not xy:
        return None, []
    return cKDTree(np.asarray(xy)), meta


def plan_roll(rg: RoadGeom, tree, meta) -> list[tuple[float, float]]:
    """Return (s, roll_rad). Elevation is not used for write-back."""
    if tree is None:
        return [(s, 0.0) for s, *_ in rg.samples]
    roll_lim = math.atan(PLANE_MAX_CROSS_SLOPE)
    out = []
    for s, x, y, hdg, z in rg.samples:
        roll = 0.0
        dists, idxs = tree.query([x, y], k=min(24, len(meta)))
        dists = np.atleast_1d(dists)
        idxs = np.atleast_1d(idxs)
        for dist, idx in zip(dists, idxs):
            if dist > PLANE_MAX_LATERAL_M:
                break
            n_rid, nx, ny, nhdg, nz = meta[int(idx)]
            if n_rid == rg.rid:
                continue
            if dist > 4.0 and not _parallel_or_opposite(hdg, nhdg):
                continue
            lx, ly = _left_vec(hdg)
            t_sep = (nx - x) * lx + (ny - y) * ly
            # Neighbor must sit beside the road, not ahead/behind along track.
            if abs(t_sep) < 0.4 * max(dist, 0.35):
                continue
            den = t_sep if abs(t_sep) >= 0.35 else math.copysign(0.35, t_sep if t_sep != 0 else 1.0)
            roll = float(np.clip(math.atan((nz - z) / den), -roll_lim, roll_lim))
            break
        out.append((s, _taper_w(s, rg.length, PLANE_JUNCTION_TAPER_M) * roll))
    return out


# ---------------------------------------------------------------------------
# Write-back
# ---------------------------------------------------------------------------

def _write_cubic_profile(parent, tag, samples, length):
    """Replace children of parent with piecewise-linear OpenDRIVE cubics."""
    for child in list(parent):
        parent.remove(child)
    if not samples:
        return
    samples = sorted(samples, key=lambda t: t[0])
    cleaned = [samples[0]]
    for s, val in samples[1:]:
        if s - cleaned[-1][0] > 0.05:
            cleaned.append((s, val))
        else:
            cleaned[-1] = (s, val)
    if cleaned[-1][0] < length - 0.05:
        cleaned.append((length, cleaned[-1][1]))

    for i, (s0, v0) in enumerate(cleaned):
        if i + 1 < len(cleaned):
            s1, v1 = cleaned[i + 1]
            ds = max(s1 - s0, 1e-6)
            b = (v1 - v0) / ds
        else:
            b = 0.0
        el = etree.SubElement(parent, tag)
        el.set("s", f"{s0:.8f}")
        el.set("a", f"{v0:.8f}")
        el.set("b", f"{b:.8f}")
        el.set("c", "0")
        el.set("d", "0")


def _ensure_child_after(road_el, tag, after_tags):
    el = road_el.find(tag)
    if el is not None:
        return el
    el = etree.Element(tag)
    anchor = None
    for t in after_tags:
        found = road_el.find(t)
        if found is not None:
            anchor = found
    if anchor is not None:
        anchor.addnext(el)
    else:
        road_el.insert(0, el)
    return el


def _wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _hermite_pp3(x0, y0, h0, x1, y1, h1):
    """Cubic Hermite in the start frame → OpenDRIVE paramPoly3 (normalized)."""
    dx, dy = x1 - x0, y1 - y0
    chord = math.hypot(dx, dy)
    dh = _wrap_pi(h1 - h0)
    if chord < 1e-6:
        L = 1e-3
    elif abs(dh) < 1e-6:
        L = chord
    else:
        L = chord * abs(dh) / max(2.0 * math.sin(abs(dh) * 0.5), 1e-6)
    L = max(L, chord, 0.05)
    u1 = dx * math.cos(h0) + dy * math.sin(h0)
    v1 = -dx * math.sin(h0) + dy * math.cos(h0)
    bU = L
    dU = L * math.cos(dh) + L - 2.0 * u1
    cU = u1 - L - dU
    dV = L * math.sin(dh) - 2.0 * v1
    cV = v1 - dV
    return L, {
        "aU": 0.0, "bU": bU, "cU": cU, "dU": dU,
        "aV": 0.0, "bV": 0.0, "cV": cV, "dV": dV,
    }


def _road_pose(road, s):
    geoms = list(road.findall("./planView/geometry"))
    geom = geoms[0]
    for g in geoms:
        if float(g.get("s", 0)) <= s:
            geom = g
        else:
            break
    return _eval_geometry(geom, s)


def _road_elevs(road):
    elevs = []
    for e in road.findall("./elevationProfile/elevation"):
        elevs.append((
            float(e.get("s", 0)),
            float(e.get("a", 0)),
            float(e.get("b", 0)),
            float(e.get("c", 0)),
            float(e.get("d", 0)),
        ))
    elevs.sort()
    return elevs


def _rewrite_profile(parent, tag, samples, length):
    for el in list(parent.findall(tag)):
        parent.remove(el)
    _write_cubic_profile(parent, tag, samples, length)


def _retaper_marks(road, new_len, old_len):
    end_old = old_len - 3.0
    for rm in road.findall(".//roadMark"):
        so = float(rm.get("sOffset", 0))
        if so > new_len + 0.05 or (old_len > 6.0 and abs(so - end_old) < 0.25):
            rm.set("sOffset", f"{max(new_len - 3.0, 0.0):.6f}")


def _shift_profile_start(parent, tag, s_cut, new_len, value_at_cut):
    kept = []
    for el in parent.findall(tag):
        s = float(el.get("s", 0))
        if s + 1e-6 < s_cut:
            continue
        kept.append((s - s_cut, float(el.get("a", 0))))
    samples = [(0.0, value_at_cut)]
    for s, v in kept:
        if s > 0.05:
            samples.append((s, v))
    if not samples or samples[-1][0] < new_len - 0.05:
        samples.append((new_len, samples[-1][1] if samples else value_at_cut))
    _rewrite_profile(parent, tag, samples, new_len)


def _clip_profile_end(parent, tag, new_len, value_at_end):
    samples = []
    for el in parent.findall(tag):
        s = float(el.get("s", 0))
        if s > new_len + 1e-6:
            continue
        samples.append((s, float(el.get("a", 0))))
    if not samples:
        samples = [(0.0, value_at_end)]
    if samples[-1][0] < new_len - 0.05:
        samples.append((new_len, value_at_end))
    else:
        samples[-1] = (new_len, value_at_end)
    _rewrite_profile(parent, tag, samples, new_len)


def trim_road_start(road, s_cut):
    """Drop [0, s_cut) of a regular road. s_cut must be a planView geom start."""
    old_len = float(road.get("length"))
    if s_cut < 0.5 or s_cut >= old_len - 1.0:
        return False
    geoms = list(road.findall("./planView/geometry"))
    cut_geom = None
    for g in geoms:
        if abs(float(g.get("s", 0)) - s_cut) < 1e-4:
            cut_geom = g
            break
    if cut_geom is None:
        return False
    z_cut = eval_elevation(_road_elevs(road), s_cut)
    roll_cut = 0.0
    lat = road.find("lateralProfile")
    if lat is not None:
        rolls = []
        for e in lat.findall("superelevation"):
            rolls.append((
                float(e.get("s", 0)),
                float(e.get("a", 0)),
                float(e.get("b", 0)),
                float(e.get("c", 0)),
                float(e.get("d", 0)),
            ))
        rolls.sort()
        if rolls:
            roll_cut = eval_elevation(rolls, s_cut)
    for g in geoms:
        if float(g.get("s", 0)) + 1e-6 < s_cut:
            g.getparent().remove(g)
        else:
            g.set("s", f"{float(g.get('s')) - s_cut:.8f}")
    new_len = old_len - s_cut
    road.set("length", f"{new_len:.8f}")
    elev_parent = road.find("elevationProfile")
    if elev_parent is not None:
        _shift_profile_start(elev_parent, "elevation", s_cut, new_len, z_cut)
    if lat is not None and lat.find("superelevation") is not None:
        _shift_profile_start(lat, "superelevation", s_cut, new_len, roll_cut)
    _retaper_marks(road, new_len, old_len)
    return True


def trim_road_end(road, new_len):
    """Shorten a road, keeping [0, new_len]. Last remaining geom must be a line."""
    old_len = float(road.get("length"))
    if new_len < 1.0 or new_len >= old_len - 0.5:
        return False
    geoms = list(road.findall("./planView/geometry"))
    keep = None
    for g in geoms:
        s0 = float(g.get("s", 0))
        L = float(g.get("length"))
        if s0 <= new_len <= s0 + L + 1e-6:
            keep = g
            break
    if keep is None or keep.find("line") is None:
        return False
    z_end = eval_elevation(_road_elevs(road), new_len)
    for g in geoms:
        if float(g.get("s", 0)) >= new_len - 1e-6:
            g.getparent().remove(g)
    keep.set("length", f"{new_len - float(keep.get('s')):.8f}")
    road.set("length", f"{new_len:.8f}")
    elev_parent = road.find("elevationProfile")
    if elev_parent is not None:
        _clip_profile_end(elev_parent, "elevation", new_len, z_end)
    lat = road.find("lateralProfile")
    if lat is not None and lat.find("superelevation") is not None:
        _clip_profile_end(lat, "superelevation", new_len, 0.0)
    for sig in road.findall("./signals/signal"):
        if float(sig.get("s", 0)) > new_len:
            sig.set("s", f"{new_len:.2f}")
    _retaper_marks(road, new_len, old_len)
    return True


def _set_connector_geom(road, x0, y0, h0, x1, y1, h1, z=204.033):
    L, coeff = _hermite_pp3(x0, y0, h0, x1, y1, h1)
    road.set("length", f"{L:.8f}")
    pv = road.find("planView")
    for g in list(pv.findall("geometry")):
        pv.remove(g)
    geom = etree.SubElement(pv, "geometry")
    geom.set("s", "0.00000000")
    geom.set("x", f"{x0:.8f}")
    geom.set("y", f"{y0:.8f}")
    geom.set("hdg", f"{h0:.8f}")
    geom.set("length", f"{L:.8f}")
    pp = etree.SubElement(geom, "paramPoly3")
    for k, v in coeff.items():
        pp.set(k, f"{v:.8f}")
    pp.set("pRange", "normalized")
    elev = road.find("elevationProfile")
    if elev is None:
        elev = etree.SubElement(road, "elevationProfile")
    _rewrite_profile(elev, "elevation", [(0.0, z), (L, z)], L)
    return L


def _pin_endpoint_z(road, z, at_start=True):
    """Force the first (or last) elevation sample so z-align pins this face."""
    elev = road.find("elevationProfile")
    if elev is None:
        return
    length = float(road.get("length"))
    samples = [(float(e.get("s", 0)), float(e.get("a", 0)))
               for e in elev.findall("elevation")]
    if not samples:
        samples = [(0.0, z), (length, z)]
    if at_start:
        samples[0] = (0.0, z)
    else:
        if samples[-1][0] < length - 0.05:
            samples.append((length, z))
        else:
            samples[-1] = (length, z)
    _rewrite_profile(elev, "elevation", samples, length)


def _drop_junction_road(root, junc, road_id):
    road = root.find(f"road[@id='{road_id}']")
    if road is not None:
        root.remove(road)
    for c in list(junc.findall("connection")):
        if c.get("connectingRoad") == road_id:
            junc.remove(c)


def repair_junction_123(root) -> dict:
    """Close the broken SW corner of OSM 67282139 (OpenDRIVE junction 123).

    netconvert started 3148 at the SUMO node (inside the box) instead of the
    south face, so it overlaps the junction by ~9 m. 3248 overshoots into the
    same box. Connector 3881 is a straight chord that meets 3148 100° off
    heading; 3884 starts 180° off 3248. Sub-metre U-turns 3879/3882 degenerate
    the corner mesh in RoadRunner.
    """
    stats = {"trimmed": [], "rebuilt": [], "dropped": []}
    junc = root.find("junction[@id='123']")
    r3148 = root.find("road[@id='3148']")
    r3172 = root.find("road[@id='3172']")
    r3248 = root.find("road[@id='3248']")
    if junc is None or r3148 is None or r3172 is None or r3248 is None:
        return stats

    x48, y48, h48 = _road_pose(r3148, 0.0)
    x72, y72, h72 = _road_pose(r3172, float(r3172.get("length")))
    along = (x72 - x48) * math.cos(h48) + (y72 - y48) * math.sin(h48)
    lat = -(x72 - x48) * math.sin(h48) + (y72 - y48) * math.cos(h48)
    if along > 4.0 and abs(lat) < 5.5:
        # 3172 already sits on the south face; pull 3148 back to a geom
        # boundary near that station (s=9.192 in the netconvert file).
        target = None
        for g in r3148.findall("./planView/geometry"):
            s0 = float(g.get("s", 0))
            if 6.0 <= s0 <= along + 3.0:
                target = s0
                break
        if target is not None and trim_road_start(r3148, target):
            stats["trimmed"].append(f"3148:-{target:.2f}")

    x48, y48, h48 = _road_pose(r3148, 0.0)
    x8, y8, h8 = _road_pose(r3248, float(r3248.get("length")))
    # 3248 should stop at the same south face (3172 end y), not inside 123.
    if y8 > y72 + 4.0:
        geoms = list(r3248.findall("./planView/geometry"))
        last = geoms[-1]
        if last.find("line") is not None:
            s0 = float(last.get("s", 0))
            x0 = float(last.get("x"))
            y0 = float(last.get("y"))
            h0 = float(last.get("hdg"))
            syn = math.sin(h0)
            if abs(syn) > 0.2:
                ds = (y72 - y0) / syn
                new_len = s0 + ds
                if 8.0 < new_len < float(r3248.get("length")) - 0.5:
                    if trim_road_end(r3248, new_len):
                        stats["trimmed"].append(f"3248:{new_len:.2f}")

    x48, y48, h48 = _road_pose(r3148, 0.0)
    x8, y8, h8 = _road_pose(r3248, float(r3248.get("length")))
    r3145 = root.find("road[@id='3145']")
    r3167 = root.find("road[@id='3167']")
    r2916 = root.find("road[@id='2916']")
    x45, y45, h45 = _road_pose(r3145, 0.0)
    x67, y67, h67 = _road_pose(r3167, float(r3167.get("length")))
    x16, y16, h16 = _road_pose(r2916, float(r2916.get("length")))

    # 3877 inherits 3167 lane -2; OpenDRIVE t=0 is the inner edge, so the
    # outer lane's inner edge is 3.2 m to the right of the reference.
    lx, ly = _left_vec(h67)
    x77, y77 = x67 - 3.2 * lx, y67 - 3.2 * ly
    for rid, start, end in (
        ("3877", (x77, y77, h67), (x48, y48, h48)),
        ("3881", (x16, y16, h16), (x48, y48, h48)),
        ("3884", (x8, y8, h8), (x45, y45, h45)),
    ):
        conn = root.find(f"road[@id='{rid}']")
        if conn is None:
            continue
        _set_connector_geom(conn, *start, *end)
        stats["rebuilt"].append(rid)

    for rid in ("3879", "3882"):
        if root.find(f"road[@id='{rid}']") is not None:
            _drop_junction_road(root, junc, rid)
            stats["dropped"].append(rid)

    z_apron = eval_elevation(_road_elevs(r3172), float(r3172.get("length")))
    _pin_endpoint_z(r3148, z_apron, at_start=True)
    _pin_endpoint_z(r3248, z_apron, at_start=False)
    return stats


def strip_phantom_junctions(root) -> int:
    """Drop road links that point at a junction id with no <junction> element.

    netconvert emits predecessor=junction:N for SUMO dead_ends but often
    writes no <junction id=N>. RoadRunner then fails to close the mesh
    around that node (black interior hole).
    """
    have = {j.get("id") for j in root.findall("junction")}
    n = 0
    for road in root.findall("road"):
        link = road.find("link")
        if link is None:
            continue
        for tag in ("predecessor", "successor"):
            el = link.find(tag)
            if el is None:
                continue
            if el.get("elementType") != "junction":
                continue
            if el.get("elementId") in have:
                continue
            link.remove(el)
            n += 1
    return n


def apply_roll(rg: RoadGeom, samples):
    """samples: (s, roll). Never writes elevationProfile."""
    road = rg.el
    lat_parent = _ensure_child_after(road, "lateralProfile", ["elevationProfile", "planView"])
    _write_cubic_profile(lat_parent, "superelevation", samples, rg.length)
    for lane in road.findall(".//lane"):
        if lane.get("type") == "driving":
            lane.set("level", "false")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def align_xodr(xodr_path: Path) -> dict:
    tree = etree.parse(str(xodr_path))
    root = tree.getroot()
    j123 = repair_junction_123(root)
    all_roads = parse_roads(root, regular_only=False, min_len=3.0)
    nconn = _junction_nconn(root)

    zstats = {"n_slices": 0, "n_roads": 0, "n_juncs": 0, "n_linear": 0,
              "worst_in": 0.0, "worst_out": 0.0, "remain": 0}
    if ALIGN_ADJACENT_Z:
        zstats = align_adjacent_z(all_roads, nconn)
        # Re-parse so roll sees the updated Z.
        all_roads = parse_roads(root, regular_only=False, min_len=3.0)

    regular = [r for r in all_roads if not r.is_junc and r.length >= PLANE_MIN_LEN_M]
    ntree, meta = _build_neighbor_index(all_roads)

    n_roll = 0
    max_abs_roll = 0.0
    if ALIGN_CARRIAGEWAY_PLANE:
        for rg in regular:
            samples = plan_roll(rg, ntree, meta)
            peak = max((abs(r) for _, r in samples), default=0.0)
            max_abs_roll = max(max_abs_roll, peak)
            if peak < 1e-5:
                continue
            apply_roll(rg, samples)
            n_roll += 1

    n_phantom = strip_phantom_junctions(root)
    tree.write(str(xodr_path), encoding="utf-8", xml_declaration=True)
    return {
        "n_regular": len(regular),
        "n_all": len(all_roads),
        "n_roll": n_roll,
        "max_abs_roll_deg": math.degrees(max_abs_roll),
        "n_phantom": n_phantom,
        "j123": j123,
        "path": xodr_path,
        **zstats,
    }


def main():
    if not ALIGN_CARRIAGEWAY_PLANE and not ALIGN_ADJACENT_Z:
        print("[SKIP] both ALIGN_ADJACENT_Z and ALIGN_CARRIAGEWAY_PLANE are False")
        return

    xodr = OUTPUT_XODR
    if not xodr.exists():
        print(f"[SKIP] {xodr} not found — run steps 3 and 5 first.")
        return

    print("=" * 60)
    print("Step 7: Align adjacent surfaces (slice+smooth) then roll")
    print("=" * 60)
    print(f"  File: {xodr}")
    stats = align_xodr(xodr)
    print(f"  Overlap slices in:  {stats['n_slices']}")
    print(f"  Roads Z-adjusted:   {stats['n_roads']}")
    print(f"  Simple junctions:   {stats['n_juncs']}")
    print(f"  Short roads linear: {stats.get('n_linear', 0)}")
    print(f"  Max seam in/out:    {stats['worst_in']:.3f} / {stats['worst_out']:.3f} m")
    print(f"  Remaining slices:   {stats['remain']}")
    print(f"  Regular roads:      {stats['n_regular']}")
    print(f"  Roads with roll:    {stats['n_roll']}")
    print(f"  Max |roll|:         {stats['max_abs_roll_deg']:.2f} deg")
    print(f"  Phantom junc links: {stats.get('n_phantom', 0)}")
    j123 = stats.get("j123") or {}
    if j123.get("trimmed") or j123.get("rebuilt") or j123.get("dropped"):
        print(f"  J123 trim:          {', '.join(j123.get('trimmed') or []) or '-'}")
        print(f"  J123 rebuilt:       {', '.join(j123.get('rebuilt') or []) or '-'}")
        print(f"  J123 dropped:       {', '.join(j123.get('dropped') or []) or '-'}")
    print(f"  Wrote {xodr.name}")


if __name__ == "__main__":
    main()
