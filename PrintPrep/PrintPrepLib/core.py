"""Print preparation for segmented anatomy (pure NumPy/SciPy, no Slicer dependency).

Works on a binary voxel mask (array indexed [k, j, i] like Slicer's arrays) with known
voxel spacing in mm. Every distance parameter is in millimetres.

Pipeline
--------
1. Crop to an optional box (with a margin so cut faces stay clean), then trim exactly.
2. On the original geometry, remove small rod-shaped spikes and threads (thin material that
   disappears under a morphological opening). Thin wall patches are recognised by shape and kept.
3. Remove appendages on weak necks: chunks that separate from the main body when the model is
   opened at a given radius, if the joining material is a narrow neck (not a ring of wall) and
   removing them would not open a hole through a wall.
4. Thicken what remains: thin walls grow toward a minimum wall thickness, ramping to zero near
   protected structures, so protected regions (for example teeth sockets) are unchanged.
5. Keep the largest connected piece and fill enclosed cavities.
6. Restore protected zones exactly from the original mask.

The result reports what was removed and added so a user can review it before printing.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np
from scipy import ndimage as nd


@dataclass
class Params:
    thicken_mm: float = 0.45          # minimum outward offset applied away from protected regions
    min_wall_mm: float = 1.2          # thin walls are grown until they reach about this thickness
    max_thicken_mm: float = 1.0       # cap on the outward offset at any point
    protect_mm: float = 2.0           # bone within this distance of protected segments is untouched
    ramp_mm: float = 3.0              # offset ramps from 0 to thicken_mm over this distance
    smooth_sigma_mm: float = 0.25     # light smoothing of the offset surface
    spike_radius_mm: float = 1.25     # opening radius used to find spikes/threads
    spike_max_volume_mm3: float = 80.0
    spike_max_width_ratio: float = 3.0   # thin pieces wider than this x their thickness are walls, not spikes
    neck_radii_mm: tuple = (0.75, 1.0, 1.5)   # necks thinner than 2*r are considered weak
    neck_wall_ratio: float = 2.2      # a 'neck' wider than this x its thickness is a wall, so the piece stays
    peninsula_core_radius_mm: float = 2.0   # material thicker than 2x this counts as solid support
    peninsula_stub_mm: float = 3.0    # thin material further than this from solid support is checked
    peninsula_max_width_mm: float = 8.0     # ...and removed if it is narrower than this (a strip or rod)
    peninsula_elongation: float = 1.2       # ...and is at least this many times longer than wide
    sheet_support_radius_mm: float = 6.0    # wide thin sheets count as support (0 = off) ...
    sheet_support_fill: float = 0.6         # ... if a box this size around them is this flat-sheet-full
    peninsula_teeth_clearance_mm: float = -1.0  # peninsula search stays this far from protected segments (-1: protect + ramp)
    appendage_max_volume_mm3: float = 300.0   # larger chunks are kept even if their neck is weak
    cut_face_margin_mm: float = 1.5   # appendage candidates touching crop faces are kept
    keep_largest: bool = True
    fill_cavities: bool = True
    exclude_protected: bool = True    # never fill into the protected segments themselves
    thicken_near_protected: bool = True   # bone near protected segments may grow outward (never into them)
    socket_clearance_mm: float = 0.5  # bone this close to protected segments stays exactly as segmented
    insertion_axis: tuple | None = None   # (array axis, +1/-1): side protected parts are inserted from
                                          # (+1 = higher array index); no new bone is added in their path


@dataclass
class Result:
    mask: np.ndarray
    removed: np.ndarray
    added: np.ndarray
    report: dict = field(default_factory=dict)


def _edt(m, spacing):
    return nd.distance_transform_edt(m, sampling=spacing)


def _opening(m, r, spacing):
    inner = _edt(m, spacing) > r
    return _edt(~inner, spacing) <= r


def _geodesic(seed, domain, spacing, max_mm):
    """Approximate distance (mm) from `seed`, travelling only through `domain`."""
    step = float(np.mean(spacing))
    dist = np.full(domain.shape, np.inf, np.float32)
    reached = seed & domain
    dist[reached] = 0
    struct = nd.generate_binary_structure(3, 1)
    for k in range(1, int(np.ceil(max_mm / step)) + 1):
        grown = nd.binary_dilation(reached, struct, mask=domain)
        new = grown & ~reached
        if not new.any():
            break
        dist[new] = k * step
        reached = grown
    return dist


def _punches_hole(solid, region, min_vox=20, valid=None):
    """True if `region` sits inside a wall rather than sticking out into open space.

    Look at the thin layer of empty space directly around the region. Around something that
    sticks out (a knob, a post) that air layer is one connected envelope. Around a patch of a
    wall, the wall itself splits the air layer into two sides; removing the patch would join
    them, i.e. punch a hole through the wall.
    """
    shell = nd.binary_dilation(region, iterations=3) & ~region & ~solid
    if valid is not None:   # ignore space beyond crop faces: it is neither wall nor open air
        shell &= valid
    lab, n = nd.label(shell)
    if n < 2:
        return False
    sizes = np.bincount(lab.ravel())[1:]
    return int((sizes >= min_vox).sum()) >= 2


def _second_width(m, lab, idx, spacing):
    """Second-largest extent (mm) of each labelled piece, from its coordinate covariance."""
    k, j, i = np.nonzero(m)
    L = lab[k, j, i]
    pts = np.stack([k * spacing[0], j * spacing[1], i * spacing[2]], 1)
    n = np.bincount(L, minlength=idx[-1] + 1).astype(float)
    n[n == 0] = 1
    mean = np.stack([np.bincount(L, pts[:, a], idx[-1] + 1) for a in range(3)], 1) / n[:, None]
    d = pts - mean[L]
    cov = np.zeros((idx[-1] + 1, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            c = np.bincount(L, d[:, a] * d[:, b], idx[-1] + 1) / n
            cov[:, a, b] = cov[:, b, a] = c
    ev = np.linalg.eigvalsh(cov[idx])            # ascending
    return np.sqrt(12 * np.clip(ev[:, 1], 0, None))  # width of a uniform slab with that variance


def _first_width(m, lab, idx, spacing):
    """Largest extent (mm) of each labelled piece (length of a uniform rod with that variance)."""
    k, j, i = np.nonzero(m)
    L = lab[k, j, i]
    pts = np.stack([k * spacing[0], j * spacing[1], i * spacing[2]], 1)
    n = np.bincount(L, minlength=idx[-1] + 1).astype(float); n[n == 0] = 1
    mean = np.stack([np.bincount(L, pts[:, a], idx[-1] + 1) for a in range(3)], 1) / n[:, None]
    d = pts - mean[L]
    cov = np.zeros((idx[-1] + 1, 3, 3))
    for a in range(3):
        for b in range(a, 3):
            c = np.bincount(L, d[:, a] * d[:, b], idx[-1] + 1) / n
            cov[:, a, b] = cov[:, b, a] = c
    ev = np.linalg.eigvalsh(cov[idx])
    return np.sqrt(12 * np.clip(ev[:, 2], 0, None))


def _bbox(mask, pad):
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, mask.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def prepare(mask, spacing, protect=None, crop_box=None, params: Params | None = None, log=print, debug=None) -> Result:
    """Make a segmentation mask printable.

    mask      : bool array [k, j, i]
    spacing   : (sk, sj, si) voxel size in mm, same axis order as the array
    protect   : optional bool array of protected structures (e.g. teeth)
    crop_box  : optional ((k0, k1), (j0, j1), (i0, i1)) voxel index box to keep (end exclusive)
    """
    p = params or Params()
    spacing = tuple(float(s) for s in spacing)
    vox = float(np.prod(spacing))
    orig_full = np.asarray(mask, bool)
    prot_full = np.zeros_like(orig_full) if protect is None else np.asarray(protect, bool)
    report = {'params': asdict(p), 'voxel_mm3': vox}

    # --- work inside the bounding box of the data (saves a lot of memory)
    margin_vox = int(np.ceil((p.thicken_mm + p.ramp_mm + p.protect_mm + 3) / min(spacing)))
    region = orig_full | prot_full
    if crop_box is not None:
        cb = np.zeros_like(region)
        cb[tuple(slice(max(a, 0), b) for a, b in crop_box)] = True
        region &= cb
    sl = _bbox(region, margin_vox)
    if sl is None:
        raise ValueError('The segment is empty (or empty inside the crop box).')
    orig = orig_full[sl].copy()
    prot = prot_full[sl]

    keep_box = np.ones(orig.shape, bool)
    near_cut = np.zeros(orig.shape, bool)
    if crop_box is not None:
        box = [(a - s.start, b - s.start) for (a, b), s in zip(crop_box, sl)]
        keep_box[:] = False
        keep_box[tuple(slice(max(a, 0), max(b, 0)) for a, b in box)] = True
        # processing box: crop box grown by a margin so the cut faces come out flat
        m = [int(np.ceil(1.5 / s)) for s in spacing]
        proc_box = np.zeros(orig.shape, bool)
        proc_box[tuple(slice(max(a - mm, 0), max(b + mm, 0)) for (a, b), mm in zip(box, m))] = True
        near_cut = keep_box & (_edt(keep_box, spacing) <= p.cut_face_margin_mm)
        # only faces that actually cut through the segment matter
        work = orig & proc_box
    else:
        work = orig.copy()

    report['input_mm3'] = round(float(orig[keep_box].sum() * vox), 1)

    # --- signed distance (negative inside) and offset field
    hv = 0.5 * float(np.mean(spacing))   # the surface lies half a voxel from voxel centres

    def signed_distance(m):
        ins = _edt(m, spacing).astype(np.float32)
        return np.where(m, -(ins - hv), _edt(~m, spacing) - hv).astype(np.float32), ins

    def smooth(a):
        return nd.gaussian_filter(a, [p.smooth_sigma_mm / s for s in spacing]) if p.smooth_sigma_mm > 0 else a

    dP = None
    if prot.any():
        dP = _edt(~prot, spacing).astype(np.float32)
        ramp = np.clip((dP - p.protect_mm) / max(p.ramp_mm, 1e-6), 0, 1).astype(np.float32)
        protected_zone = dP <= p.protect_mm
    else:
        ramp = np.ones(work.shape, np.float32)
        protected_zone = np.zeros(work.shape, bool)

    # ---- stage 1: find what to remove, on the original geometry with a light uniform offset
    sdf, _ = signed_distance(work)
    # (detection deliberately uses the slightly thinner voxel-centre geometry, so weak necks show up)
    body = (smooth(sdf) < ramp * p.thicken_mm - hv) | (work & protected_zone)
    del sdf

    n_spikes = 0
    if p.spike_radius_mm > 0 and p.spike_max_volume_mm3 > 0:
        thin = body & ~_opening(body, p.spike_radius_mm, spacing)
        lab, n = nd.label(thin)
        if n:
            idx = np.arange(1, n + 1)
            vols = nd.sum(thin, lab, idx) * vox
            near = nd.maximum(protected_zone, lab, idx) if prot.any() else np.zeros(n, bool)
            # shape of each piece: thickness vs. its second-largest extent (rod/thread vs. wall patch)
            thick = 2 * nd.maximum(_edt(body, spacing), lab, idx)
            widths = _second_width(thin, lab, idx, spacing)
            rodlike = widths <= p.spike_max_width_ratio * np.maximum(thick, min(spacing))
            kill = np.zeros(n + 1, bool)
            kill[1:] = (vols < p.spike_max_volume_mm3) & ~near.astype(bool) & rodlike
            if debug is not None: debug['spikes'] = (kill[lab], sl)
            body &= ~kill[lab]
            n_spikes = int(kill.sum())
            report['thin_wall_patches_kept'] = int(((vols < p.spike_max_volume_mm3) & ~rodlike).sum())
    report['spikes_removed'] = n_spikes
    log(f'removed {n_spikes} spike/thread pieces')

    appendages = []
    analysis = body | prot
    for r in sorted(p.neck_radii_mm):
        op = _opening(analysis, r, spacing)
        lab, n = nd.label(op)
        if n < 2:
            continue
        idx = np.arange(1, n + 1)
        sizes = nd.sum(op, lab, idx) * vox
        main = int(np.argmax(sizes)) + 1
        touches_cut = nd.maximum(near_cut, lab, idx).astype(bool)
        touches_prot = nd.maximum(protected_zone, lab, idx).astype(bool) if prot.any() else np.zeros(n, bool)
        sel = np.zeros(n + 1, bool)
        objs = nd.find_objects(lab)
        grow = [int(np.ceil((r + 2.0) / s)) for s in spacing]
        for i in range(n):
            if i + 1 == main or sizes[i] > p.appendage_max_volume_mm3 or touches_cut[i] or touches_prot[i]:
                continue
            # local window around the candidate
            w = tuple(slice(max(o.start - g, 0), o.stop + g) for o, g in zip(objs[i], grow))
            core = lab[w] == i + 1
            reg = (_edt(~core, spacing) <= r + 0.5 * max(spacing)) & body[w] & ~protected_zone[w]
            # the material joining the candidate to the rest: a narrow neck (rod-like) means a real
            # appendage; a wide, flat ring of wall means a thicker patch inside a wall -> keep it
            dc = _edt(~core, spacing)
            # skip the core's own surface skin (opening rounds it off), look just beyond it
            conn = analysis[w] & ~op[w] & (dc > 2 * max(spacing)) & (dc <= r + 1.0)
            wall_like = False
            if conn.sum() > 10:
                cl = conn.astype(np.int32)
                cw = _second_width(conn, cl, np.array([1]), spacing)[0]
                ct = 2 * float(_edt(analysis[w], spacing)[conn].max())
                wall_like = cw > p.neck_wall_ratio * max(ct, min(spacing))
                if debug is not None: debug.setdefault("conn", []).append((round(float(sizes[i]),1), round(float(cw),2), round(ct,2), wall_like, [round((objs[i][a].start+objs[i][a].stop)/2*spacing[a]+sl[a].start*spacing[a],1) for a in range(3)]))
            if wall_like or _punches_hole(body[w], reg, valid=keep_box[w]):
                report.setdefault('wall_patches_kept', 0)
                report['wall_patches_kept'] += 1
                continue
            sel[i + 1] = True
            appendages.append({'neck_under_mm': round(2 * r, 2), 'core_mm3': round(float(sizes[i]), 1)})
        if sel.any():
            region_r = (_edt(~sel[lab], spacing) <= r + 0.5 * max(spacing)) & body & ~protected_zone
            if debug is not None: debug.setdefault('append', []).append((region_r.copy(), sl))
            body &= ~region_r
            analysis = body | prot
    report['appendages_removed'] = appendages
    log(f'removed {len(appendages)} appendages on weak necks')

    # --- peninsulas: long, narrow thin members that reach far from solid support
    peninsulas = []
    if p.peninsula_stub_mm > 0:
        core = _opening(body, p.peninsula_core_radius_mm, spacing)
        thin = body & ~core
        support = core
        if p.sheet_support_radius_mm > 0 and thin.any():
            # wide thin sheets also count as support: around a point on a sheet, a disc of radius R
            # is mostly filled; around a point on a narrow strip it is not
            R = p.sheet_support_radius_mm
            size = [2 * int(round(R / s)) + 1 for s in spacing]
            frac = nd.uniform_filter(thin.astype(np.float32), size=size)          # filled fraction of the box
            half = nd.maximum_filter(np.where(thin, _edt(body, spacing), 0).astype(np.float32), size=3)
            t_loc = np.maximum(2 * half, min(spacing))
            box_side = np.array(size) * np.array(spacing)
            # a flat sheet through the box fills about (side^2 * t) / side^3 = t / side
            sheetness = frac * float(np.mean(box_side)) / t_loc
            support = core | (thin & (sheetness >= p.sheet_support_fill))
            del frac, half, t_loc, sheetness
        reach = p.peninsula_stub_mm + p.peninsula_max_width_mm * 4
        dist = _geodesic(support, body, spacing, reach)
        # stay out of the whole teeth zone, including the ramp where thickening fades in
        clear = p.peninsula_teeth_clearance_mm if p.peninsula_teeth_clearance_mm >= 0 else p.protect_mm + p.ramp_mm
        near_prot = (dP <= clear) if prot.any() else protected_zone
        far = thin & (dist > p.peninsula_stub_mm) & ~near_prot
        if debug is not None: debug['pen_support'] = (support.copy(), sl); debug['pen_dist'] = (dist.copy(), sl)
        lab, n = nd.label(far)
        if n:
            idx = np.arange(1, n + 1)
            w2 = _second_width(far, lab, idx, spacing)
            w1 = _first_width(far, lab, idx, spacing)
            dfin = np.where(np.isfinite(dist), dist, reach + 1)
            # how far each piece reaches away from support (along its length, not along a wall's edge)
            outreach = nd.maximum(dfin, lab, idx) - nd.minimum(dfin, lab, idx)
            # pieces not connected to solid support at all (only joined later, if ever, by
            # thickening) have no measurable reach: judge them by their length instead
            unreached = nd.minimum(dfin, lab, idx) > reach
            if unreached.any():
                outreach = np.where(unreached, w1, outreach)
            vols = nd.sum(far, lab, idx) * vox
            kill = np.zeros(n + 1, bool)
            objs = nd.find_objects(lab)
            for i in range(n):
                # a peninsula points *away* from its support: distance grows along its length
                # (a band along the edge of a wall has a small distance range for its length)
                if (vols[i] < 0.5 or w2[i] > p.peninsula_max_width_mm
                        or w1[i] < p.peninsula_elongation * max(w2[i], min(spacing))
                        or outreach[i] < 0.6 * w1[i]):
                    continue
                g = [int(np.ceil(2.0 / s)) for s in spacing]
                w = tuple(slice(max(o.start - gg, 0), o.stop + gg) for o, gg in zip(objs[i], g))
                if _punches_hole(body[w], lab[w] == i + 1, valid=keep_box[w]):
                    continue   # it is part of a wall (a ridge or strip of wall), not a free peninsula
                kill[i + 1] = True
                peninsulas.append({'length_mm': round(float(outreach[i]) + p.peninsula_stub_mm, 1), 'width_mm': round(float(w2[i]), 1)})
            if debug is not None: debug['peninsulas'] = (kill[lab], sl)
            body &= ~kill[lab]
        del dist, core, thin, far
    report['peninsulas_trimmed'] = peninsulas
    log(f'trimmed {len(peninsulas)} long skinny peninsulas')

    # material that stage 1 deliberately took away (spikes, threads, weak-neck appendages).
    # Loose pieces are judged later, after thickening, because thickening reconnects thin wall patches.
    cut = work & ~body
    del body, analysis

    # ---- stage 2: thicken what remains, more where walls are thin
    work2 = work & ~cut
    sdf, inside = signed_distance(work2)
    r_look = max(p.min_wall_mm, p.max_thicken_mm + max(spacing))
    half = nd.maximum_filter(inside, size=[2 * int(np.ceil(r_look / s)) + 1 for s in spacing])
    del inside
    want = np.clip(p.min_wall_mm / 2 - half, p.thicken_mm, max(p.max_thicken_mm, p.thicken_mm)).astype(np.float32)
    del half
    if prot.any() and p.thicken_near_protected:
        # grow bone near teeth too (e.g. thin bone around a root), but keep the socket layer exact
        socket = dP <= p.socket_clearance_mm
        # fade growth in gently over a few mm so no step appears along the root outlines
        ramp2 = np.clip((dP - p.socket_clearance_mm) / max(p.ramp_mm, 1.0), 0, 1).astype(np.float32)
        ramp2 = nd.gaussian_filter(ramp2, [1.0 / s for s in spacing])
    else:
        socket = protected_zone
        ramp2 = ramp
    body = (smooth(sdf) < ramp2 * want) | (work2 & protected_zone)
    if prot.any() and p.thicken_near_protected:
        # keep the teeth's insertion path clear: no new bone in the teeth (+clearance) or in the
        # space they sweep through when slid in along the insertion direction
        keep_out = dP <= p.socket_clearance_mm
        if p.insertion_axis is not None:
            ax, sign = p.insertion_axis
            # extend the keep-out region toward the side the parts come in from
            sweep = keep_out if sign > 0 else np.flip(keep_out, ax)
            sweep = np.logical_or.accumulate(sweep, axis=ax)
            keep_out = sweep if sign > 0 else np.flip(sweep, ax)
        body &= ~(keep_out & ~work2)
    # thickening must not grow back into what was deliberately removed
    body &= ~(cut & ~work2) | protected_zone
    body &= ~(nd.binary_dilation(cut, iterations=1) & ~work2 & ~protected_zone)
    del sdf, want
    log(f'thickened thin walls toward {p.min_wall_mm} mm (offset {p.thicken_mm}-{p.max_thicken_mm} mm)')

    # --- connectivity, cavities, protected zones
    if p.exclude_protected:
        body &= ~prot
    body = np.where(socket, work, body)        # socket layer exactly as segmented
    body |= work & protected_zone              # never lose original bone near teeth
    body &= keep_box
    dropped = 0
    dropped_mask = np.zeros(body.shape, bool)
    if p.keep_largest:
        lab, n = nd.label(body | (prot & keep_box))
        if n > 1:
            sizes = np.bincount(lab.ravel()); sizes[0] = 0
            keep = lab == sizes.argmax()
            dropped_mask = body & ~keep
            body &= keep
            dropped = n - 1
    if p.fill_cavities:
        filled = nd.binary_fill_holes(body | prot)
        filled &= ~protected_zone          # never fill inside protected zones (e.g. socket gaps)
        body |= (filled & ~prot) if p.exclude_protected else filled
    report['floating_pieces_dropped'] = dropped

    # --- thin-wall check on the result (outside protected zones)
    thin_after = body & ~_opening(body, 0.5, spacing) & ~protected_zone & ~near_cut
    report['thinner_than_1mm_mm3'] = round(float(thin_after.sum() * vox), 1)

    out_c = body
    removed_c = orig & keep_box & ~out_c
    added_c = out_c & ~orig
    report['output_mm3'] = round(float(out_c.sum() * vox), 1)
    report['removed_mm3'] = round(float(removed_c.sum() * vox), 1)
    report['added_mm3'] = round(float(added_c.sum() * vox), 1)
    if prot.any():
        # loose fragments that were dropped are reported separately, not as changes
        changed = (out_c != (orig & keep_box)) & socket & ~dropped_mask
        report['protected_zone_changed_voxels'] = int(changed.sum())
        report['protected_zone_fragments_dropped_mm3'] = round(float((dropped_mask & protected_zone).sum() * vox), 1)

    def full(a):
        f = np.zeros(orig_full.shape, bool); f[sl] = a; return f
    return Result(full(out_c), full(removed_c), full(added_c), report)


def format_report(rep: dict) -> str:
    lines = [
        f"Input volume:   {rep['input_mm3']:.0f} mm³",
        f"Output volume:  {rep['output_mm3']:.0f} mm³  (added {rep['added_mm3']:.0f}, removed {rep['removed_mm3']:.0f})",
        f"Spikes/threads removed: {rep['spikes_removed']}",
        f"Thin wall patches kept and thickened: {rep.get('thin_wall_patches_kept', 0) + rep.get('wall_patches_kept', 0)}",
        f"Appendages on weak necks removed: {len(rep['appendages_removed'])}",
    ]
    for a in rep['appendages_removed']:
        lines.append(f"   - core {a['core_mm3']:.0f} mm³, neck thinner than {a['neck_under_mm']} mm")
    pen = rep.get('peninsulas_trimmed', [])
    lines.append(f"Long skinny peninsulas trimmed: {len(pen)}")
    for q in pen:
        lines.append(f"   - about {q['length_mm']:.0f} mm long, {q['width_mm']:.1f} mm wide")
    lines.append(f"Floating pieces dropped: {rep['floating_pieces_dropped']}")
    lines.append(f"Still thinner than 1 mm (outside protected zones): {rep['thinner_than_1mm_mm3']:.0f} mm³")
    if 'protected_zone_changed_voxels' in rep:
        lines.append(f"Socket surfaces changed (voxels touching protected segments): {rep['protected_zone_changed_voxels']} (should be 0)")
    return '\n'.join(lines)
