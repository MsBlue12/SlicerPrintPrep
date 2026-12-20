"""Print preparation for segmented anatomy (pure NumPy/SciPy, no Slicer dependency).

Works on a binary voxel mask (array indexed [k, j, i] like Slicer's arrays) with known
voxel spacing in mm. Every distance parameter is in millimetres.

Pipeline
--------
1. Crop to an optional box (with a margin so cut faces stay clean), then trim exactly.
2. Thicken thin walls by an outward offset, ramping the offset down to zero near
   protected structures, so protected regions (for example teeth sockets) are unchanged.
3. Remove small spikes and threads: thin material that disappears under a morphological
   opening and forms only a small piece.
4. Remove appendages on weak necks: chunks that separate from the main body when the
   model is opened at a given radius (neck thinner than 2 x radius) and are small.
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
    thicken_mm: float = 0.45          # outward offset applied away from protected regions
    protect_mm: float = 2.0           # bone within this distance of protected segments is untouched
    ramp_mm: float = 3.0              # offset ramps from 0 to thicken_mm over this distance
    smooth_sigma_mm: float = 0.25     # light smoothing of the offset surface
    spike_radius_mm: float = 1.25     # opening radius used to find spikes/threads
    spike_max_volume_mm3: float = 80.0
    neck_radii_mm: tuple = (0.75, 1.0, 1.5)   # necks thinner than 2*r are considered weak
    appendage_max_volume_mm3: float = 300.0   # larger chunks are kept even if their neck is weak
    cut_face_margin_mm: float = 1.5   # appendage candidates touching crop faces are kept
    keep_largest: bool = True
    fill_cavities: bool = True
    exclude_protected: bool = True    # never fill into the protected segments themselves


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


def _bbox(mask, pad):
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    lo = np.maximum(idx.min(0) - pad, 0)
    hi = np.minimum(idx.max(0) + pad + 1, mask.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def prepare(mask, spacing, protect=None, crop_box=None, params: Params | None = None, log=print) -> Result:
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
    sdf = np.where(work, -_edt(work, spacing), _edt(~work, spacing)).astype(np.float32)
    if prot.any():
        dP = _edt(~prot, spacing).astype(np.float32)
        t = np.clip((dP - p.protect_mm) / max(p.ramp_mm, 1e-6), 0, 1) * p.thicken_mm
        protected_zone = dP <= p.protect_mm
    else:
        dP = None
        t = np.full(work.shape, p.thicken_mm, np.float32)
        protected_zone = np.zeros(work.shape, bool)
    if p.smooth_sigma_mm > 0:
        sdf = nd.gaussian_filter(sdf, [p.smooth_sigma_mm / s for s in spacing])
    body = (sdf < t) | (work & protected_zone)
    log(f'thickened by up to {p.thicken_mm} mm')

    # --- spikes and threads
    n_spikes = 0
    if p.spike_radius_mm > 0 and p.spike_max_volume_mm3 > 0:
        thin = body & ~_opening(body, p.spike_radius_mm, spacing)
        lab, n = nd.label(thin)
        if n:
            idx = np.arange(1, n + 1)
            vols = nd.sum(thin, lab, idx) * vox
            near = nd.maximum(protected_zone, lab, idx) if prot.any() else np.zeros(n, bool)
            kill = np.zeros(n + 1, bool)
            kill[1:] = (vols < p.spike_max_volume_mm3) & ~near.astype(bool)
            body &= ~kill[lab]
            n_spikes = int(kill.sum())
    report['spikes_removed'] = n_spikes
    log(f'removed {n_spikes} spike/thread pieces')

    # --- appendages on weak necks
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
        for i in range(n):
            if i + 1 == main or sizes[i] > p.appendage_max_volume_mm3 or touches_cut[i] or touches_prot[i]:
                continue
            sel[i + 1] = True
            appendages.append({'neck_under_mm': round(2 * r, 2), 'core_mm3': round(float(sizes[i]), 1)})
        if sel.any():
            region_r = (_edt(~sel[lab], spacing) <= r + 0.5 * max(spacing)) & body & ~protected_zone
            body &= ~region_r
            analysis = body | prot
    report['appendages_removed'] = appendages
    log(f'removed {len(appendages)} appendages on weak necks')

    # --- connectivity, cavities, protected zones
    if p.exclude_protected:
        body &= ~prot
    body = np.where(protected_zone, work, body)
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
        changed = (out_c != (orig & keep_box)) & protected_zone & ~dropped_mask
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
        f"Appendages on weak necks removed: {len(rep['appendages_removed'])}",
    ]
    for a in rep['appendages_removed']:
        lines.append(f"   - core {a['core_mm3']:.0f} mm³, neck thinner than {a['neck_under_mm']} mm")
    lines.append(f"Floating pieces dropped: {rep['floating_pieces_dropped']}")
    lines.append(f"Still thinner than 1 mm (outside protected zones): {rep['thinner_than_1mm_mm3']:.0f} mm³")
    if 'protected_zone_changed_voxels' in rep:
        lines.append(f"Protected zone changed voxels: {rep['protected_zone_changed_voxels']} (should be 0)")
    return '\n'.join(lines)
