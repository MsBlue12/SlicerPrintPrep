# SlicerPrintPrep

**Free, open-source print preparation for medical scans in [3D Slicer](https://www.slicer.org).**

Segmentations of CT and CBCT scans make beautiful 3D models but often terrible prints: paper-thin sinus walls,
threads of bone hanging by a voxel, floating specks, and appendages attached by necks that snap the moment you pull
supports off. SlicerPrintPrep turns a segment into a model that survives FDM printing, while leaving the regions you
choose (for example the bone around teeth, so the teeth still fit their sockets) exactly as segmented.

![Synthetic example: before and after](docs/images/synthetic_demo.png)

*Synthetic test part: the thin wall is thickened (not cut out), the knob on a 0.7 mm neck, the thread and the speck are removed,
and the protected cylinder (orange) and the material around it are untouched.*

## What it does

| Step | What happens | Main setting |
|---|---|---|
| Crop | Optional ROI box; its faces become flat cuts, useful as a print base | Crop ROI |
| Spikes and threads | Small, rod-shaped pieces thinner than ~2.5 mm are removed. Thin *wall* patches are never cut out | Remove spikes smaller than |
| Weak necks | Chunks hanging on a narrow, rod-like neck are removed if small. A thicker patch joined by wall all around is kept | Necks under (default 3 mm), unless bigger than |
| Peninsulas | Long, narrow thin members that reach far from solid bone (with a free end, not part of a wall) are trimmed back to a short stub. Teeth zones are left alone | Peninsula settings in `Params` |
| Thicken | Thin walls grow until they reach a minimum wall (default 1.2 mm), at least 0.45 mm, at most 1 mm per side; growth ramps to zero near protected segments | Thicken by |
| Clean up | Keep the largest piece, fill enclosed cavities | checkboxes |
| Protect | Nothing is removed near protected segments. Bone there may still be thickened outward, but the layer touching them (0.5 mm) stays exactly as segmented and no bone is added in the path they slide in along (from below), so teeth still fit | Protect distance (default 2 mm) |

Results are added as three new segments so you can review before exporting:

* **`<segment> printable`**: the result to export as STL or 3MF
* **`<segment> removed`** (red): everything taken away
* **`<segment> added`** (green): material added by thickening

A short report lists volumes, every appendage removed (with its neck size), and how much material is still thinner
than 1 mm.

## Install (from source, while the extension is new)

1. Download this repository (green **Code** button → Download ZIP) and unzip it.
2. In Slicer: **Edit → Application Settings → Modules → Additional module paths**, add the `PrintPrep` folder, restart.
3. Find **Print Prep** under **Modules → Segmentation**.

Requires Slicer 5.6 or newer. Uses only NumPy and SciPy, which ship with Slicer.

## Typical workflow (jaw from a CBCT)

1. Segment the scan, for example with the DentalSegmentator extension.
2. Open **Print Prep**. Choose the scan, the segment (e.g. *Maxilla & Upper Skull*) and protected segments
   (e.g. *Upper Teeth*).
3. Optionally add an ROI to cut off the back of the skull and make a flat top.
4. Click **Prepare for printing**, review the red and green segments, adjust, run again.
5. Export `… printable` (and the teeth) from the Segmentations module as STL or 3MF.

## Privacy: never commit scans

Medical images carry personal information (DICOM headers include names and birth dates), and models made from a
scan can identify a person. This repository blocks image and model files in `.gitignore`, a pre-commit hook
(`pip install pre-commit && pre-commit install`) and a CI check. Use Slicer's sample data or public datasets for
examples and tests.

## Development

The algorithms live in `PrintPrep/PrintPrepLib/core.py` and have no Slicer dependency:

```bash
pip install numpy scipy pytest
python -m pytest tests
```

The Slicer module (`PrintPrep/PrintPrep.py`) also has a built-in self test (Reload and Test in developer mode).

## Status and roadmap

Early version. Planned:

* wall-thickness heat map before running
* per-piece undo (keep a removed appendage with one click)
* socket clearance for parts printed separately (e.g. 0.15 to 0.2 mm around teeth)
* automatic tooth separation and numbering from CBCT

## Disclaimer

For education, research and hobby printing. Not a medical device and not for diagnosis, treatment planning or
anything used on a patient.

## License

[Apache 2.0](LICENSE)
