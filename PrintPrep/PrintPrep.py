"""PrintPrep: make segmented anatomy 3D-printable inside 3D Slicer."""
import logging
import os

import numpy as np
import qt
import ctk
import vtk
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule, ScriptedLoadableModuleWidget, ScriptedLoadableModuleLogic, ScriptedLoadableModuleTest)

from PrintPrepLib import Params, prepare, format_report


class PrintPrep(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        parent.title = "Print Prep"
        parent.categories = ["Segmentation"]
        parent.contributors = ["MsBlue12"]
        parent.helpText = (
            "Turn a segment (for example bone from a CT or CBCT scan) into a model that prints reliably: "
            "thicken thin walls, remove spikes, threads and appendages hanging on weak necks, drop floating "
            "pieces, and crop with an ROI for a flat print base. Segments you mark as protected (for example "
            "teeth) and the bone right around them are left exactly as segmented. Results are added as new "
            "segments so you can review what was removed (red) and added (green) before exporting.")
        parent.acknowledgementText = "Free and open source (Apache 2.0)."


# --------------------------------------------------------------------------- widget
class PrintPrepWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = PrintPrepLogic()

        # ---- inputs
        box = ctk.ctkCollapsibleButton(); box.text = "Inputs"; self.layout.addWidget(box)
        form = qt.QFormLayout(box)

        self.volumeSelector = slicer.qMRMLNodeComboBox()
        self.volumeSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self.volumeSelector.noneEnabled = False; self.volumeSelector.addEnabled = False; self.volumeSelector.removeEnabled = False
        self.volumeSelector.setMRMLScene(slicer.mrmlScene)
        self.volumeSelector.toolTip = "The scan the segmentation was made from (defines the voxel grid)."
        form.addRow("Scan volume:", self.volumeSelector)

        self.segmentSelector = slicer.qMRMLSegmentSelectorWidget()
        self.segmentSelector.setMRMLScene(slicer.mrmlScene)
        self.segmentSelector.toolTip = "The segment to make printable (for example the maxilla)."
        form.addRow("Segment to prepare:", self.segmentSelector)

        self.protectSelector = slicer.qMRMLSegmentSelectorWidget()
        self.protectSelector.setMRMLScene(slicer.mrmlScene)
        self.protectSelector.multiSelection = True
        self.protectSelector.segmentationNodeSelectorVisible = False
        self.protectSelector.toolTip = ("Segments to protect (for example teeth). Bone within the protect distance "
                                        "of these stays exactly as segmented, so parts still fit together.")
        form.addRow("Protect segments:", self.protectSelector)
        self.segmentSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.protectSelector.setCurrentNode)

        self.roiSelector = slicer.qMRMLNodeComboBox()
        self.roiSelector.nodeTypes = ["vtkMRMLMarkupsROINode"]
        self.roiSelector.noneEnabled = True; self.roiSelector.addEnabled = True; self.roiSelector.removeEnabled = True
        self.roiSelector.setMRMLScene(slicer.mrmlScene)
        self.roiSelector.toolTip = "Optional box to crop to. Its faces become flat cuts, handy as a print base."
        form.addRow("Crop ROI (optional):", self.roiSelector)

        # ---- parameters
        pbox = ctk.ctkCollapsibleButton(); pbox.text = "Settings"; self.layout.addWidget(pbox)
        pform = qt.QFormLayout(pbox)
        d = Params()

        def spin(val, lo, hi, step, suffix, tip):
            s = qt.QDoubleSpinBox(); s.setRange(lo, hi); s.setSingleStep(step); s.setDecimals(2)
            s.setValue(val); s.setSuffix(suffix); s.toolTip = tip; return s

        self.thicken = spin(d.thicken_mm, 0, 3, 0.05, " mm", "Outward offset for thin walls. 0.4-0.5 mm suits FDM with a 0.4 mm nozzle.")
        self.protectDist = spin(d.protect_mm, 0, 10, 0.5, " mm", "Bone within this distance of protected segments is not changed at all.")
        self.neck = spin(2 * max(d.neck_radii_mm), 0, 6, 0.5, " mm", "Appendages attached by a neck thinner than this are removed.")
        self.appendageMax = spin(d.appendage_max_volume_mm3, 0, 5000, 50, " mm³", "Bigger chunks are kept even on weak necks (reported instead).")
        self.spikeMax = spin(d.spike_max_volume_mm3, 0, 1000, 10, " mm³", "Thin spikes/threads smaller than this are removed.")
        self.keepLargest = qt.QCheckBox(); self.keepLargest.checked = True
        self.fillCavities = qt.QCheckBox(); self.fillCavities.checked = True
        pform.addRow("Thicken thin walls by:", self.thicken)
        pform.addRow("Protect distance:", self.protectDist)
        pform.addRow("Remove appendages with necks under:", self.neck)
        pform.addRow("…unless bigger than:", self.appendageMax)
        pform.addRow("Remove spikes smaller than:", self.spikeMax)
        pform.addRow("Keep only the largest piece:", self.keepLargest)
        pform.addRow("Fill enclosed cavities:", self.fillCavities)

        # ---- run + report
        self.runButton = qt.QPushButton("Prepare for printing")
        self.runButton.toolTip = "Adds '<segment> printable', '<segment> removed' (red) and '<segment> added' (green)."
        self.layout.addWidget(self.runButton)
        self.runButton.connect("clicked(bool)", self.onRun)

        self.reportBox = qt.QPlainTextEdit(); self.reportBox.readOnly = True
        self.reportBox.setMinimumHeight(170)
        self.layout.addWidget(self.reportBox)
        self.layout.addStretch(1)

    def params(self):
        neck_r = self.neck.value / 2.0
        radii = tuple(r for r in (0.75, 1.0, 1.5, 2.0, 2.5, 3.0) if r <= neck_r + 1e-6)
        return Params(thicken_mm=self.thicken.value, protect_mm=self.protectDist.value,
                      neck_radii_mm=radii, appendage_max_volume_mm3=self.appendageMax.value,
                      spike_max_volume_mm3=self.spikeMax.value, keep_largest=self.keepLargest.checked,
                      fill_cavities=self.fillCavities.checked)

    def onRun(self):
        seg = self.segmentSelector.currentNode()
        segId = self.segmentSelector.currentSegmentID()
        vol = self.volumeSelector.currentNode()
        if not (seg and segId and vol):
            slicer.util.errorDisplay("Choose a scan volume, a segmentation and a segment first."); return
        protectIds = [s for s in self.protectSelector.selectedSegmentIDs() if s != segId]
        with slicer.util.tryWithErrorDisplay("Print prep failed.", waitCursor=True):
            self.reportBox.setPlainText("Working… (this can take a minute or two on a full skull)")
            slicer.app.processEvents()
            report = self.logic.run(seg, segId, vol, protectIds, self.roiSelector.currentNode(), self.params())
            self.reportBox.setPlainText(report)


# --------------------------------------------------------------------------- logic
class PrintPrepLogic(ScriptedLoadableModuleLogic):

    @staticmethod
    def roi_to_box(roiNode, volumeNode, shape):
        """Axis-aligned voxel box covering an ROI (exact when the ROI is aligned with the scan)."""
        b = [0.0] * 6
        roiNode.GetRASBounds(b)
        m = vtk.vtkMatrix4x4(); volumeNode.GetRASToIJKMatrix(m)
        ijk = []
        for x in (b[0], b[1]):
            for y in (b[2], b[3]):
                for z in (b[4], b[5]):
                    ijk.append(m.MultiplyPoint([x, y, z, 1])[:3])
        ijk = np.array(ijk)
        lo = np.floor(ijk.min(0) + 0.5).astype(int); hi = np.floor(ijk.max(0) + 0.5).astype(int) + 1
        nk, nj, ni = shape
        i0, j0, k0 = np.maximum(lo, 0); i1, j1, k1 = np.minimum(hi, [ni, nj, nk])
        return ((k0, k1), (j0, j1), (i0, i1))

    def run(self, segNode, segId, volumeNode, protectIds=(), roiNode=None, params=None, log=None):
        log = log or logging.info
        S = segNode.GetSegmentation()
        name = S.GetSegment(segId).GetName()
        mask = slicer.util.arrayFromSegmentBinaryLabelmap(segNode, segId, volumeNode) > 0
        protect = None
        for pid in protectIds:
            a = slicer.util.arrayFromSegmentBinaryLabelmap(segNode, pid, volumeNode) > 0
            protect = a if protect is None else (protect | a)
        sp = volumeNode.GetSpacing()               # (i, j, k)
        spacing = (sp[2], sp[1], sp[0])           # array order (k, j, i)
        box = self.roi_to_box(roiNode, volumeNode, mask.shape) if roiNode else None
        if params is None:
            params = Params()
        if protect is not None and params.insertion_axis is None:
            # protected parts (teeth) are assumed to slide in from below (inferior side)
            m = vtk.vtkMatrix4x4(); volumeNode.GetIJKToRASMatrix(m)
            s_comp = [m.GetElement(2, c) for c in range(3)]          # S component of the i, j, k axes
            c = int(np.argmax(np.abs(s_comp)))
            params.insertion_axis = (2 - c, -1 if s_comp[c] > 0 else 1)

        res = prepare(mask, spacing, protect=protect, crop_box=box, params=params, log=log)

        for suffix, arr, color in ((" printable", res.mask, S.GetSegment(segId).GetColor()),
                                   (" removed", res.removed, (0.86, 0.16, 0.16)),
                                   (" added", res.added, (0.2, 0.75, 0.3))):
            newName = name + suffix
            old = S.GetSegmentIdBySegmentName(newName)
            if old:
                S.RemoveSegment(old)
            nid = S.AddEmptySegment(newName, newName, color)
            slicer.util.updateSegmentBinaryLabelmapFromArray(arr.astype(np.uint8), segNode, nid, volumeNode)
        dn = segNode.GetDisplayNode()
        if dn:
            dn.SetSegmentVisibility(segId, False)
        segNode.CreateClosedSurfaceRepresentation()
        return format_report(res.report)


# --------------------------------------------------------------------------- self test
class PrintPrepTest(ScriptedLoadableModuleTest):
    def runTest(self):
        slicer.mrmlScene.Clear()
        self.test_synthetic()

    def test_synthetic(self):
        self.delayDisplay("Building a synthetic plate with a knob on a thin neck")
        h = 0.25
        k, j, i = np.indices((60, 120, 120))
        z, y, x = k * h, j * h, i * h
        plate = (z > 3) & (z < 7) & (y > 3) & (y < 27) & (x > 3) & (x < 27)
        neck = ((x - 15) ** 2 + (y - 15) ** 2 < 0.35 ** 2) & (z >= 7) & (z < 10)
        knob = (x - 15) ** 2 + (y - 15) ** 2 + (z - 12) ** 2 < 2.2 ** 2
        vol = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "synthetic")
        vol.SetSpacing(h, h, h)
        slicer.util.updateVolumeFromArray(vol, (plate | neck | knob).astype(np.int16) * 1000)
        seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        seg.SetReferenceImageGeometryParameterFromVolumeNode(vol)
        sid = seg.GetSegmentation().AddEmptySegment("bone", "bone")
        slicer.util.updateSegmentBinaryLabelmapFromArray((plate | neck | knob).astype(np.uint8), seg, sid, vol)
        report = PrintPrepLogic().run(seg, sid, vol, params=Params(thicken_mm=0.0))
        self.assertIn("Appendages on weak necks removed: 1", report)
        self.delayDisplay("Test passed")
