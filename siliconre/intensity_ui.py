"""Native intensity inspection dialog, with original-coordinate candidate evidence."""
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QGridLayout,
    QLabel,QSpinBox,QDoubleSpinBox,QCheckBox,QComboBox,QPushButton,QSlider,QMessageBox,
    QInputDialog,QWidget)
from intensity import metadata, read_native_roi, statistics, histogram, profile, window
import analysis_store as research


class IntensityDialog(QDialog):
    def __init__(self, parent, path, layer, roi):
        super().__init__(parent)
        self.owner=parent; self.path=path; self.layer=layer
        self.info=metadata(path); self.a=None; self.roi=None; self.settings=None
        self.setWindowTitle("Native intensity analysis — " + layer)
        self.resize(1100, 770)
        layout=QVBoxLayout(self)
        layout.addWidget(QLabel(f'{self.info["bits"]}-bit | {self.info["measurement"]} | '
                                'Original pixels; preview only. Contrast is not proof of doping.'))
        panel=QHBoxLayout();layout.addLayout(panel)
        controls=QWidget();form=QFormLayout(controls);panel.addWidget(controls)
        self.coords=[]
        for name, value, maximum in zip(("X","Y","Width","Height"),roi,
                 (self.info["width"]-1,self.info["height"]-1,min(1536,self.info["width"]),min(1536,self.info["height"]))):
            spin=QSpinBox();spin.setRange(1 if name in ("Width","Height") else 0,maximum)
            spin.setValue(value);form.addRow(name,spin);self.coords.append(spin)
        load=QPushButton("Read native ROI");load.clicked.connect(self.load_roi);form.addRow(load)
        maxval=2**self.info["bits"]-1
        self.black=QSpinBox();self.black.setRange(0,maxval)
        self.white=QSpinBox();self.white.setRange(0,maxval);self.white.setValue(maxval)
        for label, spin in (("Black point",self.black),("White point",self.white)):
            row=QHBoxLayout();slider=QSlider(Qt.Orientation.Horizontal);slider.setRange(0,maxval)
            slider.setValue(spin.value());slider.valueChanged.connect(spin.setValue)
            spin.valueChanged.connect(slider.setValue);row.addWidget(slider);row.addWidget(spin)
            form.addRow(label,row)
        self.gamma=QDoubleSpinBox(); self.gamma.setRange(.05,10);self.gamma.setSingleStep(.1);self.gamma.setValue(1)
        form.addRow("Gamma (>1 brightens)",self.gamma)
        self.clip=QDoubleSpinBox();self.clip.setRange(0,40);self.clip.setSingleStep(.5)
        form.addRow("CLAHE clip (0=off)",self.clip)
        self.color=QCheckBox("False color");form.addRow(self.color)
        auto=QPushButton("Auto stretch (1–99%)");auto.clicked.connect(self.auto_window);form.addRow(auto)
        apply=QPushButton("Apply fixed window to main layer");apply.clicked.connect(self.apply_to_viewer);form.addRow(apply)
        default=QPushButton("Restore main layer display");default.clicked.connect(self.restore_viewer);form.addRow(default)
        reset=QPushButton("Reset window");reset.clicked.connect(self.reset);form.addRow(reset)
        self.axis=QComboBox();self.axis.addItems(["Horizontal center","Vertical center"])
        form.addRow("Native profile",self.axis)
        self.structure=QComboBox();self.structure.addItems(["well","active","gate","contrast"])
        form.addRow("Candidate type",self.structure)
        save=QPushButton("Save ROI polygon as candidate");save.clicked.connect(self.save_candidate);form.addRow(save)
        self.result=QLabel();self.result.setWordWrap(True);form.addRow(self.result)
        self.preview=QLabel();self.preview.setMinimumSize(420,420);self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        panel.addWidget(self.preview,1)
        self.plots=QLabel();self.plots.setAlignment(Qt.AlignmentFlag.AlignCenter);layout.addWidget(self.plots)
        self.timer=QTimer(self);self.timer.setSingleShot(True);self.timer.setInterval(100);self.timer.timeout.connect(self.render)
        for obj in (self.black,self.white,self.gamma,self.clip):
            obj.valueChanged.connect(self.schedule)
        self.color.toggled.connect(self.schedule);self.axis.currentIndexChanged.connect(self.schedule)
        self.load_roi()

    def schedule(self, *_):
        self.timer.start()

    def load_roi(self):
        try:
            roi=tuple(s.value() for s in self.coords)
            a,_=read_native_roi(self.path,roi)
            self.a,self.roi=a,roi;self.stats=statistics(a)
            self.auto_window()
            self.render()
        except (ValueError,OSError) as exc:
            self.result.setText(str(exc))

    def auto_window(self):
        if self.a is None: return
        lo=int(np.floor(self.stats["percentiles"]["1"]))
        hi=int(np.ceil(self.stats["percentiles"]["99"]))
        if lo==hi:
            if hi < self.white.maximum(): hi+=1
            else: lo-=1
        self.black.setValue(lo);self.white.setValue(hi);self.schedule()

    def reset(self):
        self.black.setValue(0);self.white.setValue(self.white.maximum())
        self.gamma.setValue(1);self.clip.setValue(0);self.color.setChecked(False)

    @staticmethod
    def pixmap(a):
        a=np.ascontiguousarray(a)
        h,w=a.shape[:2]
        fmt=QImage.Format.Format_Grayscale8 if a.ndim==2 else QImage.Format.Format_RGB888
        return QPixmap.fromImage(QImage(a.data,w,h,a.strides[0],fmt).copy())

    def render(self):
        if self.a is None: return
        try:
            display,self.settings=window(self.a,self.black.value(),self.white.value(),self.gamma.value(),
                                         False,self.clip.value(),self.color.isChecked())
            self.preview.setPixmap(self.pixmap(display).scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
            s=self.stats; self.result.setText(f"ROI {self.roi} | min {s['minimum']} | max {s['maximum']}\n"
                f"Mean {s['mean']:.3f} | σ {s['std']:.3f}\n"
                f"Clipped below/above: {self.settings['clipped_low']} / {self.settings['clipped_high']}")
            self.draw_plots()
        except ValueError as exc:
            self.settings=None;self.result.setText(str(exc))

    def draw_plots(self):
        import cv2
        a=self.a;h,w=a.shape
        start,end=((0,h//2),(w-1,h//2)) if self.axis.currentIndex()==0 else ((w//2,0),(w//2,h-1))
        p=np.asarray(profile(a,start,end)["values"],dtype=float)
        # Native histogram tightly spans observed values, not the current display.
        counts,_=np.histogram(a,bins=256,range=(float(a.min()),max(float(a.min())+1,float(a.max()))))
        canvas=np.full((150,920,3),245,np.uint8)
        for i,v in enumerate(counts):
            x=35+round(i*390/255); y=120-round(82*v/max(1,counts.max()))
            cv2.line(canvas,(x,120),(x,y),(55,100,170),1)
        xx=np.rint(np.linspace(495,900,len(p))).astype(np.int32)
        yy=np.rint(120-82*(p-p.min())/max(1,p.max()-p.min())).astype(np.int32)
        cv2.polylines(canvas,[np.column_stack((xx,yy))],False,(160,65,45),1)
        for caption,x in [("Native histogram",35),("Native centerline profile",495)]:
            cv2.putText(canvas,caption,(x,23),cv2.FONT_HERSHEY_SIMPLEX,.56,(25,25,25),1,cv2.LINE_AA)
        for caption,x in [(str(int(a.min())),35),(str(int(a.max())),380),
                          (f"min {int(p.min())} / max {int(p.max())}",495)]:
            cv2.putText(canvas,caption,(x,141),cv2.FONT_HERSHEY_SIMPLEX,.43,(25,25,25),1,cv2.LINE_AA)
        self.plots.setPixmap(self.pixmap(canvas))

    def apply_to_viewer(self):
        if tuple(s.value() for s in self.coords)!=self.roi:
            QMessageBox.warning(self,"Load ROI first","Read the edited coordinates before applying.")
            return
        self.render()
        if self.settings is None: return
        if self.clip.value():
            QMessageBox.information(self,"CLAHE preview only",
                "CLAHE is local to this ROI. Main layer receives global window/gamma/false color only.")
        settings={key:self.settings[key] for key in ("black","white","gamma","false_color")}
        self.owner.viewer.pix.set_intensity_display(settings)
        self.owner.statusBar().showMessage(f"Fixed intensity window: {settings['black']}–{settings['white']}")
        self.accept()

    def restore_viewer(self):
        self.owner.viewer.pix.set_intensity_display()
        self.accept()

    def save_candidate(self):
        if self.a is None or self.settings is None: return
        if tuple(s.value() for s in self.coords)!=self.roi:
            QMessageBox.warning(self,"Load ROI first","Read the edited coordinates before saving.")
            return
        self.render()
        if self.settings is None: return
        x,y,w,h=self.roi
        if min(w,h)<2:
            QMessageBox.warning(self,"Candidate region","Choose a region at least 2 by 2 pixels.")
            return
        note,ok=QInputDialog.getText(self,"Candidate note","Observation (optional):")
        if not ok:return
        try:
            kind=self.structure.currentText()
            with self.owner.db() as db:
                research.save_evidence(db,"region",[dict(layer=self.layer,
                    points=[[x,y],[x+w-1,y],[x+w-1,y+h-1],[x,y+h-1]])],
                    label=kind+" candidate",note=note,actor="GUI",
                    provenance=dict(method="native_intensity_review",structure=kind,
                                    display_settings=self.settings,source_bits=self.info["bits"]))
            self.owner.research.refresh()
            QMessageBox.information(self,"Candidate saved","Review in the Research evidence dock.")
        except (ValueError,OSError) as exc:
            QMessageBox.warning(self,"Candidate not saved",str(exc))
