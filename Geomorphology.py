# -*- coding: utf-8 -*-
# GeoProfile Pro - FINAL - Logo + Scrollable Dock + Statistics in Separate Window
# Qt6 Compatible - Version 0.3
import os
from qgis.PyQt.QtWidgets import (QAction, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
                                 QComboBox, QMessageBox, QSpinBox, QDoubleSpinBox,
                                 QListWidget, QListWidgetItem, QDockWidget, QWidget, QColorDialog,
                                 QFileDialog, QTextEdit, QScrollArea)
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor, QIcon
from qgis.core import QgsProject, QgsMapLayerType, QgsVectorLayer, QgsFeature, QgsGeometry, QgsPointXY, QgsWkbTypes, QgsMessageLog, Qgis
from qgis.gui import QgsMapTool, QgsRubberBand
import matplotlib.pyplot as plt
import numpy as np
import math

class EasyDrawTool(QgsMapTool):
    def __init__(self, canvas, on_add, on_finish, on_cancel):
        super().__init__(canvas)
        self.on_add = on_add
        self.on_finish = on_finish
        self.on_cancel = on_cancel
        self.rubber = QgsRubberBand(canvas, QgsWkbTypes.GeometryType.LineGeometry)
        self.rubber.setColor(QColor(255, 0, 0))
        self.rubber.setWidth(3)
        self.points = []
    def canvasPressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            pt = self.toMapCoordinates(e.pos())
            self.points.append(pt)
            self.rubber.addPoint(pt)
            self.on_add(pt)
        elif e.button() == Qt.MouseButton.RightButton:
            self.on_finish()
    def canvasDoubleClickEvent(self, e):
        self.on_finish()
    def canvasMoveEvent(self, e):
        if len(self.points) > 0:
            pt = self.toMapCoordinates(e.pos())
            self.rubber.reset(QgsWkbTypes.GeometryType.LineGeometry)
            for p in self.points:
                self.rubber.addPoint(p)
            self.rubber.addPoint(pt)
    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self.on_cancel()
    def deactivate(self):
        self.rubber.reset()
        super().deactivate()

class Geomorphology:
    def __init__(self, iface):
        self.iface = iface
        self.action = None
        self.dock = None
        self.lines = []
        self.current_points = []
        self.draw_tool = None
        self.bg_color = "white"
        self.section_ids = ["A-A'", "B-B'", "C-C'", "D-D'", "E-E'", "F-F'", "G-G'", "H-H'", "I-I'", "J-J'"]
        self.fig_window = None
        self.stats_window = None
        self.last_stats_text = ""

    def initGui(self):
        icon_path = os.path.join(os.path.dirname(__file__), "icon.png")
        if os.path.exists(icon_path):
            self.action = QAction(QIcon(icon_path), "GeoProfile Pro", self.iface.mainWindow())
        else:
            self.action = QAction("GeoProfile Pro", self.iface.mainWindow())
        self.action.triggered.connect(self.run)
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu("GeoProfile Pro", self.action)

    def unload(self):
        if self.dock:
            self.iface.removeDockWidget(self.dock)
        if self.stats_window:
            try:
                self.stats_window.close()
            except Exception as e:
                QgsMessageLog.logMessage(f"Error closing stats window: {e}", "GeoProfile Pro", Qgis.MessageLevel.Warning)
        self.iface.removePluginMenu("GeoProfile Pro", self.action)
        self.iface.removeToolBarIcon(self.action)

    def get_dem(self, name):
        for l in QgsProject.instance().mapLayers().values():
            if l.type() == QgsMapLayerType.RasterLayer and l.name() == name:
                return l
        return None

    def get_dem_layers(self):
        return [l for l in QgsProject.instance().mapLayers().values() if l.type() == QgsMapLayerType.RasterLayer]

    def sample(self, dem, pt):
        try:
            v, ok = dem.dataProvider().sample(pt, 1)
            return float(v) if ok and v is not None else 0.0
        except Exception as e:
            QgsMessageLog.logMessage(f"Error sampling DEM: {e}", "GeoProfile Pro", Qgis.MessageLevel.Warning)
            return 0.0

    def build_profile(self, dem, points, samp):
        geom = QgsGeometry.fromPolylineXY(points)
        L = geom.length()
        d_list = []
        h_list = []
        d = 0
        while d <= L:
            pt = geom.interpolate(d).asPoint()
            d_list.append(d / 1000.0)
            h_list.append(self.sample(dem, pt))
            d += samp
        if not d_list or d_list[-1] < L / 1000.0:
            pt = geom.interpolate(L).asPoint()
            d_list.append(L / 1000.0)
            h_list.append(self.sample(dem, pt))
        return d_list, h_list

    def smooth(self, h, method, window):
        h = np.array(h, dtype=float)
        if method == "None" or len(h) < 5:
            return list(h)
        w = max(3, window)
        if w % 2 == 0:
            w += 1
        if method == "Moving Avg":
            return [float(np.mean(h[max(0, i - w // 2):min(len(h), i + w // 2 + 1)])) for i in range(len(h))]
        if method == "Gaussian":
            x = np.arange(-w, w + 1)
            k = np.exp(-(x ** 2) / (2 * (w / 3) ** 2))
            k /= k.sum()
            return list(np.convolve(h, k, mode='same'))
        if method == "Savitzky-Golay":
            try:
                from scipy.signal import savgol_filter
                ww = w if w < len(h) else len(h) // 2 * 2 + 1
                if ww < 5:
                    ww = 5
                return list(savgol_filter(h, ww, 2))
            except Exception as e:
                QgsMessageLog.logMessage(f"Savitzky-Golay failed, using Moving Avg: {e}", "GeoProfile Pro", Qgis.MessageLevel.Warning)
                return self.smooth(h, "Moving Avg", window)
        if method == "Exponential":
            a = 0.3
            out = [h[0]]
            for i in range(1, len(h)):
                out.append(a * h[i] + (1 - a) * out[-1])
            return out
        if method == "Spline - Very Smooth":
            try:
                from scipy.interpolate import make_interp_spline
                x = np.arange(len(h))
                return list(make_interp_spline(x, h, k=3)(x))
            except Exception as e:
                QgsMessageLog.logMessage(f"Spline failed, using Gaussian: {e}", "GeoProfile Pro", Qgis.MessageLevel.Warning)
                return self.smooth(h, "Gaussian", window)
        return list(h)

    def start_draw(self):
        if not self.get_dem(self.source_combo.currentText()):
            QMessageBox.warning(None, "Error", "Load DEM first!")
            return
        self.current_points = []
        self.status.setText("DRAWING: Left Click=Add | Double Click/Right Click=Finish | ESC=Cancel")
        self.status.setStyleSheet("color: yellow; font-weight: bold; background: #333; padding: 5px;")
        self.draw_tool = EasyDrawTool(self.iface.mapCanvas(), self.on_add_point, self.on_finish_line, self.on_cancel_line)
        self.iface.mapCanvas().setMapTool(self.draw_tool)

    def on_add_point(self, pt):
        self.current_points.append(pt)
        self.status.setText(f"Drawing... {len(self.current_points)} points. Double Click to Finish.")

    def on_finish_line(self):
        if len(self.current_points) < 2:
            QMessageBox.warning(None, "Error", "Need at least 2 points!")
            try:
                self.iface.mapCanvas().unsetMapTool(self.draw_tool)
            except Exception as e:
                QgsMessageLog.logMessage(f"Error unsetting map tool: {e}", "GeoProfile Pro", Qgis.MessageLevel.Warning)
            return
        idx = len(self.lines)
        sid = self.section_ids[idx] if idx < len(self.section_ids) else f"{chr(65 + idx)}-{chr(65 + idx)}'"
        self.lines.append({'id': sid, 'points': list(self.current_points), 'visible': True})
        crs = QgsProject.instance().crs().authid()
        layer = QgsVectorLayer(f"LineString?crs={crs}", f"Section {sid}", "memory")
        feat = QgsFeature()
        feat.setGeometry(QgsGeometry.fromPolylineXY(self.current_points))
        layer.dataProvider().addFeature(feat)
        layer.updateExtents()
        QgsProject.instance().addMapLayer(layer)
        self.current_points = []
        self.iface.mapCanvas().unsetMapTool(self.draw_tool)
        self.status.setText(f"Section {sid} Done! Total: {len(self.lines)}")
        self.status.setStyleSheet("color: lightgreen; font-weight: bold;")
        self.refresh_list()
        self.show_result_window()

    def on_cancel_line(self):
        self.current_points = []
        self.iface.mapCanvas().unsetMapTool(self.draw_tool)
        self.status.setText("Cancelled.")

    def refresh_list(self):
        self.list_widget.clear()
        for line in self.lines:
            it = QListWidgetItem(f"Section {line['id']} - {len(line['points'])} pts")
            it.setCheckState(Qt.CheckState.Checked if line['visible'] else Qt.CheckState.Unchecked)
            self.list_widget.addItem(it)

    def on_list_change(self, item):
        idx = self.list_widget.row(item)
        if idx < len(self.lines):
            self.lines[idx]['visible'] = (item.checkState() == Qt.CheckState.Checked)
            self.show_result_window()

    def show_result_window(self):
        dem = self.get_dem(self.source_combo.currentText())
        if not dem or not self.lines:
            return
        visible = [l for l in self.lines if l['visible']]
        if not visible:
            return
        if self.fig_window:
            try:
                plt.close(self.fig_window)
            except Exception as e:
                QgsMessageLog.logMessage(f"Error closing figure: {e}", "GeoProfile Pro", Qgis.MessageLevel.Warning)
        samp = self.samp_spin.value()
        sm = self.smooth_combo.currentText()
        sw = self.smooth_spin.value()
        ptype = self.profile_combo.currentText()
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        data = []
        for line in visible:
            d, h = self.build_profile(dem, line['points'], samp)
            h = self.smooth(h, sm, sw)
            data.append((line['id'], d, h, line['points']))

        if ptype == "Serial":
            fig, axes = plt.subplots(len(data), 1, figsize=(11, 3.5 * len(data)), sharex=False)
            if len(data) == 1:
                axes = [axes]
            fig.patch.set_facecolor(self.bg_color)
            fig.suptitle("Serial Profile - Separate Cross Sections", fontsize=14, fontweight='bold')
            for i, (sid, d, h, _) in enumerate(data):
                ax = axes[i]
                ax.set_facecolor(self.bg_color)
                ax.plot(d, h, color=colors[i % len(colors)], linewidth=2)
                ax.fill_between(d, h, min(h) - 5, color=colors[i % len(colors)], alpha=0.25)
                ax.set_title(f"Section {sid}", loc='left', fontweight='bold')
                ax.set_xlabel("Distance (Km)")
                ax.set_ylabel("Elevation (m)")
                ax.grid(True, alpha=0.3)
                ax.set_xlim(0, max(d) if d else 1)
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            self.fig_window = fig
            plt.show(block=False)
            self.update_stats(data)
            return

        fig, ax = plt.subplots(figsize=(11, 5))
        fig.canvas.manager.set_window_title(f"GeoProfile - {ptype} - New Window")
        fig.patch.set_facecolor(self.bg_color)
        ax.set_facecolor(self.bg_color)

        if ptype == "Superimposed":
            for i, (sid, d, h, _) in enumerate(data):
                ax.plot(d, h, color=colors[i % len(colors)], linewidth=2, label=f"Section {sid}")
            ax.set_title("Superimposed Profile - All on SAME Base Line", fontweight='bold')
            ax.set_xlabel("Distance (Km) - Same Base")
            ax.set_ylabel("Elevation (m)")
            ax.grid(True, alpha=0.3)
            ax.legend()

        elif ptype == "Projected":
            first_pts = data[0][3]
            dx0 = first_pts[-1].x() - first_pts[0].x()
            dy0 = first_pts[-1].y() - first_pts[0].y()
            az0 = math.atan2(dy0, dx0)
            for i, (sid, d, h, pts) in enumerate(data):
                dx = pts[-1].x() - pts[0].x()
                dy = pts[-1].y() - pts[0].y()
                az = math.atan2(dy, dx)
                angle_diff = az - az0
                cos_factor = abs(math.cos(angle_diff))
                d_proj = [x * cos_factor for x in d]
                ax.plot(d_proj, h, color=colors[i % len(colors)], linewidth=2, label=f"Section {sid} - Projected (cos {math.degrees(angle_diff):.1f} deg x{cos_factor:.2f})")
                ax.plot(d, h, color=colors[i % len(colors)], linewidth=1, linestyle=':', alpha=0.4)
            ax.set_title("Projected Profile - All Projected onto A-A' Plane", fontweight='bold')
            ax.set_xlabel("Projected Distance (Km) - Onto A-A' Plane")
            ax.set_ylabel("Elevation (m)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

        elif ptype == "Composite":
            common_d = np.linspace(0, max([d[-1] for _, d, _, _ in data]), 200)
            comp_h = []
            for x in common_d:
                vals = []
                for _, d, h, _ in data:
                    if x <= d[-1]:
                        vals.append(np.interp(x, d, h))
                comp_h.append(max(vals) if vals else 0)
            ax.plot(common_d, comp_h, color="black", linewidth=2.5, label="Composite - Skyline (Maximum)")
            ax.fill_between(common_d, comp_h, min(comp_h) - 10, color="grey", alpha=0.35)
            ax.set_title("Composite Profile - Skyline (Maximum Envelope Only)", fontweight='bold')
            ax.set_xlabel("Distance (Km)")
            ax.set_ylabel("Elevation (m)")
            ax.grid(True, alpha=0.3)
            ax.legend()

        self.fig_window = fig
        plt.tight_layout()
        plt.show(block=False)
        self.update_stats(data)

    def update_stats(self, data):
        all_h = []
        total_len = 0
        ascent = 0
        descent = 0
        slopes = []
        max_slope = 0
        for sid, d, h, _ in data:
            all_h.extend(h)
            total_len += d[-1] if d else 0
            for i in range(1, len(h)):
                dh = h[i] - h[i - 1]
                dx = (d[i] - d[i - 1]) * 1000
                if dx > 0:
                    s = abs(dh / dx) * 100
                    slopes.append(s)
                    max_slope = max(max_slope, s)
                    if dh > 0:
                        ascent += dh
                    else:
                        descent += abs(dh)
        if not all_h:
            return
        arr = np.array(all_h)
        mean = float(np.mean(arr))
        median = float(np.median(arr))
        std = float(np.std(arr))
        mn = float(np.min(arr))
        mx = float(np.max(arr))
        relief = mx - mn
        area = 0
        for _, d, h, _ in data:
            area += np.trapezoid(h, d)
        peaks = 0
        for _, _, h, _ in data:
            for i in range(1, len(h) - 1):
                if h[i] > h[i - 1] and h[i] > h[i + 1]:
                    peaks += 1
        hi = (mean - mn) / relief if relief > 0 else 0
        rugged = relief / total_len if total_len > 0 else 0
        mean_slope = sum(slopes) / len(slopes) if slopes else 0
        stage = 'High Relief - Young Stage' if hi > 0.6 else 'Moderate Relief - Mature Stage' if hi > 0.35 else 'Low Relief - Old Stage'
        txt = f"""=== FULL STATISTICS ===
Sections: {', '.join([s for s, _, _, _ in data])} | Count: {len(data)}

Min Elevation: {mn:.2f} m
Max Elevation: {mx:.2f} m
Mean Elevation: {mean:.2f} m
Median: {median:.2f} m
Std Deviation: {std:.2f} m
Relief (Max-Min): {relief:.2f} m

Total Length: {total_len:.2f} Km
Total Ascent: {ascent:.2f} m
Total Descent: {descent:.2f} m
Mean Slope: {mean_slope:.2f} %
Max Slope: {max_slope:.2f} %
Area under Profile: {area:.2f} Km*m
No. of Peaks: {peaks}
Hypsometric Integral: {hi:.3f}
Ruggedness (Relief/Length): {rugged:.2f} m/Km

=== INTERPRETATION ===
Stage: {stage}
Hypsometric Integral {hi:.3f} means:
{' - Landscape is YOUNG. High relief, deep valleys, active erosion. Rivers are still cutting down.' if hi > 0.6 else ' - Landscape is MATURE. Balanced erosion and deposition. Valleys are wide, slopes are moderate.' if hi > 0.35 else ' - Landscape is OLD. Low relief, flat, peneplain stage. Erosion is almost complete.'}
Relief {relief:.1f} m over {total_len:.1f} Km = Ruggedness {rugged:.1f} m/Km.
Mean Slope {mean_slope:.1f}% - {'Steep - Fast runoff, high erosion risk' if mean_slope > 5 else 'Gentle - Slow runoff, good for settlement / agriculture' if mean_slope < 2 else 'Moderate - Normal runoff'}
Total Ascent {ascent:.0f} m vs Descent {descent:.0f} m shows overall {'Uplift / Rising' if ascent > descent else 'Downcutting / Falling'} trend.
"""
        self.last_stats_text = txt
        self.stats_label.setText(f"Min {mn:.1f} | Mean {mean:.1f} | Max {mx:.1f} | Relief {relief:.1f} | Slope {mean_slope:.1f}%")
        self.show_stats_window(txt)

    def show_stats_window(self, txt):
        if self.stats_window:
            try:
                self.stats_window.close()
            except Exception as e:
                QgsMessageLog.logMessage(f"Error closing stats window: {e}", "GeoProfile Pro", Qgis.MessageLevel.Warning)
        self.stats_window = QWidget()
        self.stats_window.setWindowTitle("Statistics & Interpretation - New Window")
        self.stats_window.resize(520, 620)
        layout = QVBoxLayout()
        title = QLabel("STATISTICS & INTERPRETATION")
        title.setStyleSheet("font-weight: bold; font-size: 15px; background: #0066ff; color: white; padding: 10px;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        box = QTextEdit()
        box.setReadOnly(True)
        box.setStyleSheet("font-family: Consolas; font-size: 12px; background: white; color: black; padding: 8px;")
        box.setText(txt)
        layout.addWidget(box)
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.stats_window.close)
        layout.addWidget(btn_close)
        self.stats_window.setLayout(layout)
        self.stats_window.show()

    def show_stats_again(self):
        if self.last_stats_text:
            self.show_stats_window(self.last_stats_text)
        else:
            QMessageBox.warning(None, "Info", "Draw a line first!")

    def show_3d(self):
        dem = self.get_dem(self.source_combo.currentText())
        if not dem:
            QMessageBox.warning(None, "Error", "Load DEM!")
            return
        from matplotlib.colors import LightSource
        ext = dem.extent()
        nx, ny = 120, 120
        xs = np.linspace(ext.xMinimum(), ext.xMaximum(), nx)
        ys = np.linspace(ext.yMinimum(), ext.yMaximum(), ny)
        X, Y = np.meshgrid(xs, ys)
        Z = np.zeros((ny, nx))
        for i in range(ny):
            for j in range(nx):
                Z[i, j] = self.sample(dem, QgsPointXY(xs[j], ys[i]))
        ls = LightSource(azdeg=315, altdeg=45)
        rgb = ls.shade(Z, cmap=plt.cm.terrain, vert_exag=2, blend_mode='soft')
        fig = plt.figure(figsize=(13, 8))
        fig.canvas.manager.set_window_title("3D Block Diagram - New Window")
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(X, Y, Z, facecolors=rgb, linewidth=0, antialiased=True, shade=False)
        for line in self.lines:
            if not line['visible']:
                continue
            pts = line['points']
            geom = QgsGeometry.fromPolylineXY(pts)
            L = geom.length()
            lx = []
            ly = []
            lz = []
            d = 0
            while d <= L:
                pt = geom.interpolate(d).asPoint()
                lx.append(pt.x())
                ly.append(pt.y())
                lz.append(self.sample(dem, pt) + 15)
                d += 200
            ax.plot(lx, ly, lz, color='red', linewidth=3, label=f"Section {line['id']}")
            if lx:
                ax.text(lx[0], ly[0], lz[0] + 50, f"{line['id']}", color='red', fontsize=10, fontweight='bold')
        import matplotlib.patches as mpatches
        legend_patches = [mpatches.Patch(color='#ff0000', label='2500-3300 m'), mpatches.Patch(color='#ff9900', label='2100-2500 m'),
                          mpatches.Patch(color='#ffff00', label='1500-2100 m'), mpatches.Patch(color='#00cc00', label='1200-1500 m'),
                          mpatches.Patch(color='red', label='Section Line')]
        ax.legend(handles=legend_patches, loc='upper left', title='Elevation (meters)', fontsize=9)
        ax.set_title(f"3D Block Diagram - {dem.name()}  |  H:V = 1:1.5", fontweight='bold')
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.set_zlabel("Height (m)")
        fig.text(0.02, 0.02, "N Up - North  |  Scale: 10 Km  |  H:V Exaggeration: 1.5x  |  Hillshade: NW Light", fontsize=9, fontweight='bold', bbox=dict(facecolor='white', alpha=0.8))
        ax.view_init(elev=32, azim=-55)
        plt.tight_layout()
        plt.show(block=False)

    def analyze_knickpoints(self):
        dem = self.get_dem(self.source_combo.currentText())
        if not dem or not self.lines:
            QMessageBox.warning(None, "Error", "Draw line first!")
            return
        line = self.lines[0]
        d, h = self.build_profile(dem, line['points'], self.samp_spin.value())
        h = np.array(self.smooth(h, self.smooth_combo.currentText(), self.smooth_spin.value()))
        d = np.array(d)
        slope = np.gradient(h, d * 1000)
        mean_slope = np.mean(np.abs(slope))
        thresh = mean_slope * 2.0
        knick_idx = [i for i in range(1, len(slope) - 1) if abs(slope[i] - slope[i - 1]) > thresh and abs(slope[i]) > 0.05]
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.set_facecolor("white")
        fig.patch.set_facecolor("white")
        ax.plot(d, h, color="black", linewidth=2, label=f"Section {line['id']}")
        ax.fill_between(d, h, color="lightgrey", alpha=0.4)
        for i in knick_idx:
            ax.plot(d[i], h[i], marker='o', color='red', markersize=10)
            ax.annotate(f"Knickpoint\n{h[i]:.1f}m", xy=(d[i], h[i]), xytext=(10, 20), textcoords='offset points', color='red', fontweight='bold', fontsize=8, arrowprops=dict(arrowstyle='->', color='red'))
        ax.set_title(f"Knickpoints & Breaks - Section {line['id']} | Found: {len(knick_idx)}", fontweight='bold')
        ax.set_xlabel("Distance (Km)")
        ax.set_ylabel("Elevation (m)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.text(0.01, 0.01, "Red dots = Waterfall / Fault Scarp / Geological Change", fontsize=9, fontweight='bold', color='red')
        plt.tight_layout()
        plt.show(block=False)
        if knick_idx:
            self.show_stats_window("Knickpoints Found: " + str(len(knick_idx)) + "\n" + "\n".join([f"At {d[i]:.2f} Km - Elev {h[i]:.1f}m" for i in knick_idx]) + "\n\nInterpretation: Red dots = Waterfall / Fault / Sudden Change")
        else:
            self.show_stats_window("No major Knickpoints. Smooth Profile.\n\nInterpretation: No fault or waterfall in this section.")

    def analyze_symmetry(self):
        dem = self.get_dem(self.source_combo.currentText())
        if not dem or not self.lines:
            return
        line = self.lines[0]
        d, h = self.build_profile(dem, line['points'], self.samp_spin.value())
        h = np.array(h)
        d = np.array(d)
        min_i = int(np.argmin(h))
        left_slope = (h[0] - h[min_i]) / (d[min_i] - d[0]) if d[min_i] > d[0] else 0
        right_slope = (h[-1] - h[min_i]) / (d[-1] - d[min_i]) if d[-1] > d[min_i] else 0
        asym = abs(left_slope - right_slope) / max(left_slope, right_slope) if max(left_slope, right_slope) > 0 else 0
        half_h = (h[min_i] + np.mean(h)) / 2
        width = np.sum(h < half_h)
        shape = "V-Shaped (River-Cut)" if width < len(h) * 0.25 else "U-Shaped (Glacial)" if width > len(h) * 0.45 else "Mixed V-U Shape"
        sym_txt = "Symmetrical" if asym < 0.2 else "Asymmetrical - Scarp Steeper (Left)" if left_slope > right_slope else "Asymmetrical - Dip Steeper (Right)"
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(d, h, color="black", linewidth=2)
        ax.fill_between(d, h, color="lightblue", alpha=0.4)
        ax.plot(d[min_i], h[min_i], marker='v', color='red', markersize=12, label=f"Valley Bottom {h[min_i]:.1f}m")
        ax.axvline(d[min_i], color='red', linestyle='--', alpha=0.5)
        ax.set_title(f"Symmetry - Section {line['id']} | {shape} | {sym_txt}", fontweight='bold')
        ax.set_xlabel("Distance (Km)")
        ax.set_ylabel("Elevation (m)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.show(block=False)
        self.show_stats_window(f"=== SYMMETRY ===\nValley Bottom: {h[min_i]:.1f}m at {d[min_i]:.2f} Km\nLeft Slope: {left_slope * 100:.2f}% | Right Slope: {right_slope * 100:.2f}%\nAsymmetry Index: {asym:.3f}\nShape: {shape}\nResult: {sym_txt}\n\nInterpretation:\nV = River Erosion\nU = Glacial Erosion\nAsymmetric = Scarp vs Dip Slope / Fault")

    def analyze_hydraulic(self):
        dem = self.get_dem(self.source_combo.currentText())
        if not dem or not self.lines:
            return
        line = self.lines[0]
        d, h = self.build_profile(dem, line['points'], self.samp_spin.value())
        d = np.array(d)
        h = np.array(h)
        hgl = np.linspace(h[0], h[-1], len(d))
        need_pump = h > hgl + 1
        pump_len = np.sum(need_pump) * (d[1] - d[0] if len(d) > 1 else 0)
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(d, h, color="black", linewidth=2, label="Ground Profile")
        ax.fill_between(d, h, color="lightgrey", alpha=0.3)
        ax.plot(d, hgl, color="blue", linewidth=2, linestyle='--', label=f"Hydraulic Grade Line ({h[0]:.1f}m -> {h[-1]:.1f}m)")
        ax.fill_between(d, h, hgl, where=(h > hgl), color='red', alpha=0.4, label="NEEDS PUMPING")
        ax.fill_between(d, h, hgl, where=(h <= hgl), color='green', alpha=0.3, label="GRAVITY FLOW OK")
        ax.set_title(f"Hydraulic Grade - Section {line['id']}", fontweight='bold')
        ax.set_xlabel("Distance (Km)")
        ax.set_ylabel("Elevation (m)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.show(block=False)
        self.show_stats_window(f"=== HYDRAULIC GRADE ===\nStart: {h[0]:.1f}m | End: {h[-1]:.1f}m\nEnergy Slope: {(h[0] - h[-1]) / d[-1] if d[-1] > 0 else 0:.2f} m/Km\nLength Needing Pumping: {pump_len:.2f} Km / {d[-1]:.2f} Km\n\nInterpretation: {'GRAVITY FLOW POSSIBLE - No Pump Needed' if pump_len < 0.1 else 'PUMPING STATION NEEDED - Ground is above HGL'}")

    def analyze_clearance(self):
        dem = self.get_dem(self.source_combo.currentText())
        if not dem or not self.lines:
            return
        line = self.lines[0]
        d, h = self.build_profile(dem, line['points'], self.samp_spin.value())
        d = np.array(d)
        h = np.array(h)
        proposed = np.linspace(h[0], h[-1], len(d))
        clearance = h - proposed
        need_bridge = np.sum(clearance < -5)
        need_tunnel = np.sum(clearance > 10)
        need_cut = np.sum((clearance >= 5) & (clearance <= 10))
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(d, h, color="black", linewidth=2, label="Ground Profile")
        ax.plot(d, proposed, color="red", linewidth=2, linestyle='--', label="Proposed Road / Pipe Grade")
        ax.fill_between(d, h, proposed, where=(clearance > 10), color='darkred', alpha=0.5, label="TUNNEL NEEDED")
        ax.fill_between(d, h, proposed, where=(clearance < -5), color='blue', alpha=0.4, label="BRIDGE NEEDED")
        ax.fill_between(d, h, proposed, where=(clearance >= -5) & (clearance <= 10), color='green', alpha=0.3, label="NORMAL CUT / FILL")
        ax.set_title(f"Vertical Clearance & Depth-of-Cover - Section {line['id']}", fontweight='bold')
        ax.set_xlabel("Distance (Km)")
        ax.set_ylabel("Elevation (m)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.show(block=False)
        self.show_stats_window(f"=== CLEARANCE ===\nBridge Points: {need_bridge}\nTunnel Points: {need_tunnel}\nNormal Cut/Fill: {need_cut}\nMax Depth of Cover: {np.max(clearance):.2f} m\nMax Clearance: {abs(np.min(clearance)):.2f} m\n\nInterpretation:\nRed = Tunnel Needed\nBlue = Bridge Needed\nGreen = Normal Trench")

    def analyze_concavity(self):
        dem = self.get_dem(self.source_combo.currentText())
        if not dem or not self.lines:
            return
        line = self.lines[0]
        d, h = self.build_profile(dem, line['points'], self.samp_spin.value())
        d = np.array(d)
        h = np.array(h)
        if h[-1] > h[0]:
            h = h[::-1]
        mid = len(d) // 2
        slope_up = (h[0] - h[mid]) / (d[mid] - d[0]) if d[mid] > d[0] else 0
        slope_down = (h[mid] - h[-1]) / (d[-1] - d[mid]) if d[-1] > d[mid] else 0
        concavity = 1 - (slope_down / slope_up) if slope_up > 0 else 0
        ks = np.mean(np.gradient(h, d * 1000) * np.sqrt(d * 1000 + 1)) if len(d) > 1 else 0
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.plot(d, h, color="blue", linewidth=2)
        ax1.fill_between(d, h, color="lightblue", alpha=0.3)
        ax1.set_title(f"River Long Profile - Concavity {concavity:.3f}")
        ax1.set_xlabel("Distance from Head (Km)")
        ax1.set_ylabel("Elevation (m)")
        ax1.grid(True, alpha=0.3)
        slope = np.abs(np.gradient(h, d * 1000))
        ax2.plot(d[1:], slope[1:], color="red", linewidth=2)
        ax2.set_title(f"Steepness Index Ks = {abs(ks):.2f}")
        ax2.set_xlabel("Distance (Km)")
        ax2.set_ylabel("Slope")
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show(block=False)
        interp = "Normal Concave - Equilibrium" if 0.3 < concavity < 0.7 else "Low Concavity - Uplift / Hard Rock" if concavity < 0.3 else "High Concavity - Rapid Erosion"
        self.show_stats_window(f"=== CONCAVITY & STEEPNESS ===\nUpper Slope: {slope_up * 100:.2f}% | Lower Slope: {slope_down * 100:.2f}%\nConcavity: {concavity:.3f}\nSteepness Ks: {abs(ks):.2f}\nHead: {h[0]:.1f}m | Mouth: {h[-1]:.1f}m\n\nInterpretation: {interp}\nHigh Ks = Uplift / Resistant Rock")

    def analyze_roughness(self):
        dem = self.get_dem(self.source_combo.currentText())
        if not dem or not self.lines:
            return
        line = self.lines[0]
        d, h = self.build_profile(dem, line['points'], self.samp_spin.value())
        d = np.array(d)
        h = np.array(h)
        smooth_h = np.array(self.smooth(list(h), "Gaussian", 11))
        diff = h - smooth_h
        rms = np.sqrt(np.mean(diff ** 2))
        max_bump = np.max(np.abs(diff))
        roughness_index = rms / (np.max(h) - np.min(h)) if np.max(h) > np.min(h) else 0
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(d, h, color="black", linewidth=1, label="Raw - Jagged", alpha=0.7)
        ax.plot(d, smooth_h, color="red", linewidth=2, label="Smoothed Trendline")
        ax.fill_between(d, h, smooth_h, color="orange", alpha=0.3, label="Roughness")
        ax.set_title(f"Roughness - Section {line['id']} | RMS {rms:.2f}m", fontweight='bold')
        ax.set_xlabel("Distance (Km)")
        ax.set_ylabel("Elevation (m)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.show(block=False)
        self.show_stats_window(f"=== ROUGHNESS ===\nRMS Roughness: {rms:.2f} m\nMax Bump: {max_bump:.2f} m\nRoughness Index: {roughness_index:.4f}\nMean Deviation: {np.mean(np.abs(diff)):.2f} m\n\nInterpretation: {'SMOOTH - Good for Road' if rms < 1 else 'MODERATE - Needs Levelling' if rms < 3 else 'VERY ROUGH - Needs Grading'}")

    def run(self):
        if self.dock:
            self.dock.show()
            return
        dem_layers = self.get_dem_layers()
        if not dem_layers:
            QMessageBox.warning(None, "Error", "First load a DEM!")
            return
        self.dock = QDockWidget("GeoProfile Pro", self.iface.mainWindow())
        self.dock.setMinimumWidth(300)
        self.dock.setMaximumWidth(340)
        w = QWidget()
        layout = QVBoxLayout()
        layout.setSpacing(6)
        layout.addWidget(QLabel("1. Source DEM:"))
        self.source_combo = QComboBox()
        for l in dem_layers:
            self.source_combo.addItem(l.name())
        layout.addWidget(self.source_combo)
        btn_draw = QPushButton("DRAW SECTION LINE")
        btn_draw.setStyleSheet("background: #ffaa00; font-weight: bold; padding: 10px; font-size: 13px;")
        btn_draw.clicked.connect(self.start_draw)
        layout.addWidget(btn_draw)
        btn_finish = QPushButton("Finish Line (or Double Click)")
        btn_finish.clicked.connect(self.on_finish_line)
        layout.addWidget(btn_finish)
        layout.addWidget(QLabel("Left Click=Add | Move=Preview | Double Click=Finish | ESC=Cancel"))
        layout.addWidget(QLabel("2. Section Lines - ID:"))
        self.list_widget = QListWidget()
        self.list_widget.setMaximumHeight(100)
        self.list_widget.itemChanged.connect(self.on_list_change)
        layout.addWidget(self.list_widget)
        layout.addWidget(QLabel("3. Profile Type:"))
        self.profile_combo = QComboBox()
        self.profile_combo.addItems(["Serial", "Superimposed", "Projected", "Composite"])
        self.profile_combo.currentTextChanged.connect(self.show_result_window)
        layout.addWidget(self.profile_combo)
        layout.addWidget(QLabel("Serial=Separate | Superimposed=Same Base\nProjected=Onto A-A' Plane | Composite=Skyline"))
        layout.addWidget(QLabel("4. Smoothing:"))
        self.smooth_combo = QComboBox()
        self.smooth_combo.addItems(["None", "Moving Avg", "Gaussian", "Savitzky-Golay", "Exponential", "Spline - Very Smooth"])
        self.smooth_combo.currentTextChanged.connect(self.show_result_window)
        layout.addWidget(self.smooth_combo)
        row_s = QHBoxLayout()
        row_s.addWidget(QLabel("Window:"))
        self.smooth_spin = QSpinBox()
        self.smooth_spin.setValue(5)
        self.smooth_spin.setRange(3, 21)
        self.smooth_spin.setSingleStep(2)
        self.smooth_spin.valueChanged.connect(self.show_result_window)
        row_s.addWidget(self.smooth_spin)
        layout.addLayout(row_s)
        row_s2 = QHBoxLayout()
        row_s2.addWidget(QLabel("Samp (m):"))
        self.samp_spin = QDoubleSpinBox()
        self.samp_spin.setValue(250)
        self.samp_spin.setRange(10, 5000)
        row_s2.addWidget(self.samp_spin)
        layout.addLayout(row_s2)
        btn_result = QPushButton("Show Result in NEW Window")
        btn_result.setStyleSheet("background: #0066ff; color: white; font-weight: bold; padding: 8px;")
        btn_result.clicked.connect(self.show_result_window)
        layout.addWidget(btn_result)
        btn_3d = QPushButton("3D Block Diagram - New Window")
        btn_3d.setStyleSheet("background: #00aa66; color: white; font-weight: bold; padding: 10px;")
        btn_3d.clicked.connect(self.show_3d)
        layout.addWidget(btn_3d)
        layout.addWidget(QLabel("5. Background Colour:"))
        row_style = QHBoxLayout()
        self.bg_combo = QComboBox()
        self.bg_combo.addItems(["White", "Black", "Light Grey"])
        self.bg_combo.currentTextChanged.connect(self.on_bg_change)
        row_style.addWidget(self.bg_combo)
        btn_pick = QPushButton("Pick...")
        btn_pick.clicked.connect(self.pick_color)
        row_style.addWidget(btn_pick)
        layout.addLayout(row_style)
        layout.addWidget(QLabel("6. Statistics:"))
        self.stats_label = QLabel("Draw a line to see stats")
        self.stats_label.setStyleSheet("background: #222; color: #00ffff; padding: 6px;")
        self.stats_label.setWordWrap(True)
        layout.addWidget(self.stats_label)
        btn_stats = QPushButton("Open Statistics & Interpretation - New Window")
        btn_stats.setStyleSheet("background: #6600cc; color: white; font-weight: bold; padding: 8px;")
        btn_stats.clicked.connect(self.show_stats_again)
        layout.addWidget(btn_stats)
        layout.addWidget(QLabel("7. Advanced Profile Analysis:"))
        btn_knick = QPushButton("1. Knickpoints & Breaks in Slope")
        btn_knick.setStyleSheet("background: #ffdddd; font-weight: bold; padding: 6px; text-align: left;")
        btn_knick.clicked.connect(self.analyze_knickpoints)
        layout.addWidget(btn_knick)
        btn_sym = QPushButton("2. Symmetry - V vs U Shape")
        btn_sym.setStyleSheet("background: #ddffdd; font-weight: bold; padding: 6px; text-align: left;")
        btn_sym.clicked.connect(self.analyze_symmetry)
        layout.addWidget(btn_sym)
        btn_hyd = QPushButton("3. Hydraulic Grade / Energy Slope")
        btn_hyd.setStyleSheet("background: #ddddff; font-weight: bold; padding: 6px; text-align: left;")
        btn_hyd.clicked.connect(self.analyze_hydraulic)
        layout.addWidget(btn_hyd)
        btn_clear = QPushButton("4. Vertical Clearance / Depth-of-Cover")
        btn_clear.setStyleSheet("background: #ffffcc; font-weight: bold; padding: 6px; text-align: left;")
        btn_clear.clicked.connect(self.analyze_clearance)
        layout.addWidget(btn_clear)
        btn_conc = QPushButton("5. Channel Concavity & Steepness Index")
        btn_conc.setStyleSheet("background: #ccffff; font-weight: bold; padding: 6px; text-align: left;")
        btn_conc.clicked.connect(self.analyze_concavity)
        layout.addWidget(btn_conc)
        btn_rough = QPushButton("6. Roughness / Micro-topography")
        btn_rough.setStyleSheet("background: #ffccff; font-weight: bold; padding: 6px; text-align: left;")
        btn_rough.clicked.connect(self.analyze_roughness)
        layout.addWidget(btn_rough)
        row4 = QHBoxLayout()
        btn_exp = QPushButton("Export CSV")
        btn_exp.clicked.connect(self.export_csv)
        row4.addWidget(btn_exp)
        btn_reset = QPushButton("Reset")
        btn_reset.setStyleSheet("background: #cc0000; color: white;")
        btn_reset.clicked.connect(self.reset_all)
        row4.addWidget(btn_reset)
        layout.addLayout(row4)
        self.status = QLabel("Ready. Click DRAW SECTION LINE.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch()
        w.setLayout(layout)
        scroll = QScrollArea()
        scroll.setWidget(w)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.dock.setWidget(scroll)
        self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)

    def on_bg_change(self, txt):
        m = {"White": "white", "Black": "#1a1a1a", "Light Grey": "#eeeeee"}
        self.bg_color = m.get(txt, "white")
        self.show_result_window()

    def pick_color(self):
        c = QColorDialog.getColor(QColor(self.bg_color), None, "Choose Background Colour")
        if c.isValid():
            self.bg_color = c.name()
            self.show_result_window()

    def export_csv(self):
        dem = self.get_dem(self.source_combo.currentText())
        if not dem or not self.lines:
            QMessageBox.warning(None, "Error", "Draw line first!")
            return
        path, _ = QFileDialog.getSaveFileName(None, "Save CSV", "profile.csv", "CSV (*.csv)")
        if path:
            with open(path, 'w') as f:
                f.write("Section,Distance_Km,Elevation_m\n")
                for line in self.lines:
                    d, h = self.build_profile(dem, line['points'], self.samp_spin.value())
                    for dd, hh in zip(d, h):
                        f.write(f"{line['id']},{dd},{hh}\n")
            QMessageBox.information(None, "Done", "CSV Saved!")

    def reset_all(self):
        self.lines = []
        self.current_points = []
        self.refresh_list()
        self.status.setText("Ready.")
        if self.stats_window:
            try:
                self.stats_window.close()
            except Exception as e:
                QgsMessageLog.logMessage(f"Error closing stats window: {e}", "GeoProfile Pro", Qgis.MessageLevel.Warning)
