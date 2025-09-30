from PySide6.QtCore import Qt
from PySide6.QtWidgets import QInputDialog, QMessageBox
import cv2
import math

class EventHandlers:
    
    def __init__(self, parent):
        self.parent = parent

    def handle_key_press(self, event):
        if event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            if self.parent.roi_editing_mode:
                self.on_right_click(0, 0)
            elif (self.parent.roi_drawing_mode and 
                  hasattr(self.parent.label, 'roi_type') and 
                  self.parent.label.roi_type == 'polygon'):
                self.on_right_click(0, 0)
                
        elif event.key() == Qt.Key_Escape:
            if self.parent.roi_editing_mode:
                self.parent.reset_roi_editing()
            elif self.parent.roi_drawing_mode:
                self.parent.reset_roi()

    def on_mouse_press(self, x, y):
        if self.parent.roi_drawing_mode:
            # Map widget coordinates to frame coordinates
            frame_x, frame_y = self.parent.map_label_to_frame(x, y)
            self.parent.current_roi_start = (frame_x, frame_y)

    def on_mouse_release(self, x, y):
        if self.parent.roi_editing_mode:
            pass
        elif self.parent.roi_drawing_mode and self.parent.current_roi_start:
            # Map widget coordinates to frame coordinates
            frame_x, frame_y = self.parent.map_label_to_frame(x, y)
            self.handle_roi_creation(frame_x, frame_y)

    def on_right_click(self, x, y):
        if self.parent.roi_editing_mode:
            if hasattr(self.parent.label, 'editing_roi') and self.parent.label.editing_roi:
                self.parent.rois[self.parent.selected_roi_index] = self.parent.label.editing_roi.copy()
                QMessageBox.information(self.parent, "ROI Updated", "ROI has been updated successfully!")
            self.parent.reset_roi_editing()
            self.parent.update_side_panel()
            
        elif (self.parent.roi_drawing_mode and 
              hasattr(self.parent.label, 'roi_type') and 
              self.parent.label.roi_type == 'polygon'):
            self.finish_polygon_drawing()

    def finish_polygon_drawing(self):
        if (hasattr(self.parent.label, 'current_polygon') and 
            len(self.parent.label.current_polygon) >= 3):
            
            name, ok = QInputDialog.getText(self.parent, "ROI Name", "Enter ROI name:")
            if ok and name:
                roi = {
                    'name': name,
                    'type': 'polygon',
                    'points': self.parent.label.current_polygon[:]
                }
                self.parent.rois.append(roi)
                self.parent.update_side_panel()
                QMessageBox.information(self.parent, "ROI Added", f"Added polygon ROI: {name}")
        
        self.parent.reset_roi()
        self.parent.display_current_frame()

    def handle_roi_creation(self, frame_x, frame_y):
        if not self.parent.current_roi_start:
            return

        start_x, start_y = self.parent.current_roi_start
        roi_type = getattr(self.parent.label, 'roi_type', 'rectangle')
        
        name, ok = QInputDialog.getText(self.parent, "ROI Name", "Enter ROI name:")
        if not ok or not name:
            self.parent.reset_roi()
            return

        if roi_type == 'rectangle':
            roi = {
                'name': name,
                'type': 'rectangle',
                'x1': min(start_x, frame_x),
                'y1': min(start_y, frame_y),
                'x2': max(start_x, frame_x),
                'y2': max(start_y, frame_y)
            }
        elif roi_type == 'circle':
            radius = int(math.sqrt((frame_x - start_x) ** 2 + (frame_y - start_y) ** 2))
            roi = {
                'name': name,
                'type': 'circle',
                'center_x': start_x,
                'center_y': start_y,
                'radius': max(radius, 1)
            }
        else:
            self.parent.reset_roi()
            return
            
        self.parent.rois.append(roi)
        self.parent.update_side_panel()
        QMessageBox.information(self.parent, "ROI Created", f"ROI {name} created successfully!")
        self.parent.reset_roi()
        self.parent.display_current_frame()