from PySide6.QtWidgets import QLabel
from PySide6.QtCore import Signal, Qt
from PySide6.QtGui import QPainter, QPen, QColor, QBrush
import math

class ClickableLabel(QLabel):
    mousePressed = Signal(int, int)
    mouseReleased = Signal(int, int)
    rightClicked = Signal(int, int)
    mouseMoved = Signal(int, int)  # Add mouse move signal

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.roi_type = 'rectangle'
        self.current_rect = None
        self.current_circle = None
        self.current_polygon = []
        self.polygon_complete = False
        self.drawing = False
        self.editing_mode = False
        self.editing_roi = None
        self.rois = []  # Initialize ROI list
        
        # Handle editing variables
        self.dragging = False
        self.drag_start_pos = None
        self.selected_handle = None
        self.handle_size = 8
        self.handles = []
        
    def set_roi_type(self, roi_type):
        self.roi_type = roi_type
        self.reset_drawing()

    def set_editing_mode(self, enabled, roi=None):
        self.editing_mode = enabled
        self.editing_roi = roi.copy() if roi else None
        if enabled and roi:
            self.calculate_handles()
        else:
            self.handles = []
            self.selected_handle = None
            self.dragging = False
        self.update()

    def calculate_handles(self):
        """Calculate handle positions for the editing ROI"""
        self.handles = []
        if not self.editing_roi:
            return
            
        roi_type = self.editing_roi.get('type', 'rectangle')
        
        if roi_type == 'rectangle':
            # Convert frame coordinates to label coordinates
            if self.parent and hasattr(self.parent, 'map_frame_to_label'):
                x1, y1 = self.parent.map_frame_to_label(self.editing_roi['x1'], self.editing_roi['y1'])
                x2, y2 = self.parent.map_frame_to_label(self.editing_roi['x2'], self.editing_roi['y2'])
            else:
                x1, y1 = self.editing_roi['x1'], self.editing_roi['y1']
                x2, y2 = self.editing_roi['x2'], self.editing_roi['y2']
            
            # Create handles for corners and edges
            self.handles = [
                {'type': 'corner', 'pos': (x1, y1), 'index': 0},  # Top-left
                {'type': 'corner', 'pos': (x2, y1), 'index': 1},  # Top-right
                {'type': 'corner', 'pos': (x2, y2), 'index': 2},  # Bottom-right
                {'type': 'corner', 'pos': (x1, y2), 'index': 3},  # Bottom-left
                {'type': 'edge', 'pos': ((x1+x2)/2, y1), 'index': 4},  # Top edge
                {'type': 'edge', 'pos': (x2, (y1+y2)/2), 'index': 5},  # Right edge
                {'type': 'edge', 'pos': ((x1+x2)/2, y2), 'index': 6},  # Bottom edge
                {'type': 'edge', 'pos': (x1, (y1+y2)/2), 'index': 7},  # Left edge
            ]
            
        elif roi_type == 'circle':
            # Convert frame coordinates to label coordinates
            if self.parent and hasattr(self.parent, 'map_frame_to_label'):
                center_x, center_y = self.parent.map_frame_to_label(self.editing_roi['center_x'], self.editing_roi['center_y'])
                # Scale radius
                label_w = self.width()
                label_h = self.height()
                if hasattr(self.parent, 'frame_width') and hasattr(self.parent, 'frame_height'):
                    x_ratio = label_w / self.parent.frame_width if self.parent.frame_width > 0 else 1
                    y_ratio = label_h / self.parent.frame_height if self.parent.frame_height > 0 else 1
                    radius = int(self.editing_roi['radius'] * min(x_ratio, y_ratio))
                else:
                    radius = self.editing_roi['radius']
            else:
                center_x, center_y = self.editing_roi['center_x'], self.editing_roi['center_y']
                radius = self.editing_roi['radius']
            
            # Create handles for circle (center and radius points)
            self.handles = [
                {'type': 'center', 'pos': (center_x, center_y), 'index': 0},
                {'type': 'radius', 'pos': (center_x + radius, center_y), 'index': 1},
                {'type': 'radius', 'pos': (center_x - radius, center_y), 'index': 2},
                {'type': 'radius', 'pos': (center_x, center_y + radius), 'index': 3},
                {'type': 'radius', 'pos': (center_x, center_y - radius), 'index': 4},
            ]
            
        elif roi_type == 'polygon':
            if 'points' in self.editing_roi:
                # Convert frame coordinates to label coordinates
                for i, (frame_x, frame_y) in enumerate(self.editing_roi['points']):
                    if self.parent and hasattr(self.parent, 'map_frame_to_label'):
                        label_x, label_y = self.parent.map_frame_to_label(frame_x, frame_y)
                    else:
                        label_x, label_y = frame_x, frame_y
                    self.handles.append({'type': 'vertex', 'pos': (label_x, label_y), 'index': i})

    def get_handle_at_position(self, x, y):
        """Find which handle is at the given position"""
        for handle in self.handles:
            hx, hy = handle['pos']
            if abs(x - hx) <= self.handle_size and abs(y - hy) <= self.handle_size:
                return handle
        return None

    def is_inside_roi(self, x, y):
        """Check if point is inside the ROI for moving"""
        if not self.editing_roi:
            return False
            
        roi_type = self.editing_roi.get('type', 'rectangle')
        
        if roi_type == 'rectangle':
            if self.parent and hasattr(self.parent, 'map_frame_to_label'):
                x1, y1 = self.parent.map_frame_to_label(self.editing_roi['x1'], self.editing_roi['y1'])
                x2, y2 = self.parent.map_frame_to_label(self.editing_roi['x2'], self.editing_roi['y2'])
            else:
                x1, y1 = self.editing_roi['x1'], self.editing_roi['y1']
                x2, y2 = self.editing_roi['x2'], self.editing_roi['y2']
            return min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2)
            
        elif roi_type == 'circle':
            if self.parent and hasattr(self.parent, 'map_frame_to_label'):
                center_x, center_y = self.parent.map_frame_to_label(self.editing_roi['center_x'], self.editing_roi['center_y'])
                label_w = self.width()
                label_h = self.height()
                if hasattr(self.parent, 'frame_width') and hasattr(self.parent, 'frame_height'):
                    x_ratio = label_w / self.parent.frame_width if self.parent.frame_width > 0 else 1
                    y_ratio = label_h / self.parent.frame_height if self.parent.frame_height > 0 else 1
                    radius = int(self.editing_roi['radius'] * min(x_ratio, y_ratio))
                else:
                    radius = self.editing_roi['radius']
            else:
                center_x, center_y = self.editing_roi['center_x'], self.editing_roi['center_y']
                radius = self.editing_roi['radius']
            
            dist = math.sqrt((x - center_x)**2 + (y - center_y)**2)
            return dist <= radius
            
        return False

    def reset_drawing(self):
        self.current_rect = None
        self.current_circle = None
        self.current_polygon = []
        self.drawing = False
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            x, y = event.pos().x(), event.pos().y()
            
            # --- MANUAL LABELING MODE - HIGHEST PRIORITY ---
            if hasattr(self.parent, 'manual_labeling_mode') and self.parent.manual_labeling_mode:
                print(f"DEBUG: Manual labeling mouse press at ({x}, {y})")
                self.mousePressed.emit(x, y)
                return  # Don't process any other modes
            
            # Handle editing mode second
            if self.editing_mode:
                # Check if clicking on a handle
                handle = self.get_handle_at_position(x, y)
                if handle:
                    self.selected_handle = handle
                    self.dragging = True
                    self.drag_start_pos = (x, y)
                elif self.is_inside_roi(x, y):
                    # Start moving the entire ROI
                    self.selected_handle = {'type': 'move', 'pos': (x, y), 'index': -1}
                    self.dragging = True
                    self.drag_start_pos = (x, y)
                return
            
            # --- ROI DRAWING MODE - ONLY if parent allows and source is loaded ---
            if hasattr(self.parent, 'roi_drawing_mode') and self.parent.roi_drawing_mode:
                # Check if source is loaded before allowing ANY drawing
                if not (self.parent.cap or (getattr(self.parent, 'capture_mode', False) and getattr(self.parent, 'capture_hwnd', None))):
                    return  # Block all drawing if no source loaded
                
                if self.roi_type == 'polygon':
                    # For polygon, add point on each click
                    frame_x, frame_y = self.parent.map_label_to_frame(x, y) if self.parent else (x, y)
                    self.current_polygon.append((frame_x, frame_y))
                    self.update()
                else:
                    # For rectangle and circle
                    self.drawing = True
                    self.mousePressed.emit(x, y)
                    
                    if self.roi_type == 'rectangle':
                        self.current_rect = [x, y, x, y]
                    elif self.roi_type == 'circle':
                        self.current_circle = [x, y, 0]
                return
                
            # If none of the above modes are active, still emit the signal for parent to handle
            self.mousePressed.emit(x, y)

    def mouseMoveEvent(self, event):
        x, y = event.pos().x(), event.pos().y()
        
        # --- MANUAL LABELING MODE - HIGHEST PRIORITY ---
        if hasattr(self.parent, 'manual_labeling_mode') and self.parent.manual_labeling_mode:
            print(f"DEBUG: Manual labeling mouse move at ({x}, {y})")
            self.mouseMoved.emit(x, y)
            return  # Don't process any other modes
        
        # Emit mouse move signal for other cases too
        self.mouseMoved.emit(x, y)
            
        if event.buttons() & Qt.LeftButton:
            # Handle editing mode
            if self.editing_mode and self.dragging and self.selected_handle:
                self.handle_roi_edit(x, y)
                return
            
            if self.drawing:
                if self.roi_type == 'rectangle' and self.current_rect:
                    self.current_rect[2] = x
                    self.current_rect[3] = y
                elif self.roi_type == 'circle' and self.current_circle:
                    dx = x - self.current_circle[0]
                    dy = y - self.current_circle[1]
                    radius = int(math.sqrt(dx*dx + dy*dy))
                    self.current_circle[2] = radius
                    
                self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            x, y = event.pos().x(), event.pos().y()
            
            # --- MANUAL LABELING MODE - HIGHEST PRIORITY ---
            if hasattr(self.parent, 'manual_labeling_mode') and self.parent.manual_labeling_mode:
                print(f"DEBUG: Manual labeling mouse release at ({x}, {y})")
                self.mouseReleased.emit(x, y)
                return  # Don't process any other modes
            
            if self.editing_mode and self.dragging:
                self.dragging = False
                self.selected_handle = None
                return
                
            if self.drawing:
                self.drawing = False
                self.mouseReleased.emit(x, y)
                return
                
            # If none of the above modes are active, still emit the signal
            self.mouseReleased.emit(x, y)
            
        elif event.button() == Qt.RightButton:
            x, y = event.pos().x(), event.pos().y()
            
            # --- MANUAL LABELING MODE - HIGHEST PRIORITY ---
            if hasattr(self.parent, 'manual_labeling_mode') and self.parent.manual_labeling_mode:
                print(f"DEBUG: Manual labeling right click at ({x}, {y})")
                self.rightClicked.emit(x, y)
                return  # Don't process any other modes
                
            self.rightClicked.emit(x, y)

    def paintEvent(self, event):
        super().paintEvent(event)
        
        painter = QPainter(self)
        
        # Draw editing ROI with handles
        if self.editing_mode and self.editing_roi:
            self.draw_editing_roi(painter)
        
        # Draw current drawing
        if self.current_rect or self.current_circle or self.current_polygon:
            pen = QPen(QColor(255, 0, 0), 2)
            painter.setPen(pen)
            
            # Draw current rectangle
            if self.current_rect:
                x1, y1, x2, y2 = self.current_rect
                painter.drawRect(min(x1, x2), min(y1, y2), abs(x2-x1), abs(y2-y1))
                
            # Draw current circle
            if self.current_circle:
                x, y, radius = self.current_circle
                painter.drawEllipse(x - radius, y - radius, radius * 2, radius * 2)
                
            # Draw current polygon
            if self.current_polygon:
                # Convert frame coordinates back to label coordinates for drawing
                label_points = []
                for frame_x, frame_y in self.current_polygon:
                    if self.parent and hasattr(self.parent, 'map_frame_to_label'):
                        label_x, label_y = self.parent.map_frame_to_label(frame_x, frame_y)
                        label_points.append((label_x, label_y))
                    else:
                        label_points.append((frame_x, frame_y))
                
                # Draw lines between points (only if we have more than 1 point)
                if len(label_points) > 1:
                    for i in range(len(label_points) - 1):
                        x1, y1 = label_points[i]
                        x2, y2 = label_points[i + 1]
                        painter.drawLine(x1, y1, x2, y2)
                    
                # Draw all points (including the first single point)
                brush = QBrush(QColor(255, 0, 0))
                painter.setBrush(brush)
                for x, y in label_points:
                    painter.drawEllipse(x-4, y-4, 8, 8)
    
    def draw_editing_roi(self, painter):
        """Draw the ROI being edited with handles"""
        if not self.editing_roi:
            return
            
        # Use blue color for editing
        pen = QPen(QColor(0, 0, 255), 2)
        painter.setPen(pen)
        
        roi_type = self.editing_roi.get('type', 'rectangle')
        
        if roi_type == 'rectangle':
            # Convert frame coordinates to label coordinates
            if self.parent and hasattr(self.parent, 'map_frame_to_label'):
                x1, y1 = self.parent.map_frame_to_label(self.editing_roi['x1'], self.editing_roi['y1'])
                x2, y2 = self.parent.map_frame_to_label(self.editing_roi['x2'], self.editing_roi['y2'])
            else:
                x1, y1 = self.editing_roi['x1'], self.editing_roi['y1']
                x2, y2 = self.editing_roi['x2'], self.editing_roi['y2']
            
            # Draw rectangle
            painter.drawRect(min(x1, x2), min(y1, y2), abs(x2-x1), abs(y2-y1))
            
        elif roi_type == 'circle':
            # Convert frame coordinates to label coordinates
            if self.parent and hasattr(self.parent, 'map_frame_to_label'):
                center_x, center_y = self.parent.map_frame_to_label(self.editing_roi['center_x'], self.editing_roi['center_y'])
                # Scale radius
                label_w = self.width()
                label_h = self.height()
                if hasattr(self.parent, 'frame_width') and hasattr(self.parent, 'frame_height'):
                    x_ratio = label_w / self.parent.frame_width if self.parent.frame_width > 0 else 1
                    y_ratio = label_h / self.parent.frame_height if self.parent.frame_height > 0 else 1
                    radius = int(self.editing_roi['radius'] * min(x_ratio, y_ratio))
                else:
                    radius = self.editing_roi['radius']
            else:
                center_x, center_y = self.editing_roi['center_x'], self.editing_roi['center_y']
                radius = self.editing_roi['radius']
            
            # Draw circle
            painter.drawEllipse(center_x - radius, center_y - radius, radius * 2, radius * 2)
            
        elif roi_type == 'polygon':
            if 'points' in self.editing_roi:
                # Convert frame coordinates to label coordinates
                label_points = []
                for frame_x, frame_y in self.editing_roi['points']:
                    if self.parent and hasattr(self.parent, 'map_frame_to_label'):
                        label_x, label_y = self.parent.map_frame_to_label(frame_x, frame_y)
                        label_points.append((label_x, label_y))
                    else:
                        label_points.append((frame_x, frame_y))
                
                # Draw polygon lines
                for i in range(len(label_points)):
                    x1, y1 = label_points[i]
                    x2, y2 = label_points[(i + 1) % len(label_points)]
                    painter.drawLine(x1, y1, x2, y2)
        
        # Draw handles
        self.draw_handles(painter)

    def draw_handles(self, painter):
        """Draw interactive handles for editing"""
        if not self.handles:
            return
            
        # Handle colors
        handle_brush = QBrush(QColor(0, 0, 255))
        handle_pen = QPen(QColor(255, 255, 255), 1)
        
        painter.setPen(handle_pen)
        painter.setBrush(handle_brush)
        
        half_size = self.handle_size // 2
        for handle in self.handles:
            x, y = handle['pos']
            
            # Draw different shapes for different handle types
            if handle['type'] == 'corner':
                # Square handles for corners
                painter.drawRect(x - half_size, y - half_size, self.handle_size, self.handle_size)
            elif handle['type'] == 'edge':
                # Rectangle handles for edges
                if handle['index'] in [4, 6]:  # Top/bottom edges
                    painter.drawRect(x - half_size, y - 2, self.handle_size, 4)
                else:  # Left/right edges
                    painter.drawRect(x - 2, y - half_size, 4, self.handle_size)
            else:
                # Circle handles for others
                painter.drawEllipse(x - half_size, y - half_size, self.handle_size, self.handle_size)
    
    def update_rois(self, rois):
        """Update the ROIs and refresh the display"""
        self.rois = rois
        self.update()
    
    def handle_roi_edit(self, x, y):
        """Handle smooth ROI editing based on the selected handle"""
        if not self.selected_handle or not self.editing_roi:
            return
            
        handle_type = self.selected_handle['type']
        handle_index = self.selected_handle['index']
        
        # Convert label coordinates to frame coordinates
        if self.parent and hasattr(self.parent, 'map_label_to_frame'):
            frame_x, frame_y = self.parent.map_label_to_frame(x, y)
        else:
            frame_x, frame_y = x, y
            
        roi_type = self.editing_roi.get('type', 'rectangle')
        
        if roi_type == 'rectangle':
            if handle_type == 'corner':
                self.handle_rectangle_corner(handle_index, frame_x, frame_y)
            elif handle_type == 'edge':
                self.handle_rectangle_edge(handle_index, frame_x, frame_y)
            elif handle_type == 'move':
                self.handle_rectangle_move(frame_x, frame_y)
                
        elif roi_type == 'circle':
            if handle_type == 'center':
                self.editing_roi['center_x'] = frame_x
                self.editing_roi['center_y'] = frame_y
            elif handle_type == 'radius':
                center_x = self.editing_roi['center_x']
                center_y = self.editing_roi['center_y']
                radius = int(math.sqrt((frame_x - center_x)**2 + (frame_y - center_y)**2))
                self.editing_roi['radius'] = max(radius, 5)
            elif handle_type == 'move':
                self.handle_circle_move(frame_x, frame_y)
                
        elif roi_type == 'polygon':
            if handle_type == 'vertex' and 'points' in self.editing_roi:
                if 0 <= handle_index < len(self.editing_roi['points']):
                    self.editing_roi['points'][handle_index] = (frame_x, frame_y)
            elif handle_type == 'move':
                self.handle_polygon_move(frame_x, frame_y)
        
        # Recalculate handles and update display
        self.calculate_handles()
        self.update()

    def handle_rectangle_corner(self, corner_index, frame_x, frame_y):
        """Handle rectangle corner dragging"""
        if corner_index == 0:  # Top-left
            self.editing_roi['x1'] = frame_x
            self.editing_roi['y1'] = frame_y
        elif corner_index == 1:  # Top-right
            self.editing_roi['x2'] = frame_x
            self.editing_roi['y1'] = frame_y
        elif corner_index == 2:  # Bottom-right
            self.editing_roi['x2'] = frame_x
            self.editing_roi['y2'] = frame_y
        elif corner_index == 3:  # Bottom-left
            self.editing_roi['x1'] = frame_x
            self.editing_roi['y2'] = frame_y
        
        # Ensure min/max order
        if self.editing_roi['x1'] > self.editing_roi['x2']:
            self.editing_roi['x1'], self.editing_roi['x2'] = self.editing_roi['x2'], self.editing_roi['x1']
        if self.editing_roi['y1'] > self.editing_roi['y2']:
            self.editing_roi['y1'], self.editing_roi['y2'] = self.editing_roi['y2'], self.editing_roi['y1']

    def handle_rectangle_edge(self, edge_index, frame_x, frame_y):
        """Handle rectangle edge dragging"""
        if edge_index == 4:  # Top edge
            self.editing_roi['y1'] = frame_y
        elif edge_index == 5:  # Right edge
            self.editing_roi['x2'] = frame_x
        elif edge_index == 6:  # Bottom edge
            self.editing_roi['y2'] = frame_y
        elif edge_index == 7:  # Left edge
            self.editing_roi['x1'] = frame_x

    def handle_rectangle_move(self, frame_x, frame_y):
        """Handle moving entire rectangle"""
        if self.drag_start_pos:
            # Calculate delta from drag start
            start_label_x, start_label_y = self.drag_start_pos
            if self.parent and hasattr(self.parent, 'map_label_to_frame'):
                start_frame_x, start_frame_y = self.parent.map_label_to_frame(start_label_x, start_label_y)
            else:
                start_frame_x, start_frame_y = start_label_x, start_label_y
                
            dx = frame_x - start_frame_x
            dy = frame_y - start_frame_y
            
            # Get current dimensions
            width = self.editing_roi['x2'] - self.editing_roi['x1']
            height = self.editing_roi['y2'] - self.editing_roi['y1']
            
            # Update position
            self.editing_roi['x1'] = start_frame_x - width/2 + dx
            self.editing_roi['y1'] = start_frame_y - height/2 + dy
            self.editing_roi['x2'] = self.editing_roi['x1'] + width
            self.editing_roi['y2'] = self.editing_roi['y1'] + height

    def handle_circle_move(self, frame_x, frame_y):
        """Handle moving entire circle"""
        self.editing_roi['center_x'] = frame_x
        self.editing_roi['center_y'] = frame_y

    def handle_polygon_move(self, frame_x, frame_y):
        """Handle moving entire polygon"""
        if self.drag_start_pos and 'points' in self.editing_roi:
            start_label_x, start_label_y = self.drag_start_pos
            if self.parent and hasattr(self.parent, 'map_label_to_frame'):
                start_frame_x, start_frame_y = self.parent.map_label_to_frame(start_label_x, start_label_y)
            else:
                start_frame_x, start_frame_y = start_label_x, start_label_y
                
            dx = frame_x - start_frame_x
            dy = frame_y - start_frame_y
            
            # Move all points by the delta
            for i, (px, py) in enumerate(self.editing_roi['points']):
                self.editing_roi['points'][i] = (px + dx, py + dy)