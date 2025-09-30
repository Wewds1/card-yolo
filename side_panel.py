import os
import cv2
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                               QTreeWidget, QTreeWidgetItem, QPushButton, 
                               QGroupBox, QMessageBox)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QIcon, QPixmap, QPainter, QBrush

class SidePanel(QWidget):
    # Signals for communication with main window
    editRoiRequested = Signal(int)  # ROI index
    deleteRoiRequested = Signal(int)  # ROI index
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(300)
        self.init_ui()
        
    def init_ui(self):
        """Initialize the side panel UI"""
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)
        
        # Title
        title = QLabel("Video & ROI Manager")
        title.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Video Info Section
        self.video_group = self.create_video_info_section()
        layout.addWidget(self.video_group)
        
        # ROI Management Section
        self.roi_group = self.create_roi_section()
        layout.addWidget(self.roi_group)
        
        # ROI Controls Section (ADD THIS)
        roi_controls = self.create_roi_controls()
        layout.addWidget(roi_controls)
        
        # Stretch to push everything to top
        layout.addStretch()
        
    def create_video_info_section(self):
        """Create video information section"""
        group = QGroupBox("Video Information")
        group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        layout = QVBoxLayout(group)
        
        # Video status
        self.video_status_label = QLabel("No video loaded")
        self.video_status_label.setWordWrap(True)
        self.video_status_label.setStyleSheet("""
            QLabel {
                background-color: #f0f0f0;
                border: 1px solid #ccc;
                padding: 8px;
                border-radius: 4px;
            }
        """)
        layout.addWidget(self.video_status_label)
        
        # Video details
        self.video_details = QLabel("Duration: --\nFrames: --\nFPS: --")
        self.video_details.setWordWrap(True)
        self.video_details.setStyleSheet("""
            QLabel {
                background-color: #f9f9f9;
                border: 1px solid #ddd;
                padding: 6px;
                border-radius: 4px;
                font-size: 9pt;
            }
        """)
        layout.addWidget(self.video_details)
        
        return group
        
    def create_roi_section(self):
        """Create ROI management section"""
        group = QGroupBox("ROI Management")
        group.setFont(QFont("Arial", 10, QFont.Weight.Bold))
        layout = QVBoxLayout(group)
        
        # ROI count label
        self.roi_count_label = QLabel("ROIs: 0")
        self.roi_count_label.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        layout.addWidget(self.roi_count_label)
        
        # ROI Tree Widget
        self.roi_tree = QTreeWidget()
        self.roi_tree.setHeaderLabels(["Name", "Type"])
        self.roi_tree.setAlternatingRowColors(True)
        self.roi_tree.setMaximumHeight(200)
        self.roi_tree.itemDoubleClicked.connect(self.on_roi_double_clicked)
        layout.addWidget(self.roi_tree)
        
        # ROI action buttons
        button_layout = QHBoxLayout()
        
        self.edit_roi_btn = QPushButton("Edit")
        self.edit_roi_btn.setMaximumWidth(60)
        self.edit_roi_btn.clicked.connect(self.on_edit_roi_clicked)
        self.edit_roi_btn.setEnabled(False)
        
        self.delete_roi_btn = QPushButton("Delete")
        self.delete_roi_btn.setMaximumWidth(60)
        self.delete_roi_btn.clicked.connect(self.on_delete_roi_clicked)
        self.delete_roi_btn.setEnabled(False)
        
        button_layout.addWidget(self.edit_roi_btn)
        button_layout.addWidget(self.delete_roi_btn)
        button_layout.addStretch()
        
        layout.addLayout(button_layout)
        
        # Selection handler
        self.roi_tree.itemSelectionChanged.connect(self.on_roi_selection_changed)
        
        return group  # IMPORTANT: Return the group widget!
        
    def update_video_info(self, video_path, cap=None):
        """Update video information display"""
        if video_path:
            is_stream = video_path.startswith('rtsp://') or video_path.startswith('rtp://')

            if is_stream:
                # Handle RTSP/RTP streams
                stream_name = video_path.split('/')[-1] if '/' in video_path else video_path 
                if len(stream_name) > 30:
                    stream_name = stream_name[:17] + '...'
                self.video_status_label.setText(f"🔴 Live Stream: {stream_name}")
                self.video_status_label.setStyleSheet("""
                    QLabel {
                        background-color: #fff3cd;
                        border: 1px solid #ffeeba;
                        color: #856404;
                        padding: 8px;
                        border-radius: 4px;
                        font-weight: bold;                       
                    }
                """)

                if cap and cap.isOpened():
                    try:
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                        self.video_details.setText(
                            f"📡 LIVE STREAM\n"
                            f"Resolution: {width}x{height}\n"
                            f"FPS: {fps:.1f}\n"
                            f"Status: Connected"
                        )
                    except Exception as e:
                        print(f"Error getting stream info: {e}")
                        self.video_details.setText(
                            f"📡 LIVE STREAM\n"
                            f"Resolution: --\n"
                            f"FPS: --\n"
                            f"Status: Connected"
                        )
                else: 
                    self.video_details.setText(
                        f"📡 LIVE STREAM\n"
                        f"Resolution: --\n"
                        f"FPS: --\n"
                        f"Status: Connecting..."
                    )
            else:
                # Handle regular video files
                filename = os.path.basename(video_path)
                self.video_status_label.setText(f"✅ Loaded: {filename}")
                self.video_status_label.setStyleSheet("""
                    QLabel {
                        background-color: #d4edda;
                        border: 1px solid #c3e6cb;
                        color: #155724;
                        padding: 8px;
                        border-radius: 4px;
                    }
                """)
                
                if cap and cap.isOpened():
                    try:
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        duration = total_frames / fps if fps > 0 else 0

                        self.video_details.setText(
                            f"Duration: {duration:.1f} sec\n"
                            f"Frames: {total_frames}\n"
                            f"FPS: {fps:.1f}"
                        )
                    except Exception as e:
                        print(f"Error getting video info: {e}")
                        self.video_details.setText("Duration: --\nFrames: --\nFPS: --")
                else:
                    self.video_details.setText("Duration: --\nFrames: --\nFPS: --")
        else:
            self.video_status_label.setText("No video loaded")
            self.video_status_label.setStyleSheet("""
                QLabel {
                    background-color: #f8d7da;
                    border: 1px solid #f5c6cb;
                    color: #721c24;
                    padding: 8px;
                    border-radius: 4px;
                }
            """)
            self.video_details.setText("Duration: --\nFrames: --\nFPS: --")
            
    def update_roi_list(self, rois):
        """Update the ROI list display"""
        self.roi_tree.clear()
        self.roi_count_label.setText(f"ROIs: {len(rois)}")
        
        for i, roi in enumerate(rois):
            item = QTreeWidgetItem()
            item.setText(0, roi['name'])
            item.setText(1, roi.get('type', 'rectangle').capitalize())
            
            # Store ROI index in the item
            item.setData(0, Qt.UserRole, i)
            
            # Add type-specific styling
            roi_type = roi.get('type', 'rectangle')
            if roi_type == 'rectangle':
                item.setIcon(0, self.get_icon_for_type('rectangle'))
            elif roi_type == 'circle':
                item.setIcon(0, self.get_icon_for_type('circle'))
            elif roi_type == 'polygon':
                item.setIcon(0, self.get_icon_for_type('polygon'))
                
            self.roi_tree.addTopLevelItem(item)
            
        # Resize columns to content
        self.roi_tree.resizeColumnToContents(0)
        self.roi_tree.resizeColumnToContents(1)
        
    def get_icon_for_type(self, roi_type):
        """Get icon for ROI type"""
        from PySide6.QtCore import QPoint
        
        # Create simple colored squares as icons
        pixmap = QPixmap(16, 16)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        
        if roi_type == 'rectangle':
            painter.setBrush(QBrush(Qt.green))
            painter.drawRect(2, 2, 12, 12)
        elif roi_type == 'circle':
            painter.setBrush(QBrush(Qt.blue))
            painter.drawEllipse(2, 2, 12, 12)
        elif roi_type == 'polygon':
            painter.setBrush(QBrush(Qt.red))
            # Fix: Create QPoint objects for polygon drawing
            points = [
                QPoint(8, 2),   # Top
                QPoint(14, 8),  # Right
                QPoint(8, 14),  # Bottom
                QPoint(2, 8)    # Left
            ]
            painter.drawPolygon(points)
            
        painter.end()
        return QIcon(pixmap)
        
    def on_roi_selection_changed(self):
        """Handle ROI selection change"""
        selected_items = self.roi_tree.selectedItems()
        has_selection = len(selected_items) > 0
        
        self.edit_roi_btn.setEnabled(has_selection)
        self.delete_roi_btn.setEnabled(has_selection)
        
    def on_roi_double_clicked(self, item, column):
        """Handle ROI double-click (edit)"""
        roi_index = item.data(0, Qt.UserRole)
        if roi_index is not None:
            self.editRoiRequested.emit(roi_index)
            
    def on_edit_roi_clicked(self):
        """Handle edit ROI button click"""
        selected_items = self.roi_tree.selectedItems()
        if selected_items:
            roi_index = selected_items[0].data(0, Qt.UserRole)
            if roi_index is not None:
                self.editRoiRequested.emit(roi_index)
                
    def on_delete_roi_clicked(self):
        """Handle delete ROI button click"""
        selected_items = self.roi_tree.selectedItems()
        if selected_items:
            roi_index = selected_items[0].data(0, Qt.UserRole)
            if roi_index is not None:
                self.deleteRoiRequested.emit(roi_index)
                
    def get_selected_roi(self):
        """Get the currently selected ROI index"""
        selected_items = self.roi_tree.selectedItems()
        if selected_items:
            return selected_items[0].data(0, Qt.UserRole)
        return None
    
    def create_roi_controls(self):
        """Create ROI control buttons for the side panel"""
        roi_controls_group = QGroupBox("ROI Controls")
        roi_controls_group.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        roi_controls_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #28a745;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 5px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px 0 4px;
            }
        """)
        
        roi_layout = QVBoxLayout(roi_controls_group)
        roi_layout.setContentsMargins(5, 5, 5, 5)
        roi_layout.setSpacing(3)
        
        # ROI control buttons
        roi_buttons = [
            ("Upload ROI", "#6c757d", "Load ROIs from file"),
            ("Add ROI", "#28a745", "Add new ROI"),
            ("Edit ROI", "#007bff", "Edit existing ROI"), 
            ("Save ROI", "#17a2b8", "Save ROIs to file"),
            ("Delete ROI", "#dc3545", "Delete an ROI"),
        ]
        
        # Store button references for connecting signals
        self.roi_buttons = {}
        
        for text, color, tooltip in roi_buttons:
            button = QPushButton(text)
            button.setToolTip(tooltip)
            button.setFixedHeight(25)
            button.setStyleSheet(f"""
                QPushButton {{
                    background-color: {color};
                    color: white;
                    border: none;
                    border-radius: 3px;
                    font-size: 9px;
                    font-weight: bold;
                    padding: 2px;
                    margin: 1px;
                }}
                QPushButton:hover {{
                    background-color: {self.darken_color(color)};
                }}
                QPushButton:pressed {{
                    background-color: {self.darken_color(color, 0.7)};
                }}
            """)
            
            # Store button reference
            self.roi_buttons[text] = button
            roi_layout.addWidget(button)
        
        return roi_controls_group

    def darken_color(self, hex_color, factor=0.8):
        """Darken a hex color for hover effects"""
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        darkened = tuple(int(c * factor) for c in rgb)
        return f"#{darkened[0]:02x}{darkened[1]:02x}{darkened[2]:02x}"