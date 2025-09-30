import cv2
import sys
import os
import time
import copy
import numpy as np
from datetime import datetime
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import logging
from PySide6.QtWidgets import QApplication, QGroupBox, QFileDialog, QMessageBox, QLabel, QMainWindow, QPushButton, QWidget, QVBoxLayout, QScrollArea, QHBoxLayout, QInputDialog, QComboBox, QGridLayout
from PySide6.QtGui import QImage, QPixmap, QFont
from PySide6.QtCore import Qt, QTimer
from ultralytics import YOLO

# Import modules - now they're in the same directory
from blackjack_logic import BlackJackGame
from card_margins import same_position, get_stack_position
from roi_to_label import ClickableLabel
from side_panel import SidePanel
from event_handler import EventHandlers
from screen_stream import list_windows, capture_window
from logging.handlers import RotatingFileHandler

def get_model_path():
    """Get the correct path for the YOLO model with extensive debugging"""
    logger.info("=" * 50)
    logger.debug("Model path detection")
    logger.info("=" * 50)
    
    # Check if running as executable
    if hasattr(sys, '_MEIPASS'):
        logger.info("Running as PyInstaller executable")
        base_path = sys._MEIPASS
        logger.info(f"Base path (_MEIPASS): {base_path}")
        
        # List all files in the base directory
        logger.info("Files in _MEIPASS directory:")
        try:
            for item in os.listdir(base_path):
                logger.info(f"  {item}")
                if item.endswith('.pt'):
                    logger.info(f"^^ FOUND .pt file!")
        except Exception as e:
            logger.error(f"listing _MEIPASS: {e}")
        
        # Try multiple locations
        possible_paths = [
            os.path.join(base_path, 'best.pt'),
            os.path.join(base_path, 'models', 'best.pt'),
            os.path.join(base_path, '_internal', 'best.pt'),
        ]
        
        for path in possible_paths:
            logger.info(f"Trying path: {path}")
            logger.info(f"  Exists: {os.path.exists(path)}")
            if os.path.exists(path):
                logger.info(f"  SUCCESS! Found model at: {path}")
                return path
        
        # If not found, search recursively
        logger.info("Searching recursively for best.pt...")
        for root, dirs, files in os.walk(base_path):
            for file in files:
                if file == 'best.pt':
                    found_path = os.path.join(root, file)
                    logger.info(f"  FOUND: {found_path}")
                    return found_path
        
        logger.error("Model not found in executable!")
        return os.path.join(base_path, 'best.pt')  # Return default even if not found
        
    else:
        logger.info("Running as Python script")
        current_dir = os.path.dirname(os.path.abspath(__file__))
        logger.info(f"Current directory: {current_dir}")
        
        model_path = os.path.join(current_dir, 'best.pt')
        logger.info(f"Looking for: {model_path}")
        logger.info(f"Exists: {os.path.exists(model_path)}")
        
        return model_path


def setup_logging():
    if not os.path.exists('logs'):
        os.makedirs('logs')

    logger = logging.getLogger('BlackJackLogger')
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_formatter = logging.Formatter('%(levelname)s: %(message)s')

    console_handler.setFormatter(console_formatter)

    file_handler = RotatingFileHandler('logs/app.log', maxBytes=5*1024*1024, backupCount=5)
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s')
    file_handler.setFormatter(file_formatter)
    

    error_handler = RotatingFileHandler('logs/errors.log', maxBytes=5*1024*1024, backupCount=3)
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(file_formatter)

    
    debug_handler = RotatingFileHandler('logs/debug.log', maxBytes=5*1024*1024, backupCount=2)
    debug_handler.setLevel(logging.DEBUG)
    debug_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s')
    debug_handler.setFormatter(debug_formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.addHandler(error_handler)
    logger.addHandler(debug_handler)

    return logger

logger = setup_logging()


logger.info("=" * 50)
logger.info("Blackjack Application Starting")
logger.info("=" * 50)


device = 'cuda' if torch.cuda.is_available() else 'cpu'
conf_threshold = 0.80
model = YOLO(get_model_path()).to(device)

if device == 'cuda':
    torch.backends.cudnn.benchmark = True  # Optimize CUDNN

# Set model to eval mode
model.model.eval()

class VideoPlayer(QMainWindow):
    def __init__(self, video_source=None, rois=None):
        super().__init__()
        self.setWindowTitle("Verdin - BlackJack")
        self.setFixedSize(1200, 620) 
        self.windowed_size = (1200, 620)  
        self.cards_counter = {}
        self.winner_count = {}
        self.persistent_cards = {}
        self.rois = rois if rois else []
        self.blackjack_game = BlackJackGame()

        #Card Temporal Data
        self.card_stability_tracker = {}
        self.stability_threshold = 30

        #Round and Game State
        self.total_rounds = 0
        self.round_active = False
        self.is_fullscreen = False


        self.frame_width = None
        self.frame_height = None

        # Video Source
        self.is_playing = False
        self.video_position = 0
        self.total_frames = 0
        self._hand_complete_frames = 0
        
        # Card Detection Stability
        self._frames_without_cards = 0
        self._frames_threshold = 30  
        self._last_card_detection = False

        self.manual_labels = []  
        self.capture_mode = False
        self.capture_hwnd = None
        self.capture_title = None

        self.data_collection_interval = 60  # Save every 60 frames
        self.data_collection_counter = 0
        self.current_frame_number = 0
        self.video_name = "unknown"  # Will be set when video load

        # Initialize ROI-related attributes
        self.roi_drawing_mode = False
        self.current_roi_start = None
        self.roi_editing_mode = False
        self.selected_roi_index = -1
        self.dragging_handle = False
        self.handle_index = -1

        # Initialize manual labeling attributes
        self.manual_labeling_mode = False
        self.manual_box_start = None
        self.manual_box_current = None
        self.manual_labels = []  # Store manual labels for export

        # Central Panel - Main Window
        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)
        self.main_layout.setSpacing(2)
        self.main_layout.setContentsMargins(2,2,2,2)

        # Left Side Panel - ROIs management
        self.side_panel = SidePanel(self)
        self.side_panel.editRoiRequested.connect(self.edit_roi_by_name)
        self.side_panel.deleteRoiRequested.connect(self.delete_roi_by_name)

        # Connect ROI button signals
        if hasattr(self.side_panel, 'roi_buttons'):
            self.side_panel.roi_buttons["Upload ROI"].clicked.connect(self.upload_roi_file)
            self.side_panel.roi_buttons["Add ROI"].clicked.connect(self.add_roi)
            self.side_panel.roi_buttons["Edit ROI"].clicked.connect(self.edit_roi)
            self.side_panel.roi_buttons["Save ROI"].clicked.connect(self.save_roi)
            self.side_panel.roi_buttons["Delete ROI"].clicked.connect(self.delete_roi)

        self.main_layout.addWidget(self.side_panel)

        # Center Widget - Video and Controls
        self.center_widget = QWidget(self)
        self.center_layout = QVBoxLayout(self.center_widget)
        self.main_layout.addWidget(self.center_widget)
        self.center_layout.setSpacing(2)
        self.center_layout.setContentsMargins(0,0,0,0)

        # Video Display Area
        self.video_layout = QHBoxLayout()
        self.video_layout.setSpacing(0)
        self.video_layout.setContentsMargins(0,0,0,0)
        self.label = ClickableLabel(self)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setMinimumSize(640, 480)
        self.label.setStyleSheet("""QLabel {
                                 border: 1px solid #dee2e6;
                                 background-color: #ffffff;}""")
        self.label.mousePressed.connect(self.on_mouse_press)
        self.label.mouseReleased.connect(self.on_mouse_release)
        self.label.rightClicked.connect(self.on_right_click)
        self.label.mouseMoved.connect(self.on_mouse_move)  # Connect mouse move
        self.video_layout.addWidget(self.label, alignment=Qt.AlignCenter)
        self.center_layout.addLayout(self.video_layout) 

        # Initialize event handler AFTER label is created
        self.event_handler = EventHandlers(self) 

        self.media_controls = self.create_media_controls()
        self.center_layout.addWidget(self.media_controls)

        self.center_layout.addStretch(1) 

        # Control Buttons - Keep only essential ROI buttons
        self.buttons_panel = self.setup_control_buttons()
        self.center_layout.addWidget(self.buttons_panel, alignment = Qt.AlignBottom)

        # Open Video File button
        self.open_button = QPushButton("Open Video File", self)
        self.open_button.clicked.connect(self.open_file)
        self.open_button.setFixedHeight(30)
        self.open_button.setStyleSheet("""
        QPushButton {
            background-color: #fd7e14;
            color: white;
            border: none;
            border-radius: 4px;
            font-weight: bold;
            font-size: 12px;
        }
        QPushButton:hover {
            background-color: #e76500;
        }
        """)
        self.center_layout.addWidget(self.open_button) 
        
        #Open Live Camera Button
        self.open_live_button = QPushButton("Open Live Camera", self)
        self.open_live_button.clicked.connect(self.open_live_stream)
        self.open_live_button.setFixedHeight(25)
        self.open_live_button.setStyleSheet("""
        QPushButton {
            background-color: #fd7e14;
            color: white;
            border: none;
            border-radius: 4px;
            font-weight: bold;
            font-size: 12px;
        }
        QPushButton:hover {
            background-color: #e76500;
        }
        """)
        self.center_layout.addWidget(self.open_live_button)

        #Open Window Capture Button
        self.open_window_button = QPushButton("Capture Window", self)
        self.open_window_button.clicked.connect(self.open_window_capture)
        self.open_window_button.setFixedHeight(25)
        self.open_window_button.setStyleSheet("""
        QPushButton {
            background-color: #6f42c1;
            color: white;
            border: none;
            border-radius: 4px;
            font-weight: bold;
            font-size: 12px;
        }
        QPushButton:hover {
            background-color: #5a2d91;
        }
        """)
        self.center_layout.addWidget(self.open_window_button) 


        # Right Side Panel - Statistics
        self.stats_panel = self.create_side_panel()
        self.main_layout.addWidget(self.stats_panel)

        
        self.cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)

        self.update_side_panel()
        
        # Initialize manual cards display
        self.update_manual_cards_display()

        if video_source:
            self.load_video(video_source)
    

    def toggle_fullscreen(self):
        if self.is_fullscreen:
            self.exit_fullscreen()
        else:
            self.enter_fullscreen()

    def enter_fullscreen(self):
        if not self.is_fullscreen:
            self.windowed_size = (self.width(), self.height())
            self.is_fullscreen = True
            self.showFullScreen()
            self.resize_video_for_fullscreen()
            self.update_fullscreen_button_text()
    
    def exit_fullscreen(self):
        if self.is_fullscreen:
            self.is_fullscreen = False
            self.showNormal()
            self.resize(*self.windowed_size)
            self.resize_video_for_normal()
            self.update_fullscreen_button_text()

    def resize_video_for_fullscreen(self):
        screen = QApplication.primaryScreen()
        screen_size = screen.size()
        screen_width = screen_size.width()
        screen_height = screen_size.height()


        available_width = screen_width - 440
        available_height = screen_height - 150

        available_wdith = max(800, available_width)
        available_height = max(600, available_height)

        self.label.setMinimumSize(available_width, available_height)

    def resize_video_for_normal(self):
        self.label.setMinimumSize(640, 480)


    def resizeEvent(self, event):
        super().resizeEvent(event)

        if self.is_fullscreen:
            current_width = self.width()
            current_height = self.height()

            video_width = current_width - 440
            video_height = current_height - 150

            video_width = max(640, video_width)
            video_height = max(480, video_height)

            self.label.setMinimumSize(video_width, video_height)

    def update_frame(self):
        logger.debug("update_frame called")
        frame_start_time = time.time()
        # Handle window capture mode
        if getattr(self, 'capture_mode', False) and hasattr(self, 'capture_hwnd'):
        

            frame = capture_window(self.capture_hwnd)
            
            if frame is None:
                logger.debug("Failed to capture window")
                # Don't show popup every frame failure - just log it
                if not hasattr(self, '_capture_failures'):
                    self._capture_failures = 0
                self._capture_failures += 1
                
                if self._capture_failures > 10:  # Only show warning after multiple failures
                    QMessageBox.warning(self, "Capture Error", "Window capture failed multiple times. Stopping capture.")
                    self.pause_video()
                    self._capture_failures = 0
                return
            
            if hasattr(self, '_capture_failures'):
                self._capture_failures = 0

            if hasattr(self, 'capture_resize_factor') and self.capture_resize_factor < 1.0:
                new_width = int(frame.shape[1] * self.capture_resize_factor)
                new_height = int(frame.shape[0] * self.capture_resize_factor)
                frame = cv2.resize(frame, (new_width, new_height))\
                

          
            # Store frame dimensions BEFORE processing
            self.frame_height, self.frame_width = frame.shape[:2]
            # Continue with existing YOLO processing
            self.process_frame_with_yolo(frame)

            frame_time = time.time() - frame_start_time
            if frame_time > 1.0:
                logger.debug(f" Frame processing took {frame_time:.2f}s")
            return
        
        # Handle regular video/camera capture
        logger.debug("Regular video capture mode")
        if not self.cap:
            logger.debug("No capture object")
            return
            
        ret, frame = self.cap.read()
        if not ret:

            if self.total_frames != float('inf'):
                current_frame = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
                if current_frame >= self.total_frames -1 :
                    self.pause_video()
                    QMessageBox.information(self, "Video Completed", f"Video Playback Completed! \n\n Video: {getattr(self, 'current_video_source', 'Unknown')}\n Cards Detected: {sum(self.cards_counter.values()) if self.cards_counter else 0}\n" )

            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return

        # Store frame dimensions BEFORE processing
        self.frame_height, self.frame_width = frame.shape[:2]
        
        # Continue with existing YOLO processing
        self.process_frame_with_yolo(frame)

    def setup_screen_captureself(self):
        self.capture_width = 1280


    def check_card_stability(self, detected_cards):
        pass

    def open_window_capture(self):
        """Start window capture mode"""
        logger.debug("Starting window capture...")
        self.reset_all_modes()
        self.clear_old_session_data()
        # Get available windows - use list_windows directly
        windows = list_windows()


        if not windows:
            QMessageBox.warning(self, "No Windows", "No visible windows found.")
            return
        # Filter out empty titles and create selection dialog
        filtered_windows = [(hwnd, title) for hwnd, title in windows if title.strip()]
        window_titles = [title for hwnd, title in filtered_windows]
        logger.debug(f"Filtered to {len(filtered_windows)} windows")
        
        selected_title, ok = QInputDialog.getItem(
            self, 
            "Select Window to Capture", 
            "Choose a window:", 
            window_titles, 
            0, 
            False
        )
        
        if not ok or not selected_title:
            logger.debug("User cancelled window selection")
            return
        
        self.video_name = f"window_{selected_title.replace(' ', '_').replace('/', '_')}"
        logger.debug(f"User selected: {selected_title}")
        
        # Find the corresponding hwnd
        selected_hwnd = None
        for hwnd, title in filtered_windows:
            if title == selected_title:
                selected_hwnd = hwnd
                break
        
        if not selected_hwnd:
            logger.debug("Could not find HWND for selected window")
            QMessageBox.warning(self, "Error", "Could not find selected window.")
            return
        
        logger.debug(f"Found HWND: {selected_hwnd}")
        
        try:
            # Release any existing capture
            if self.cap:
                logger.debug("Releasing existing video capture")
                self.cap.release()
                self.cap = None
            
            # Set up window capture mode
            self.capture_mode = True
            self.capture_hwnd = selected_hwnd
            self.capture_title = selected_title
            logger.debug(f"Set capture_mode=True, hwnd={selected_hwnd}")

            #Capture Optimization 
            self.capture_fps_target = 30
            self.capture_resize_factor = 1.0
            
            test_frame = capture_window(selected_hwnd)
            if test_frame is None:
                raise Exception("Could not capture the selected window")
            
            self.frame_height, self.frame_width = test_frame.shape[:2]
            self.original_capture_height, self.original_capture_width = test_frame.shape[:2]
            if self.frame_width > 1920 or self.frame_height > 1080:
                self.capture_resize_factor = min(1920 / self.frame_width, 1080 / self.frame_height)
                logger.debug(f"Resizing capture by factor {self.capture_resize_factor:.2f}")
                
                # Calculate resized dimensions
                resized_width = int(self.original_capture_width * self.capture_resize_factor)
                resized_height = int(self.original_capture_height * self.capture_resize_factor)
                
                # Store the FINAL frame dimensions that will be used
                self.frame_height, self.frame_width = resized_height, resized_width
            else:
                # No resizing needed
                self.capture_resize_factor = 1.0
                self.frame_height, self.frame_width = self.original_capture_height, self.original_capture_width
            
            
            # Update video info panel
            self.side_panel.update_video_info(f"Window: {selected_title}", None)
            
            # Set infinite frames for live capture
            self.total_frames = float('inf')
            
            # Reset playback state
            self.is_playing = False
            if hasattr(self, 'play_pause_button'):
                self.play_pause_button.setText("▶")
                self.play_pause_button.setToolTip("Play")

            # Clear ROIs for new capture
            self.rois = []
            
            # Test initial capture
            logger.debug("Testing initial capture...")
            test_frame = capture_window(selected_hwnd)
            logger.debug(f"Test frame result: {test_frame is not None}")
            
            if test_frame is None:
                raise Exception("Could not capture the selected window")
            
            logger.debug(f"Test frame shape: {test_frame.shape}")
            
            # Store frame dimensions
            self.frame_height, self.frame_width = test_frame.shape[:2]
            logger.debug(f"Frame dimensions: {self.frame_width}x{self.frame_height}")
            
            # Display initial frame
            logger.debug("Displaying initial frame...")
            self.display_frame_static(test_frame)
            
            QMessageBox.information(self, "Capture Ready", f"Window capture ready: {selected_title}\nPress Play to start real-time capture")
            
        except Exception as e:
            logger.debug(f"Exception in window capture: {e}")
            QMessageBox.critical(self, "Capture Failed", f"Failed to start window capture:\n{str(e)}")
            # Clean up on failure
            self.capture_mode = False
            if hasattr(self, 'capture_hwnd'):
                delattr(self, 'capture_hwnd')


    def auto_save_training_data(self, frame, detections):
        """Automatically save training data with video_name_cards_frames format"""
        try:
            import os
            from datetime import datetime
            
            # Create training_data directory if it doesn't exist
            training_data_dir = "training_data"
            if not os.path.exists(training_data_dir):
                os.makedirs(training_data_dir)
                os.makedirs(os.path.join(training_data_dir, "images"))
                os.makedirs(os.path.join(training_data_dir, "labels"))
            
            # Generate filename: videoname_cards_frames
            filename = f"{self.video_name}_cards_{self.current_frame_number:06d}"
            
            # Save image
            image_path = os.path.join(training_data_dir, "images", f"{filename}.jpg")
            cv2.imwrite(image_path, frame)
            
            # Save YOLO format annotations
            label_path = os.path.join(training_data_dir, "labels", f"{filename}.txt")
            
            frame_height, frame_width = frame.shape[:2]
            
            with open(label_path, 'w') as f:
                for detection in detections:
                    class_id = detection['class_id']
                    x1, y1, x2, y2 = detection['bbox']
                    
                    # Convert to YOLO format (normalized)
                    center_x = (x1 + x2) / 2.0 / frame_width
                    center_y = (y1 + y2) / 2.0 / frame_height
                    width = (x2 - x1) / frame_width
                    height = (y2 - y1) / frame_height
                    
                    # Write YOLO format: class_id center_x center_y width height
                    f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
            
            
            # Create/update dataset.yaml if needed
            self.create_dataset_yaml_auto(training_data_dir)
            
            return True
            
        except Exception as e:
            logger.error(f"auto-saving training data: {e}")
            return False

    def create_dataset_yaml_auto(self, training_data_dir):
        """Auto-create dataset.yaml file for YOLO training"""
        try:
            import os
            
            yaml_path = os.path.join(training_data_dir, "dataset.yaml")
            
            # Only create if it doesn't exist
            if not os.path.exists(yaml_path):
                yaml_content = f"""# YOLO Dataset Configuration - Auto-generated
    # Generated automatically by Verdin BlackJack

    # Paths (relative to this file)
    path: {os.path.abspath(training_data_dir)}
    train: images
    val: images  # You can split this later

    # Classes
    nc: {len(model.names)}  # number of classes
    names: {list(model.names.values())}  # class names

    # Training command:
    # yolo train data=dataset.yaml model=yolov8n.pt epochs=100 imgsz=640
    """
                
                with open(yaml_path, 'w') as f:
                    f.write(yaml_content)
                    
                logger.info(f"Created dataset.yaml at: {yaml_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"creating dataset.yaml: {e}")
            return False
    def open_live_stream(self):
        self.reset_all_modes()
        self.clear_old_session_data()
        self.capture_mode = False
        if hasattr(self, 'capture_hwnd'):
            delattr(self, 'capture_hwnd')
        if hasattr(self, 'capture_title'):
            delattr(self, 'capture_title')

        rtsp_url, ok = QInputDialog.getText(self, "Live Stream URL", "Enter RTSP URL:", text="rtsp://")

        if not ok or not rtsp_url:
            return
        
        if not (rtsp_url.startswith("rtsp://") or rtsp_url.startswith("http://") or rtsp_url.startswith("https://")):
            QMessageBox.warning(self, "Invalid URL", "Please enter a valid RTSP or HTTP URL.")
            return
        
        QMessageBox.information(self, "Connecting", "Attempting to connect to the live stream...")

        
        try:
            
            if self.cap:
                self.cap.release()
            url_parts = rtsp_url.split('/')
            self.video_name = f"live_stream_{url_parts[-1] if url_parts[-1] else 'camera'}"
            self.cap = cv2.VideoCapture(rtsp_url)

            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ret, frame = self.cap.read()

            if not ret:
                raise Exception("Could not read from the stream")
            
            self.side_panel.update_video_info(rtsp_url, self.cap)

            self.total_frames = float('inf')

            self.is_playing = False

            if hasattr(self, 'play_pause_button'):
                self.play_pause_button.setText("▶")
                self.play_pause_button.setToolTip("Play")

            self.rois = []

            QMessageBox.information(self, "Connected", "Successfully connected to the live stream")

        except Exception as e:
            QMessageBox.critical(self, "Unable to connect to the live stream", str(e))
        

            if self.cap:
                self.cap.release()
                self.cap = None

            

    def create_media_controls(self):
        media_widget = QWidget(self)
        media_widget.setFixedHeight(45)
        media_layout = QHBoxLayout(media_widget)
        media_layout.setSpacing(10)
        media_layout.setContentsMargins(10,5,10,5)

        media_buttons = [
            ("⏮", self.skip_backwards, "#6c757d", "Skip Backwards" ), 
            ("⏪", self.fast_backward, "#6c757d", "Fast Backwards"),
            ("⏸" if self.is_playing else "▶", self.toggle_play_pause, "#28a745", "Play/Pause"),
            ("⏩", self.fast_forward, "#6c757d", "Fast Forwards"),
            ("⏭", self.skip_forwards, "#6c757d", "Skip Forwards"),
            ("⏹", self.stop_video, "#dc3545", "Stop")
        ]

        media_layout.addStretch()

        self.media_buttons_refs = {}

        for symbol, callback, color, tooltip in media_buttons:
            button = QPushButton(symbol, self)
            button.clicked.connect(callback)
            button.setFixedSize(40, 35)  # Increased button size
            button.setToolTip(tooltip)
            button.setStyleSheet(f"""QPushButton {{
                                 background-color: {color};
                                 color: white;
                                 border: none;
                                 border-radius: 6px;
                                 font-size: 14px;
                                 font-weight: bold;
                                 }}
                                 QPushButton:hover {{
                                    background-color: {self.darken_color(color)};
                                 }}
                                 QPushButton:pressed {{
                                    background-color: {self.darken_color(color, 0.7)};
                                 }}""")
            if "Play/Pause" in tooltip:
                self.play_pause_button = button
            
            media_layout.addWidget(button)


        media_layout.addStretch()

        return media_widget
        

    def toggle_play_pause(self):
        # Check if window capture mode is active
        if getattr(self, 'capture_mode', False):
            self.reset_all_modes()
            if self.is_playing:
                self.pause_video()
            else:
                self.play_video()
            return
            
        # Regular video handling
        if not self.cap:
            QMessageBox.warning(self, "Warning", "No video loaded. Please load a video first.")
            return
        
        self.reset_all_modes()
        if self.is_playing:
            self.pause_video()
        else:
            self.play_video()


    def play_video(self):
        
        logger.debug("play_video called")
        logger.debug(f"capture_mode = {getattr(self, 'capture_mode', 'NOT SET')}")
        logger.debug(f"self.cap = {self.cap}")
        
        # Check if we're in window capture mode
        if getattr(self, 'capture_mode', False):
            logger.debug("Starting window capture playback")
            self.reset_all_modes()
            self.is_playing = True
            self.timer.start(30)  # Start timer for window capture
            self.play_pause_button.setText("⏸")
            self.play_pause_button.setToolTip("Pause")
            return
        
        # Regular video capture
        if self.cap:
            logger.debug("Starting regular video playback")
            self.reset_all_modes()
            self.is_playing = True
            self.timer.start(30)
            self.play_pause_button.setText("⏸")
            self.play_pause_button.setToolTip("Pause")
        else:
            logger.debug("No capture source available")


    def pause_video(self):
        self.reset_all_modes()
        self.is_playing = False
        self.timer.stop()
        self.play_pause_button.setText("▶")
        self.play_pause_button.setToolTip("Play")

    def stop_video(self):
        if self.cap:
            self.reset_all_modes()
            self.pause_video()
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.video_position = 0
            self.display_current_frame()



    def fast_forward(self):
        if not self.cap:
            return
        self.reset_all_modes()
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        new_frame = min(current_frame + (30 * fps), self.total_frames - 1)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame)

        if not self.is_playing:
            self.display_current_frame()

    def fast_backward(self):
        if not self.cap:
            return
        self.reset_all_modes()
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        new_frame = max(current_frame  - (30 * fps), 0)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame)

        if not self.is_playing:
            self.display_current_frame()    
    def skip_backwards(self):
        if not self.cap:
            return
        self.reset_all_modes()
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        new_frame = max(current_frame - (10 * fps), 0) 
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame)
        if not self.is_playing:
            self.display_current_frame()

    def skip_forwards(self):
        if not self.cap:
            return
        self.reset_all_modes()
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        new_frame = min(current_frame + (10 * fps), self.total_frames - 1) 
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame)

        if not self.is_playing:
            self.display_current_frame()

    def create_side_panel(self):
        stats_widget = QWidget(self)
        stats_widget.setFixedWidth(220) 
        stats_layout = QVBoxLayout(stats_widget)
        stats_layout.setSpacing(5) 
        stats_layout.setContentsMargins(8, 8, 8, 8)

        # Compact title
        stats_title = QLabel("Game Stats")
        stats_title.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        stats_title.setAlignment(Qt.AlignCenter)
        stats_title.setFixedHeight(20)  
        stats_title.setStyleSheet("""
            QLabel {
                background-color: #495057;
                color: white;
                border-radius: 4px;
                padding: 5px;
            }
        """)
        stats_layout.addWidget(stats_title)

        # REPLACED: Card Statistics Group with Detected Cards Group
        detected_cards_group = QGroupBox("Detected Cards")
        detected_cards_group.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        detected_cards_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #17a2b8;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 5px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                padding: 0 4px 0 4px;
            }
        """)
        detected_cards_group.setFixedHeight(150)
        detected_cards_layout = QVBoxLayout(detected_cards_group)
        detected_cards_layout.setContentsMargins(5, 5, 5, 5)

        # Create table header
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(2, 0, 2, 0)
        header_layout.setSpacing(0)
        
        # Column headers
        card_header = QLabel("Card")
        card_header.setFixedWidth(70)
        card_header.setStyleSheet("""
            QLabel {
                background-color: #495057;
                color: white;
                font-weight: bold;
                font-size: 8px;
                padding: 3px 5px;
                border: 1px solid #343a40;
            }
        """)
        card_header.setAlignment(Qt.AlignCenter)
        
        type_header = QLabel("Type")
        type_header.setFixedWidth(70)
        type_header.setStyleSheet("""
            QLabel {
                background-color: #495057;
                color: white;
                font-weight: bold;
                font-size: 8px;
                padding: 3px 5px;
                border: 1px solid #343a40;
            }
        """)
        type_header.setAlignment(Qt.AlignCenter)
        
        hand_header = QLabel("Hand")
        hand_header.setFixedWidth(70)
        hand_header.setStyleSheet("""
            QLabel {
                background-color: #495057;
                color: white;
                font-weight: bold;
                font-size: 8px;
                padding: 3px 5px;
                border: 1px solid #343a40;
            }
        """)
        hand_header.setAlignment(Qt.AlignCenter)
        
        header_layout.addWidget(card_header)
        header_layout.addWidget(type_header)
        header_layout.addWidget(hand_header)
        header_layout.addStretch()
        
        detected_cards_layout.addWidget(header_widget)

        # Scrollable area for detected cards table
        self.detected_cards_scroll = QScrollArea(self)
        self.detected_cards_scroll.setWidgetResizable(True)
        self.detected_cards_scroll.setFixedHeight(100)
        # FIXED: Use system colors for dark mode compatibility
        self.detected_cards_scroll.setStyleSheet("""
            QScrollArea {
                border: 1px solid palette(mid);
                background-color: palette(base);
                border-radius: 3px;
            }
        """)

        # Container widget for detected cards table rows
        self.detected_cards_container = QWidget()
        self.detected_cards_layout = QVBoxLayout(self.detected_cards_container)
        self.detected_cards_layout.setContentsMargins(0, 0, 0, 0)
        self.detected_cards_layout.setSpacing(0)
        self.detected_cards_layout.setAlignment(Qt.AlignTop)
        
        self.detected_cards_scroll.setWidget(self.detected_cards_container)
        detected_cards_layout.addWidget(self.detected_cards_scroll)
        stats_layout.addWidget(detected_cards_group)

        # Winner Statistics Group
        winner_stats_group = QGroupBox("Winners")
        winner_stats_group.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        winner_stats_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #ffc107;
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
        winner_stats_layout = QVBoxLayout(winner_stats_group)
        winner_stats_layout.setContentsMargins(5, 5, 5, 5)
        winner_stats_group.setFixedHeight(130) 

        self.winner_stats_label = QLabel(self)
        self.winner_stats_label.setWordWrap(True)
        self.winner_stats_label.setText("No winners yet")
        # FIXED: Use system colors for dark mode compatibility
        self.winner_stats_label.setStyleSheet("""
            QLabel {
                background-color: palette(base);
                color: palette(text);
                border: 1px solid palette(mid);
                padding: 5px;
                border-radius: 3px;
                font-size: 9px;
            }
        """)

        self.winner_stats_scroll = QScrollArea(self)
        self.winner_stats_scroll.setWidgetResizable(True)
        self.winner_stats_scroll.setWidget(self.winner_stats_label)
        self.winner_stats_scroll.setFixedHeight(100)
        self.winner_stats_scroll.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: transparent;
            }
        """)
        winner_stats_layout.addWidget(self.winner_stats_scroll)
        stats_layout.addWidget(winner_stats_group)

        # Manual Cards Group
        manual_cards_group = QGroupBox("Manual Cards")
        manual_cards_group.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        manual_cards_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #ff6b6b;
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
        manual_cards_layout = QVBoxLayout(manual_cards_group)
        manual_cards_layout.setContentsMargins(5, 5, 5, 5)
        manual_cards_group.setFixedHeight(130)

        self.manual_cards_label = QLabel(self)
        self.manual_cards_label.setWordWrap(True)
        self.manual_cards_label.setText("No manual cards added")
        # FIXED: Use system colors for dark mode compatibility
        self.manual_cards_label.setStyleSheet("""
            QLabel {
                background-color: palette(base);
                color: palette(text);
                border: 1px solid palette(mid);
                padding: 5px;
                border-radius: 3px;
                font-size: 9px;
            }
        """)

        self.manual_cards_scroll = QScrollArea(self)
        self.manual_cards_scroll.setWidgetResizable(True)
        self.manual_cards_scroll.setWidget(self.manual_cards_label)
        self.manual_cards_scroll.setFixedHeight(100)
        self.manual_cards_scroll.setStyleSheet("""
            QScrollArea {
                border: none;
                background-color: transparent;
            }
        """)
        manual_cards_layout.addWidget(self.manual_cards_scroll)
        stats_layout.addWidget(manual_cards_group)

        # Manual Controls Group (unchanged)
        manual_controls_group = QGroupBox("Manual Controls")
        manual_controls_group.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        manual_controls_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #6f42c1;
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
        manual_controls_layout = QVBoxLayout(manual_controls_group)
        manual_controls_layout.setContentsMargins(5, 5, 5, 5)

        # Manual control buttons
        manual_buttons = [
            ("Start Manual Labeling", self.start_manual_labeling, "#ff6b6b"),
            ("Clear Manual Labels", self.clear_manual_labels, "#ffa500"),
            ("Export Game Logs", self.export_logs, "#28a745"),
            ("Toggle Fullscreen", self.toggle_fullscreen, "#fd7e14"),
        ]

        for text, callback, color in manual_buttons:
            button = QPushButton(text, self)
            button.clicked.connect(callback)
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

            if "fullscreen" in text.lower():
                self.fullscreen_button = button

            manual_controls_layout.addWidget(button)

        stats_layout.addWidget(manual_controls_group)
        
        stats_layout.addStretch()
        return stats_widget
    
    def update_fullscreen_button_text(self):
        if hasattr(self, 'fullscreen_button'):
            if self.is_fullscreen:
                self.fullscreen_button.setText("Exit Fullscreen")
            else:
                self.fullscreen_button.setText("Toggle Fullscreen")
    
    def update_detected_cards_display(self):
        if not self.persistent_cards:
            if self.detected_cards_layout.count() > 1:
                self.clear_detected_cards_layout()
                self.add_empty_state()
            return
        
        sorted_cards = sorted(
            self.persistent_cards.items(),
            key=lambda x: (
                0 if x[1].get('manual_label', False) or x[1].get('manual', False) else 1,
                x[1]['name']
            )
        )
        existing_rows = []
        
        for i in range(self.detected_cards_layout.count() -1):
            item = self.detected_cards_layout.itemAt(i)
            if item and item.widget():
                existing_rows.append(item.widget())


        current_card_count = len(sorted_cards)
        existing_row_count = len(existing_rows)


        if abs(current_card_count - existing_row_count) > 1:
            self.clear_detected_cards_layout()
            self.build_all_card_rows(sorted_cards)
            return
        
        for i, (card_key, card_data) in enumerate(sorted_cards):
            if i < existing_row_count:
                self.update_card_row(existing_rows[i], card_key, card_data)

        while len(existing_rows) > current_card_count:
            excess_row = existing_rows.pop()
            excess_row.setParent(None)
    
    def clear_detected_cards_layout(self):
        for i in reversed(range(self.detected_cards_layout.count())):
            child = self.detected_cards_layout.itemAt(i).widget()
            if child:
                child.setParent(None)

    def add_empty_state(self):
        no_cards_row = QWidget()
        no_cards_layout = QHBoxLayout(no_cards_row)
        no_cards_layout.setContentsMargins(0,0,0,0)

        no_cards_label = QLabel("No cards detected" )
        no_cards_label.setStyleSheet("""
                            Qlabel {
                                     color: #888888;
                                     font-style: italic;
                                     text-align: center;}""")
        no_cards_label.setAlignment(Qt.AlignCenter)
        no_cards_layout.addWidget(no_cards_label)

        self.detected_cards_layout.addWidget(no_cards_row)
        self.detected_cards_layout.addStretch()

    def update_card_row(self, row_widget, card_key, card_data):
        """Update an existing card row without rebuilding"""
        if not row_widget or not hasattr(row_widget, 'layout'):
            return
        
        layout = row_widget.layout()
        if not layout or layout.count() < 3:
            return
        
        # Get the three labels (card, type, hand)
        card_label = layout.itemAt(0).widget()
        type_label = layout.itemAt(1).widget()  
        hand_label = layout.itemAt(2).widget()
        
        if not all([card_label, type_label, hand_label]):
            return
        
        # Update card name (rarely changes)
        card_name = card_data['name']
        if card_label.text() != card_name:
            card_label.setText(card_name)
        
        # Update type and tooltip
        is_manual = card_data.get('manual_label', False) or card_data.get('manual', False)
        confidence = card_data.get('confidence', 0)
        
        if is_manual:
            new_type_text = "Manual"
            new_tooltip = f"Manually labeled card\nPosition: {card_data['position']}"
            new_color = "#c2185b"
            new_bg = "#fce4ec"
        else:
            new_type_text = "Auto"
            stability = card_data.get('stability_score', 0)
            if stability > 0:
                new_tooltip = f"Auto-detected card\nConfidence: {confidence:.2f}\nStability: {stability:.2f}\nPosition: {card_data['position']}"
            else:
                new_tooltip = f"Auto-detected card\nConfidence: {confidence:.2f}\nPosition: {card_data['position']}"
            new_color = "#1976d2"
            new_bg = "#e3f2fd"
        
        # Only update if changed
        if type_label.text() != new_type_text:
            type_label.setText(new_type_text)
            type_label.setToolTip(new_tooltip)
            type_label.setStyleSheet(f"""
                QLabel {{
                    background-color: {new_bg};
                    color: {new_color};
                    font-size: 8px;
                    font-weight: bold;
                    padding: 3px 5px;
                    border: 1px solid #dee2e6;
                    border-top: none;
                    border-left: none;
                }}
            """)
        
        # Update hand assignment
        hand_name = card_data.get('hand', 'No ROI')
        if hand_name is None:
            hand_name = 'No ROI'
        
        display_hand = hand_name if hand_name else 'No ROI'
        truncated_hand = display_hand[:8] if len(display_hand) > 8 else display_hand
        
        if hand_label.text() != truncated_hand:
            hand_label.setText(truncated_hand)
            hand_label.setToolTip(f"Assigned to: {display_hand}")

    def build_all_card_rows(self, sorted_cards):
        """Build all card rows from scratch"""
        for card_key, card_data in sorted_cards:
            self.create_card_table_row(card_key, card_data)
        self.detected_cards_layout.addStretch()

    def create_card_table_row(self, card_key, card_data):
        """Create a table row for a detected card"""
        card_name = card_data['name']
        hand_name = card_data.get('hand', 'No ROI')
        confidence = card_data.get('confidence', 0)
        is_manual = card_data.get('manual_label', False) or card_data.get('manual', False)
        
        # FIXED: Handle None hand_name properly
        if hand_name is None:
            hand_name = 'No ROI'
        
        # Create row widget
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)
        
        # Card name column
        card_label = QLabel(card_name)
        card_label.setFixedWidth(50)
        card_label.setStyleSheet("""
            QLabel {
                background-color: #ffffff;
                color: #333333;
                font-size: 8px;
                font-weight: bold;
                padding: 3px 1px;
                border: 1px solid #dee2e6;
                border-top: none;
            }
        """)
        card_label.setAlignment(Qt.AlignCenter)
        
        # Type column
        if is_manual:
            type_text = "Manual"
            type_color = "#c2185b"
            type_bg = "#fce4ec"
            tooltip = f"Manually labeled card\nPosition: {card_data['position']}"
        else:
            type_text = "Auto"
            type_color = "#1976d2"
            type_bg = "#e3f2fd"
            stability = card_data.get('stability_score', 0)
            if stability > 0:
                tooltip = f"Auto-detected card\nConfidence: {confidence:.2f}\nStability: {stability:.2f}\nPosition: {card_data['position']}"
            else:
                tooltip = f"Auto-detected card\nConfidence: {confidence:.2f}\nPosition: {card_data['position']}"
        
        type_label = QLabel(type_text)
        type_label.setFixedWidth(50)
        type_label.setStyleSheet(f"""
            QLabel {{
                background-color: {type_bg};
                color: {type_color};
                font-size: 8px;
                font-weight: bold;
                padding: 3px 1px;
                border: 1px solid #dee2e6;
                border-top: none;
                border-left: none;
            }}
        """)
        type_label.setAlignment(Qt.AlignCenter)
        type_label.setToolTip(tooltip)
        
        # Hand column - FIXED: Proper None handling
        display_hand = hand_name if hand_name else 'No ROI'
        truncated_hand = display_hand[:8] if len(display_hand) > 8 else display_hand
        
        hand_label = QLabel(truncated_hand)
        hand_label.setFixedWidth(50)
        hand_label.setStyleSheet("""
            QLabel {
                background-color: #ffffff;
                color: #666666;
                font-size: 7px;
                padding: 3px 1px;
                border: 1px solid #dee2e6;
                border-top: none;
                border-left: none;
            }
        """)
        hand_label.setAlignment(Qt.AlignCenter)
        hand_label.setToolTip(f"Assigned to: {display_hand}")
        
        # Add hover effect to entire row
        row_widget.setStyleSheet("""
            QWidget:hover {
                background-color: #f8f9fa;
            }
        """)
        
        # Add columns to row
        row_layout.addWidget(card_label)
        row_layout.addWidget(type_label)
        row_layout.addWidget(hand_label)
        row_layout.addStretch()
        
        # Set fixed height for consistent table appearance
        row_widget.setFixedHeight(15)
        
        self.detected_cards_layout.addWidget(row_widget)
    
    def insert_card_row_at_index(self, index, card_key, card_data):
        """Insert a new card row at specific index"""
        # Remove spacer temporarily
        spacer_item = None
        if self.detected_cards_layout.count() > 0:
            last_item = self.detected_cards_layout.itemAt(self.detected_cards_layout.count() - 1)
            if hasattr(last_item, 'spacerItem') and last_item.spacerItem():
                spacer_item = self.detected_cards_layout.takeAt(self.detected_cards_layout.count() - 1)
        
        # Create new row
        row_widget = self.create_card_table_row_widget(card_key, card_data)
        
        # Insert at correct position
        self.detected_cards_layout.insertWidget(index, row_widget)
        
        # Add spacer back
        if spacer_item:
            self.detected_cards_layout.addItem(spacer_item)
        else:
            self.detected_cards_layout.addStretch()

    def create_card_table_row_widget(self, card_key, card_data):
        """Create a card table row widget that can be updated in place"""
        card_name = card_data['name']
        hand_name = card_data.get('hand', 'No ROI')
        confidence = card_data.get('confidence', 0)
        is_manual = card_data.get('manual_label', False) or card_data.get('manual', False)
        
        # Handle None hand_name properly
        if hand_name is None:
            hand_name = 'No ROI'
        
        # Create row widget
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)
        
        # Card name column
        card_label = QLabel(card_name)
        card_label.setFixedWidth(64)
        card_label.setStyleSheet("""
            QLabel {
                background-color: #ffffff;
                color: #333333;
                font-size: 8px;
                font-weight: bold;
                padding: 3px 5px;
                border: 1px solid #dee2e6;
                border-top: none;
            }
        """)
        card_label.setAlignment(Qt.AlignCenter)
        
        # Type column
        if is_manual:
            type_text = "Manual"
            type_color = "#c2185b"
            type_bg = "#fce4ec"
            tooltip = f"Manually labeled card\nPosition: {card_data['position']}"
        else:
            type_text = "Auto"
            type_color = "#1976d2"
            type_bg = "#e3f2fd"
            stability = card_data.get('stability_score', 0)
            if stability > 0:
                tooltip = f"Auto-detected card\nConfidence: {confidence:.2f}\nStability: {stability:.2f}\nPosition: {card_data['position']}"
            else:
                tooltip = f"Auto-detected card\nConfidence: {confidence:.2f}\nPosition: {card_data['position']}"
        
        type_label = QLabel(type_text)
        type_label.setFixedWidth(64)
        type_label.setStyleSheet(f"""
            QLabel {{
                background-color: {type_bg};
                color: {type_color};
                font-size: 8px;
                font-weight: bold;
                padding: 3px 5px;
                border: 1px solid #dee2e6;
                border-top: none;
                border-left: none;
            }}
        """)
        type_label.setAlignment(Qt.AlignCenter)
        type_label.setToolTip(tooltip)
        
        # Hand column
        display_hand = hand_name if hand_name else 'No ROI'
        truncated_hand = display_hand[:8] if len(display_hand) > 8 else display_hand
        
        hand_label = QLabel(truncated_hand)
        hand_label.setFixedWidth(64)
        hand_label.setStyleSheet("""
            QLabel {
                background-color: #ffffff;
                color: #666666;
                font-size: 7px;
                padding: 3px 2px;
                border: 1px solid #dee2e6;
                border-top: none;
                border-left: none;
            }
        """)
        hand_label.setAlignment(Qt.AlignCenter)
        hand_label.setToolTip(f"Assigned to: {display_hand}")
        
        # Add hover effect to entire row
        row_widget.setStyleSheet("""
            QWidget:hover {
                background-color: #f8f9fa;
            }
        """)
        
        # Add columns to row
        row_layout.addWidget(card_label)
        row_layout.addWidget(type_label)
        row_layout.addWidget(hand_label)
        row_layout.addStretch()
        
        # Set fixed height for consistent table appearance
        row_widget.setFixedHeight(15)
        
        return row_widget

    # REPLACE the old create_card_table_row method with this:
    def create_card_table_row(self, card_key, card_data):
        """Create and add a card table row to the layout"""
        row_widget = self.create_card_table_row_widget(card_key, card_data)
        self.detected_cards_layout.addWidget(row_widget)

    def setup_control_buttons(self):
        # Create a compact widget for essential ROI buttons only
        buttons_widget = QWidget()
        buttons_widget.setFixedHeight(5)  # Back to single row
        # Use horizontal layout for ROI buttons
        self.button_layout = QHBoxLayout(buttons_widget)
        self.button_layout.setSpacing(3)
        self.button_layout.setContentsMargins(5, 5, 5, 5)
        
        # Define essential ROI buttons only
        buttons = [
            ("Upload ROI", self.upload_roi_file, "#6c757d", "Load ROIs from file"),
            ("Add ROI", self.add_roi, "#28a745", "Add new ROI"),
            ("Edit ROI", self.edit_roi, "#007bff", "Edit existing ROI"), 
            ("Save ROI", self.save_roi, "#17a2b8", "Save ROIs to file"),
            ("Delete ROI", self.delete_roi, "#dc3545", "Delete an ROI"),
        ]
        
        # Create compact styled buttons
        for text, callback, color, tooltip in buttons:
            button = QPushButton(text, self)
            button.clicked.connect(callback)
            button.setToolTip(tooltip)
            button.setFixedSize(85, 28)
            button.setStyleSheet(f"""
                QPushButton {{
                    background-color: {color};
                    color: white;
                    border: none;
                    border-radius: 3px;
                    font-size: 9px;
                    font-weight: bold;
                    padding: 0px;
                }}
                QPushButton:hover {{
                    background-color: {self.darken_color(color)};
                }}
                QPushButton:pressed {{
                    background-color: {self.darken_color(color, 0.7)};
                }}
            """)
            
            self.button_layout.addWidget(button)
        
        self.button_layout.addStretch()  # Push buttons to the left
        return buttons_widget

    def darken_color(self, hex_color, factor=0.8):
        """Darken a hex color for hover effects"""
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        darkened = tuple(int(c * factor) for c in rgb)
        return f"#{darkened[0]:02x}{darkened[1]:02x}{darkened[2]:02x}"

    def start_manual_labeling(self):
        """Toggle manual card labeling mode"""
        # Check if ANY capture source is available (video, live stream, or window capture)
        if not (self.cap or (getattr(self, 'capture_mode', False) and getattr(self, 'capture_hwnd', None))):
            QMessageBox.warning(self, "Warning", "No video, live camera, or window capture loaded. Please load a source first.")
            return
        
        self.reset_all_modes()
        # Toggle manual labeling mode
        if self.manual_labeling_mode:
            # Exit manual labeling mode
            self.reset_all_modes()
            QMessageBox.information(self, "Manual Labeling", "Manual labeling mode disabled.")
            return
        
        # Reset all modes before starting manual labeling
        self.reset_all_modes()
        
        self.manual_labeling_mode = True
        
        # Stop video playback during labeling
        if self.is_playing:
            self.pause_video()
            
        # Change border to indicate labeling mode
        self.label.setStyleSheet("border: 3px solid #ff6b6b; background-color: #ffffff;")
        
        QMessageBox.information(
            self, 
            "Manual Labeling Mode", 
            "Manual labeling mode activated!\n\n"
            "• Click and drag to draw bounding box around a card\n"
            "• Release to select the card label from YOLO classes\n"
            "• Press ESCAPE to exit labeling mode\n"
            "• Click 'Start Manual Labeling' again to toggle off\n"
            "• Right-click to cancel current box"
        )

    def add_manual_label(self, x1, y1, x2, y2):
        """Add a manual label with bounding box coordinates"""
        # Handle both regular video capture and window capture
        current_frame = None
        
        if getattr(self, 'capture_mode', False) and hasattr(self, 'capture_hwnd'):
            # Window capture mode
            current_frame = capture_window(self.capture_hwnd)
            if current_frame is None:
                QMessageBox.warning(self, "Warning", "Could not capture current frame from window.")
                return
        elif self.cap:
            # Regular video capture
            ret, current_frame = self.cap.read()
            if not ret:
                QMessageBox.warning(self, "Warning", "Could not capture current frame.")
                return
                
            # Go back one frame since read() advances position
            current_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos - 1)
        else:
            QMessageBox.warning(self, "Warning", "No capture source available.")
            return

        # Select card label from YOLO classes
        card_label, ok = QInputDialog.getText(
            self, 
            "Enter Card Label", 
            "Type the card name (e.g., 'as', '2h', 'kh', 'js'):\n\n"
            "Common format: [rank][symbol]\n"
            "Examples: as, 3d, 4c, 7h, js\n\n"
            "Card name:", 
            text=""
        )
        if not ok or not card_label:
            return
            
        # Ensure coordinates are in correct order
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        # Get frame dimensions for normalization
        if self.frame_width and self.frame_height:
            # Get class ID from YOLO model
            class_id = None
            for id, name in model.names.items():
                if name == card_label:
                    class_id = id
                    break
            
            if class_id is None:
                class_id = 0
                logger.info(f"Warning: Card '{card_label}' not found in model, using default class_id")
            
            # Create manual label entry
            import time
            timestamp = int(time.time())
            
            manual_label = {
                'frame_number': int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) if self.cap else 0,
                'class_id': class_id,
                'class_name': card_label,
                'bbox_pixel': (x1, y1, x2, y2),
                'timestamp': timestamp,
                'image_width': self.frame_width,
                'image_height': self.frame_height
            }
            
            self.manual_labels.append(manual_label)
            
            # Calculate center position for hand assignment
            center_pixel_x = (x1 + x2) // 2
            center_pixel_y = (y1 + y2) // 2
            hand_name = self.assign_card_to_hand(center_pixel_x, center_pixel_y)
            
            # --- NEW: If no ROI, create a default hand or ask user ---
            if not hand_name and not self.rois:
                # Option 1: Create a default "unassigned" hand
                hand_name = "unassigned"
                logger.info(f"No ROIs found, assigning manual card to 'unassigned' hand")
                
            elif not hand_name and self.rois:
                # Option 2: Let user choose which ROI/hand to assign to
                roi_names = [roi['name'] for roi in self.rois]
                roi_names.append("unassigned")  # Add option for no assignment
                
                selected_roi, ok = QInputDialog.getItem(
                    self, 
                    "Assign to Hand", 
                    f"Card '{card_label}' is not in any ROI.\nSelect hand to assign to:",
                    roi_names, 
                    0, 
                    False
                )
                if ok and selected_roi:
                    hand_name = selected_roi
            
            # --- Add to blackjack game (even if hand_name is None) ---
            if hand_name:
                logger.info(f"Adding manual card to blackjack: {card_label} -> {hand_name}")
                self.blackjack_game.add_card_to_hand(hand_name, card_label)
                manual_label['hand'] = hand_name
            else:
                logger.info(f"Manual card {card_label} not assigned to any hand")
                manual_label['hand'] = None
            
            # Update card counter
            self.cards_counter[card_label] = self.cards_counter.get(card_label, 0) + 1
                
            # Add to persistent cards for display
            card_key = f"manual_{timestamp}"
            self.persistent_cards[card_key] = {
                'name': card_label,
                'class_id': class_id,
                'position': (center_pixel_x, center_pixel_y),
                'box': (x1, y1, x2, y2),
                'confidence': 1.0,
                'stack_num': 0,
                'hand': hand_name,
                'manual': True,
                'manual_label': True
            }
            
            # Save image frame
            try:
                import os
                manual_labels_dir = "manual_labels"
                if not os.path.exists(manual_labels_dir):
                    os.makedirs(manual_labels_dir)
                    
                image_filename = f"{manual_labels_dir}/frame_{manual_label['frame_number']}_{timestamp}.jpg"
                cv2.imwrite(image_filename, current_frame)
                manual_label['image_file'] = image_filename
                
                QMessageBox.information(
                    self, 
                    "Label Added", 
                    f"Added manual label: {card_label}\n"
                    f"Frame: {manual_label['frame_number']}\n"
                    f"Hand: {hand_name or 'No ROI'}\n"
                    f"Bounding box: ({x1}, {y1}, {x2}, {y2})\n"
                    f"Image saved: {image_filename}"
                )
            except Exception as e:
                QMessageBox.information(
                    self, 
                    "Label Added", 
                    f"Added manual label: {card_label}\n"
                    f"Frame: {manual_label['frame_number']}\n"
                    f"Hand: {hand_name or 'No ROI'}\n"
                    f"Bounding box: ({x1}, {y1}, {x2}, {y2})\n"
                    f"Note: Could not save image - {str(e)}"
                )
                
            # Update displays
            self.update_manual_cards_display()
            self.display_current_frame()

    def clear_manual_labels(self):
        """Clear all manual labels"""
        self.reset_all_modes()
        if not self.manual_labels and not any(v.get('manual_label', False) for v in self.persistent_cards.values()):
            QMessageBox.information(self, "No Manual Labels", "No manual labels to clear.")
            return
            
        manual_count = len(self.manual_labels)
        manual_cards_count = len([v for v in self.persistent_cards.values() if v.get('manual_label', False)])
        
        reply = QMessageBox.question(
            self, "Clear Manual Labels", 
            f"Are you sure you want to clear:\n"
            f"• {manual_count} manual labels\n"
            f"• {manual_cards_count} manual cards from display?",
            QMessageBox.Yes | QMessageBox.No, 
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            # Remove manual label cards from persistent_cards AND decrease card counter
            manual_keys = [k for k, v in self.persistent_cards.items() if v.get('manual_label', False)]
            for key in manual_keys:
                card_data = self.persistent_cards[key]
                card_name = card_data['name']
                
                # Decrease card counter for manual cards
                if card_name in self.cards_counter:
                    self.cards_counter[card_name] = max(0, self.cards_counter[card_name] - 1)
                    if self.cards_counter[card_name] == 0:
                        del self.cards_counter[card_name]
                
                # Remove from blackjack hands
                hand_name = card_data.get('hand')
                if hand_name and hand_name in self.blackjack_game.hands:
                    # Remove the card from the hand
                    hand = self.blackjack_game.hands[hand_name]
                    # Find and remove the specific card
                    for card in hand.cards[:]:  # Use slice to avoid modification during iteration
                        if str(card).lower() == card_name.lower():
                            hand.cards.remove(card)
                            break
                
                del self.persistent_cards[key]
                
            # Clear manual labels list
            self.manual_labels.clear()
            
            # Update displays
            self.update_manual_cards_display()
            QMessageBox.information(self, "Manual Labels Cleared", f"Cleared {manual_count} manual labels and {manual_cards_count} manual cards.")

    def load_manual_labels(self):
        """Load manual labels from a YOLO format file"""
        self.reset_all_modes()
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Load Manual Labels", "", 
            "Text Files (*.txt);;All Files (*)"
        )
        if not file_name:
            return
            
        try:
            with open(file_name, 'r') as f:
                lines = f.readlines()
                
            loaded_count = 0
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                    
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # Get class name from model if available
                        if hasattr(self, 'model') and hasattr(self.model, 'names') and class_id < len(self.model.names):
                            class_name = self.model.names[class_id]
                        else:
                            class_name = f"class_{class_id}"
                            
                        # Create manual label entry
                        manual_label = {
                            'class_id': class_id,
                            'class_name': class_name,
                            'bbox': [x_center, y_center, width, height],
                            'frame_number': 0,  # Default frame
                            'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S")
                        }
                        
                        self.manual_labels.append(manual_label)
                        loaded_count += 1
                        
                    except (ValueError, IndexError) as e:
                        logger.info(f"Skipping invalid line: {line} - {e}")
                        continue
                        
            if loaded_count > 0:
                self.update_manual_cards_display()
                QMessageBox.information(
                    self, "Manual Labels Loaded", 
                    f"Successfully loaded {loaded_count} manual labels."
                )
            else:
                QMessageBox.warning(
                    self, "No Valid Labels", 
                    "No valid manual labels found in the file."
                )
                
        except Exception as e:
            QMessageBox.critical(
                self, "Error Loading Labels", 
                f"Failed to load manual labels:\n{str(e)}"
            )

    def export_manual_labels(self):
        """Export manual labels in YOLO format"""

        self.reset_all_modes()
        if not self.manual_labels:
            QMessageBox.information(self, "No Manual Labels", "No manual labels to export.")
            return
            
        file_name, _ = QFileDialog.getSaveFileName(self, "Export Manual Labels", "manual_labels.txt", "Text Files (*.txt)")
        if not file_name:
            return
            
        try:
            with open(file_name, 'w', encoding='utf-8') as f:
                f.write("# Manual Labels Export - YOLO Format\n")
                f.write("# Format: class_id center_x center_y width height (normalized)\n")
                f.write("# Image files are saved separately\n\n")
                
                for label in self.manual_labels:
                    # YOLO format: class_id center_x center_y width height
                    class_id = label['class_id']
                    center_x, center_y, width, height = label['bbox_normalized']
                    f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
                    
            # Also save detailed metadata
            metadata_file = file_name.replace('.txt', '_metadata.json')
            import json
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(self.manual_labels, f, indent=2)
                    
            QMessageBox.information(
                self, 
                "Labels Exported", 
                f"Exported {len(self.manual_labels)} manual labels to:\n"
                f"• YOLO format: {file_name}\n"
                f"• Metadata: {metadata_file}"
            )
        except Exception as e:
            QMessageBox.warning(self, "Export Error", f"Error exporting labels: {str(e)}")

    def update_manual_cards_display(self):
        """Update the manual cards display in the right panel - auto-clear when no cards visible"""
        # Get current manual cards that are actually being displayed
        manual_cards = {k: v for k, v in self.persistent_cards.items() if v.get('manual_label', False)}
        
        # Check if there are any cards currently visible on screen (auto-detected or manual)
        any_cards_visible = len(self.persistent_cards) > 0
        
        # Auto-clear manual labels from memory when no cards are visible anywhere
        if not any_cards_visible and self.manual_labels:
            logger.info("AUTO-CLEARING: No cards visible, clearing manual labels from memory")
            
            # Remove manual labels from card counter
            for label in self.manual_labels:
                card_name = label['class_name']
                if card_name in self.cards_counter:
                    self.cards_counter[card_name] = max(0, self.cards_counter[card_name] - 1)
                    if self.cards_counter[card_name] == 0:
                        del self.cards_counter[card_name]
            
            # Clear manual labels list
            self.manual_labels.clear()
            
            # Ensure blackjack hands are also cleared
            self.blackjack_game.clear_hands()
            
            logger.info("Manual labels and hands auto-cleared")
        
        # Update display based on current state
        if not manual_cards and not self.manual_labels:
            self.manual_cards_label.setText("No manual labels added")
            return
            
        manual_cards_text = [f"Manual Labels: {len(self.manual_labels)}"]
        
        # Show recent labels that are still active
        active_labels = []
        for label in self.manual_labels:
            # Check if this label corresponds to a card still in persistent_cards
            label_still_active = any(
                card_data.get('manual_label', False) and 
                card_data['name'] == label['class_name']
                for card_data in self.persistent_cards.values()
            )
            if label_still_active:
                active_labels.append(label)
        
        # Show up to 5 most recent active labels
        for label in active_labels[-5:]:
            class_name = label['class_name']
            frame_num = label['frame_number']
            hand = label.get('hand', 'No ROI')
            manual_cards_text.append(f"• {class_name} (Frame {frame_num}) → {hand}")
            
        if len(active_labels) > 5:
            manual_cards_text.append(f"... and {len(active_labels) - 5} more")
        elif len(active_labels) == 0 and len(self.manual_labels) > 0:
            manual_cards_text.append("(All manual cards cleared from display)")
            
        self.manual_cards_label.setText("\n".join(manual_cards_text))

        if hasattr(self, 'update_detected_cards_display'):
            self.update_detected_cards_display()


    def clear_detected_cards_only(self):
        """Clear only auto-detected cards, keep manual cards"""
        auto_cards = {k: v for k, v in self.persistent_cards.items() 
                    if not (v.get('manual_label', False) or v.get('manual', False))}
        
        if not auto_cards:
            QMessageBox.information(self, "No Auto Cards", "No auto-detected cards to clear.")
            return
        
        reply = QMessageBox.question(
            self, "Clear Auto-Detected Cards", 
            f"Clear {len(auto_cards)} auto-detected cards?\n(Manual cards will be kept)",
            QMessageBox.Yes | QMessageBox.No, 
            QMessageBox.No
        )
        
        if reply != QMessageBox.Yes:
            return
        
        # Remove auto-detected cards and update everything
        for card_key, card_data in auto_cards.items():
            card_name = card_data['name']
            hand_name = card_data.get('hand')
            
            # Remove from persistent cards
            del self.persistent_cards[card_key]
            
            # Update card counter
            if card_name in self.cards_counter:
                self.cards_counter[card_name] = max(0, self.cards_counter[card_name] - 1)
                if self.cards_counter[card_name] == 0:
                    del self.cards_counter[card_name]
            
            # Remove from blackjack hand
            if hand_name and hand_name in self.blackjack_game.hands:
                hand = self.blackjack_game.hands[hand_name]
                for card in hand.cards[:]:
                    if str(card).lower() == card_name.lower():
                        hand.cards.remove(card)
                        break
        
        # Update all displays
        self.update_detected_cards_display()
        self.update_card_counter_display()
        
        QMessageBox.information(self, "Cards Cleared", f"Cleared {len(auto_cards)} auto-detected cards.")
    def recompute_roi_cards(self):
        """Recompute which cards belong to which ROIs"""
        if not self.persistent_cards:
            return
        self.reset_all_modes()
        
        # Clear and rebuild blackjack hands
        self.blackjack_game.clear_hands()
        
        updated_cards = {}
        for card_key, card_data in self.persistent_cards.items():
            center_x, center_y = card_data['position']
            new_hand_name = self.assign_card_to_hand(center_x, center_y)
            
            # Update card data
            card_data['hand'] = new_hand_name
            updated_cards[card_key] = card_data
            
            # Add to blackjack game (including manual cards)
            if new_hand_name:
                self.blackjack_game.add_card_to_hand(new_hand_name, card_data['name'])
        
        self.persistent_cards = updated_cards
        
        QMessageBox.information(self, "ROI Recomputation", "All cards (including manual) have been reassigned to ROIs")
        
        # Update display
        self.update_manual_cards_display()
        if self.cap or getattr(self, 'capture_mode', False):
            self.display_current_frame()
        self.ensure_winner_count_keys()

    def reassign_manual_cards_to_rois(self):
        """Reassign manual cards to ROIs after ROIs are created"""
        manual_cards = {k: v for k, v in self.persistent_cards.items() if v.get('manual_label', False)}
        
        if not manual_cards:
            return
            
        reassigned_count = 0
        for card_key, card_data in manual_cards.items():
            old_hand = card_data.get('hand')
            center_x, center_y = card_data['position']
            new_hand = self.assign_card_to_hand(center_x, center_y)
            
            if new_hand != old_hand:
                # Remove from old hand
                if old_hand and old_hand in self.blackjack_game.hands:
                    # Remove card from old hand (this requires updating blackjack_logic.py)
                    pass  # We'll handle this in blackjack logic
                
                # Add to new hand
                if new_hand:
                    self.blackjack_game.add_card_to_hand(new_hand, card_data['name'])
                    card_data['hand'] = new_hand
                    reassigned_count += 1
                    logger.info(f"Reassigned manual card {card_data['name']} from {old_hand} to {new_hand}")
        
        if reassigned_count > 0:
            QMessageBox.information(
                self, 
                "Manual Cards Reassigned", 
                f"Reassigned {reassigned_count} manual cards to new ROIs"
            )
            self.update_manual_cards_display()

    def clear_manual_cards(self):
        """Clear all manually added cards"""
        manual_cards = [key for key, data in self.persistent_cards.items() if data.get('manual', False)]
        
        if not manual_cards:
            QMessageBox.information(self, "No Manual Cards", "No manual cards to clear.")
            return
            
        reply = QMessageBox.question(
            self, "Clear Manual Cards", 
            f"Are you sure you want to clear {len(manual_cards)} manual cards?",
            QMessageBox.Yes | QMessageBox.No, 
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            # Remove manual cards from persistent_cards
            for key in manual_cards:
                del self.persistent_cards[key]
                
            # Rebuild card counter without manual cards
            self.cards_counter = {}
            for card_data in self.persistent_cards.values():
                card_name = card_data['name']
                self.cards_counter[card_name] = self.cards_counter.get(card_name, 0) + 1
                
            # Recompute blackjack hands
            self.recompute_roi_cards()
            
            # Update manual cards display
            self.update_manual_cards_display()
            
            QMessageBox.information(self, "Manual Cards Cleared", f"Cleared {len(manual_cards)} manual cards.")
        
        
    def update_side_panel(self):
        self.side_panel.update_roi_list(self.rois)

    def edit_roi_by_name(self, roi_index):  
        if 0 <= roi_index < len(self.rois):  
            self.selected_roi_index = roi_index
        else:
            return
            
        if not (self.cap or (getattr(self, 'capture_mode', False) and getattr(self, 'capture_hwnd', None))):
            QMessageBox.warning(self, "Warning", "No video, live camera, or window capture loaded.")
            return
            
        # Stop timer and enter editing mode
        if self.timer.isActive():
            self.timer.stop()
            
        self.roi_drawing_mode = False
        self.roi_editing_mode = True
        self.label.setStyleSheet("border: 2px solid blue;")
        self.label.set_editing_mode(True, self.rois[self.selected_roi_index])
        
        # Update display to show current frame with editing ROI
        self.display_current_frame()
        
        roi_name = self.rois[roi_index]['name']  # Get name from ROI data
        QMessageBox.information(
            self, 
            "ROI Editing Mode", 
            f"Editing ROI: {roi_name}\n\n"
            "• Drag handles to resize\n"
            "• Drag inside ROI to move\n"
            "• RIGHT-CLICK or ENTER to SAVE\n"
            "• ESCAPE to CANCEL"
        )
    def delete_roi_by_name(self, roi_index):  # Fix: Change parameter name
        if 0 <= roi_index < len(self.rois):
            roi_name = self.rois[roi_index]['name']
            reply = QMessageBox.question(
                self, "Confirm Delete", 
                f"Are you sure you want to delete ROI '{roi_name}'?",
                QMessageBox.Yes | QMessageBox.No, 
                QMessageBox.No
            )
            
            if reply == QMessageBox.Yes:
                del self.rois[roi_index]  # Remove by index
                QMessageBox.information(self, "ROI Deleted", f"Deleted ROI: {roi_name}")
                self.update_side_panel()

    
    def assign_card_to_hand(self, center_x, center_y):
        """Assign card to hand based on ROI position with stricter boundary checking"""
        for roi in self.rois:
            try:
                if roi.get('type', 'rectangle') == 'rectangle':
                    x1, y1, x2, y2 = int(roi['x1']), int(roi['y1']), int(roi['x2']), int(roi['y2'])
                    # FIXED: Use strict < instead of <= to avoid boundary issues
                    in_roi = x1 < center_x < x2 and y1 < center_y < y2
                    logger.debug(f"Card ({center_x},{center_y}) in ROI '{roi['name']}' ({x1},{y1})-({x2},{y2}): {in_roi}")
                    if in_roi:
                        return roi["name"]
                elif roi.get('type') == 'circle':
                    cx, cy, radius = int(roi['center_x']), int(roi['center_y']), int(roi['radius'])
                    distance = ((center_x - cx) ** 2 + (center_y - cy) ** 2) ** 0.5

                    in_roi = distance < radius
                    logger.debug(f"Card ({center_x},{center_y}) in ROI '{roi['name']}' (circle): distance={distance:.1f}, radius={radius}, in_roi={in_roi}")
                    if in_roi:
                        return roi['name']
                elif roi.get('type') == 'polygon':
                    in_roi = self.point_in_polygon(center_x, center_y, roi['points'])
                    logger.debug(f"Card ({center_x},{center_y}) in ROI '{roi['name']}' (polygon): {in_roi}")
                    if in_roi:
                        return roi['name']
            except (ValueError, TypeError, KeyError) as e:
                logger.error(f"checking ROI {roi.get('name', 'Unknown')}: {e}")
                continue
        logger.debug(f"Card ({center_x},{center_y}) not in any ROI")
        return None

    
    def point_in_polygon(self, x, y, points):
        num_points = len(points)
        inside = False
        plx, ply = points[0]

        for i in range(1, num_points + 1):
            plx2, ply2 = points[i % num_points]
            if y > min(ply, ply2):
                if y <= max(ply, ply2):
                    if x<= max(plx, plx2):
                        if ply != ply2:
                            xinters = (y - ply) * (plx2 - plx) / (ply2 - ply) + plx
                        if plx == plx2 or x <= xinters:
                            inside = not inside
            plx, ply = plx2, ply2
        return inside
    
    def edit_roi(self):
        if not self.rois:
            QMessageBox.warning(self, "Warning", "No ROIs to Edit")
            return
        
        if not self.cap:
            QMessageBox.warning(self, "Warning", "No video loaded. Please load a video first.")
            return

        self.reset_all_modes()
        
        roi_names = [f"{roi['name']} ({roi.get('type', 'rectangle')})" for roi in self.rois]
        selected_name, ok = QInputDialog.getItem(self, "Edit ROI", "Select ROI to edit:", roi_names, 0, False)

        if ok and selected_name:
            roi_name = selected_name.split(' (')[0]
            for i, roi in enumerate(self.rois):
                if roi['name'] == roi_name:
                    self.selected_roi_index = i
                    break
            
            # Stop timer and enter editing mode
            if self.timer.isActive():
                self.timer.stop()
                
            self.roi_drawing_mode = False  # Make sure drawing mode is off
            self.roi_editing_mode = True
            self.label.setStyleSheet("border: 2px solid blue;")
            self.label.set_editing_mode(True, self.rois[self.selected_roi_index])
            
            # Update display to show current frame with editing ROI
            self.display_current_frame()
            
            QMessageBox.information(
                self, 
                "ROI Editing Mode", 
                f"Editing ROI: {roi_name}\n\n"
                "• Drag to resize/move ROI\n"
                "• Right-click or Enter to finish editing\n"
                "• Escape to cancel"
            )
    def upload_roi_file(self):
        self.reset_all_modes()
        file_name, _ = QFileDialog.getOpenFileName(self, "Open ROI File", "", "ROI Files (*.txt)")
        if file_name:
            rois = []
            with open(file_name, 'r') as f:
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) >= 3:
                        name = parts[0]
                        roi_type = parts[1] if len(parts) > 1 else 'rectangle'
                        
                        if roi_type == 'rectangle' and len(parts) == 6:
                            _, _, x1, y1, x2, y2 = parts
                            rois.append({
                                'name': name,
                                'type': 'rectangle',
                                'x1': int(x1),
                                'y1': int(y1),
                                'x2': int(x2),
                                'y2': int(y2)
                            })
                        elif roi_type == 'circle' and len(parts) == 5:
                            _, _, cx, cy, radius = parts
                            rois.append({
                                'name': name,
                                'type': 'circle',
                                'center_x': int(cx),
                                'center_y': int(cy),
                                'radius': int(radius)
                            })
                        elif roi_type == 'polygon' and len(parts) >= 4:
                            _, _, *coords = parts
                            # Convert coordinate pairs to points
                            points = []
                            for i in range(0, len(coords), 2):
                                if i + 1 < len(coords):
                                    points.append((int(coords[i]), int(coords[i + 1])))
                            if points:
                                rois.append({
                                    'name': name,
                                    'type': 'polygon',
                                    'points': points
                                })
                        elif len(parts) == 5:  # Legacy rectangle format (name,x1,y1,x2,y2)
                            name, x1, y1, x2, y2 = parts
                            rois.append({
                                'name': name,
                                'type': 'rectangle',
                                'x1': int(x1),
                                'y1': int(y1),
                                'x2': int(x2),
                                'y2': int(y2)
                            })
            
            if rois:
                self.rois = rois
                self.update_side_panel()
                
                # FIX: Add ALL loaded ROIs to winner_count
                for roi in self.rois:
                    if roi['name'] not in self.winner_count:
                        self.winner_count[roi['name']] = 0
                self.update_winner_display()  # Force update the winner display
                
                QMessageBox.information(self, "Success", f"Loaded {len(rois)} ROIs from {file_name}")
                
                # Recompute cards within ROIs after loading new ROIs
                self.recompute_roi_cards()
            else:
                QMessageBox.warning(self, "Warning", "No valid ROIs found in the file.")


    def on_mouse_press(self, x, y):
        if self.manual_labeling_mode:
            # Manual labeling mode - start drawing bounding box
            frame_x, frame_y = self.map_label_to_frame(x, y)
            self.manual_box_start = (frame_x, frame_y)
            self.manual_box_current = (frame_x, frame_y)
            return

        # --- ADD THIS CHECK ---
        if self.roi_drawing_mode:
            if not (self.cap or (getattr(self, 'capture_mode', False) and getattr(self, 'capture_hwnd', None))):
                # Prevent ROI drawing if no source loaded
                QMessageBox.warning(self, "Warning", "No video, live camera, or window capture loaded. Please load a source first.")
                self.reset_roi()
                return
            # Map widget coordinates to frame coordinates
            frame_x, frame_y = self.map_label_to_frame(x, y)
            self.current_roi_start = (frame_x, frame_y)


            

    def on_mouse_release(self, x, y):
        if self.manual_labeling_mode and self.manual_box_start:
            # Manual labeling mode - finish drawing bounding box
            frame_x, frame_y = self.map_label_to_frame(x, y)
            x1, y1 = self.manual_box_start
            x2, y2 = frame_x, frame_y
            
            # Check if box is big enough
            if abs(x2 - x1) > 10 and abs(y2 - y1) > 10:
                self.add_manual_label(x1, y1, x2, y2)
            
            # Reset box
            self.manual_box_start = None
            self.manual_box_current = None
            self.display_current_frame()
            return
            
        if self.roi_drawing_mode and self.current_roi_start:
            if not (self.cap or (getattr(self, 'capture_mode', False) and getattr(self, 'capture_hwnd', None))):
                # Prevent ROI drawing if no source loaded
                self.reset_roi()
                return
            # Map widget coordinates to frame coordinates
            frame_x, frame_y = self.map_label_to_frame(x, y)
                
            # Handle polygon differently - don't create ROI on mouse release
            roi_type = getattr(self.label, 'roi_type', 'rectangle')
            if roi_type == 'polygon':
                return
            
            # Normal ROI creation for rectangle and circle
            name, ok = QInputDialog.getText(self, "ROI Name", "Enter ROI name:")
            if ok and name:
                if roi_type == 'rectangle':
                    x1, y1 = self.current_roi_start  # Already in frame coordinates
                    x2, y2 = frame_x, frame_y  # Mapped to frame coordinates
                    roi = {
                        'name': name,
                        'type': 'rectangle',
                        'x1': min(x1, x2),
                        'y1': min(y1, y2),
                        'x2': max(x1, x2),
                        'y2': max(y1, y2)
                    }
                elif roi_type == 'circle':
                    cx, cy = self.current_roi_start  # Already in frame coordinates
                    radius = int(((cx - frame_x) ** 2 + (cy - frame_y) ** 2) ** 0.5)
                    roi = {
                        'name': name,
                        'type': 'circle',
                        'center_x': cx,
                        'center_y': cy,
                        'radius': max(radius, 1)  # Ensure minimum radius
                    }
                
                self.rois.append(roi)
                self.update_side_panel()
                
                # FIX: Add the new ROI to winner_count immediately
                if name not in self.winner_count:
                    self.winner_count[name] = 0
                self.update_winner_display()  # Force update the winner display
                
                QMessageBox.information(self, "ROI Added", f"Added {roi_type} ROI: {name}")
                self.reassign_manual_cards_to_rois()
                # Recompute cards within ROIs after adding
                self.recompute_roi_cards()
                
            # Properly reset after adding ROI
            self.reset_roi()
            self.display_current_frame()

    def on_mouse_move(self, x, y):
        """Handle mouse move events for manual labeling and ROI visual feedback"""
        if self.manual_labeling_mode and self.manual_box_start:
            # Update current box position and refresh display
            frame_x, frame_y = self.map_label_to_frame(x, y)
            self.manual_box_current = (frame_x, frame_y)
            self.display_current_frame()
            
        # FIXED: Track mouse position for ROI drawing in window capture
        if self.roi_drawing_mode and self.current_roi_start:
            # Store current mouse position in frame coordinates for drawing preview
            frame_x, frame_y = self.map_label_to_frame(x, y)
            self.current_mouse_pos = (frame_x, frame_y)
            self.display_current_frame()
                
            # ROI editing and drawing visual feedback is handled by the ClickableLabel
            # No ROI creation should happen in mouse move events

    def on_right_click(self, x, y):
        if self.manual_labeling_mode and self.manual_box_start:
            # Cancel current manual labeling box
            self.manual_box_start = None
            self.manual_box_current = None
            self.display_current_frame()
            return

        if self.roi_editing_mode:
            # Save the edited ROI and exit editing mode
            if hasattr(self.label, 'editing_roi') and self.label.editing_roi and self.selected_roi_index >= 0:
                # Ensure coordinates are integers before saving
                edited_roi = self.label.editing_roi.copy()
                
                if edited_roi.get('type', 'rectangle') == 'rectangle':
                    edited_roi['x1'] = int(edited_roi['x1'])
                    edited_roi['y1'] = int(edited_roi['y1'])
                    edited_roi['x2'] = int(edited_roi['x2'])
                    edited_roi['y2'] = int(edited_roi['y2'])
                elif edited_roi['type'] == 'circle':
                    edited_roi['center_x'] = int(edited_roi['center_x'])
                    edited_roi['center_y'] = int(edited_roi['center_y'])
                    edited_roi['radius'] = int(edited_roi['radius'])
                elif edited_roi['type'] == 'polygon':
                    edited_roi['points'] = [(int(x), int(y)) for x, y in edited_roi['points']]
                
                self.rois[self.selected_roi_index] = edited_roi
                QMessageBox.information(self, "ROI Updated", "ROI has been updated successfully!")
                self.update_side_panel()
                
                # Recompute cards within ROIs after editing
                self.recompute_roi_cards()
                
            self.reset_roi_editing()
            
        elif self.roi_drawing_mode and hasattr(self.label, 'roi_type') and self.label.roi_type == 'polygon':
            # Finish polygon drawing
            if hasattr(self.label, 'current_polygon') and len(self.label.current_polygon) >= 3:
                name, ok = QInputDialog.getText(self, "ROI Name", "Enter ROI name:")
                if ok and name:
                    # The polygon points are already in frame coordinates from the label
                    roi = {
                        'name': name,
                        'type': 'polygon',
                        'points': self.label.current_polygon[:]
                    }
                    self.rois.append(roi)
                    self.update_side_panel()
                    
                    # FIX: Add the new ROI to winner_count immediately for polygons too
                    if name not in self.winner_count:
                        self.winner_count[name] = 0
                    self.update_winner_display()  # Force update the winner display
                    
                    QMessageBox.information(self, "ROI Added", f"Added polygon ROI: {name}")
                    
                    # Recompute cards within ROIs after adding
                    self.recompute_roi_cards()
                    
            # Properly reset after adding polygon ROI
            self.reset_roi()
            self.display_current_frame()

    def keyPressEvent(self, event):
        """Handle keyboard events"""
        if hasattr(self, 'event_handler'):
            self.event_handler.handle_key_press(event)
        
        # Keep existing key handling
        if event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            if self.roi_editing_mode:
                self.on_right_click(0, 0)
            elif self.roi_drawing_mode and hasattr(self.label, 'roi_type') and self.label.roi_type == 'polygon':
                self.on_right_click(0, 0)

        elif event.key() == Qt.Key_Escape:
            if self.manual_labeling_mode:
                self.reset_all_modes()
                QMessageBox.information(self, "Manual Labeling", "Manual labeling mode disabled.")
            elif self.roi_editing_mode:
                self.reset_roi_editing()
            elif self.roi_drawing_mode:
                self.reset_roi()
        super().keyPressEvent(event)

    def reset_roi_editing(self):
        self.roi_editing_mode = False
        self.selected_roi_index = -1
        self.label.setStyleSheet("border: 1px solid #dee2e6;")
        self.label.set_editing_mode(False)
        
        # Refresh the display
        if self.cap:
            self.display_current_frame()
        
        # Don't auto-resume video, let user control playback


    def add_roi(self):
        # Only allow ROI drawing if a video, live stream, or window capture is loaded
        if not (self.cap or (getattr(self, 'capture_mode', False) and getattr(self, 'capture_hwnd', None))):
            QMessageBox.warning(self, "Warning", "No video, live camera, or window capture loaded. Please load a source first.")
            return

        # Reset all modes before starting ROI drawing
        self.reset_all_modes()
        
        roi_types = ['rectangle', 'circle', 'polygon']
        roi_type, ok = QInputDialog.getItem(self, "Select ROI Type", "Choose the type of ROI:", roi_types, 0, False)

        if not ok:
            return
        
        # Set the ROI type on the label
        self.label.set_roi_type(roi_type)
        
        # Stop the timer and enter drawing mode
        if self.timer.isActive():
            self.timer.stop()
        
        self.roi_drawing_mode = True
        self.label.setStyleSheet("border: 2px solid red;")

        instructions = {
            'rectangle': "Click and drag to draw rectangle ROI. Release to finish.",
            'circle': "Click and drag to draw circle ROI. Release to finish.",
            'polygon': "Click to add points for polygon ROI. Right-click to finish."
        }
        QMessageBox.information(self, "ROI Drawing Mode", f"Drawing {roi_type}: \n{instructions[roi_type]}")
        # for roi in self.rois:
        #     if roi['name'] not in self.winner_count:
        #         self.winner_count[roi['name']] = 0
        # self.update_winner_display()
        # self.ensure_winner_count_keys()


    def save_roi(self):
        self.reset_all_modes()
        file_name, _ = QFileDialog.getSaveFileName(self, "Save ROI File", "rois.txt", "ROI Files (*.txt)")
        if file_name:
            with open(file_name, 'w') as f:
                for roi in self.rois:
                    if roi.get('type', 'rectangle') == 'rectangle':
                        # Save rectangle: name,type,x1,y1,x2,y2
                        f.write(f"{roi['name']},rectangle,{roi['x1']},{roi['y1']},{roi['x2']},{roi['y2']}\n")
                    elif roi['type'] == 'circle':
                        # Save circle: name,type,center_x,center_y,radius
                        f.write(f"{roi['name']},circle,{roi['center_x']},{roi['center_y']},{roi['radius']}\n")
                    elif roi['type'] == 'polygon':
                        # Save polygon: name,type,point1_x,point1_y,point2_x,point2_y,...
                        points_str = ','.join([f"{x},{y}" for x, y in roi['points']])
                        f.write(f"{roi['name']},polygon,{points_str}\n")
            QMessageBox.information(self, "ROI Saved", f"Saved {len(self.rois)} ROIs to {file_name}")

    def reset_roi(self):
        self.roi_drawing_mode = False
        self.current_roi_start = None
        self.label.setStyleSheet("")

        # Reset the drawing state in the label
        if hasattr(self.label, 'reset_drawing'):
            self.label.reset_drawing()

        # Resume video if it was playing
        if self.cap and not self.is_playing:
            # Don't auto-start timer, let user control playbook
            pass
    
    def reset_all_modes(self):
        """Reset all interactive modes (manual labeling, ROI drawing, ROI editing)"""
        # Reset manual labeling mode
        self.manual_labeling_mode = False
        self.manual_box_start = None
        self.manual_box_current = None
        
        # Reset ROI modes
        self.roi_drawing_mode = False
        self.roi_editing_mode = False
        self.current_roi_start = None
        self.selected_roi_index = -1
        
        # Reset label styling
        self.label.setStyleSheet("border: 1px solid #dee2e6;")
        
        # Reset label states
        if hasattr(self.label, 'reset_drawing'):
            self.label.reset_drawing()
        if hasattr(self.label, 'set_editing_mode'):
            self.label.set_editing_mode(False)


        if hasattr(self, 'timer') and self.timer.isActive():
            if not self.is_playing: 
                pass
    
    def cancel_roi_editing(self):
        self.roi_editing_mode = False
        self.selected_roi_index = -1
        self.label.setStyleSheet("")
        self.label.set_editing_mode(False)

        if self.cap:
            self.timer.start(30)

        QMessageBox.information(self, "ROI Editing Cancelled", "ROI editing has been cancelled.")

    def delete_roi(self):
        self.reset_all_modes()
        if not self.rois:
            QMessageBox.warning(self, "Warning", "No ROIs to delete.")
            return
        roi_names = [roi['name'] for roi in self.rois]
        selected_name, ok = QInputDialog.getItem(self, "Delete ROI", "Select ROI to delete:", roi_names, 0, False)

        if ok and selected_name:
            # Find the index of ROI to delete
            deleted_index = None
            for i, roi in enumerate(self.rois):
                if roi['name'] == selected_name:
                    deleted_index = i
                    break
            
            # Remove ROI from list
            self.rois = [roi for roi in self.rois if roi['name'] != selected_name]
            
            # Update selected roi index if necessary
            if hasattr(self, 'selected_roi_index') and self.selected_roi_index is not None:
                if deleted_index is not None:
                    if self.selected_roi_index >= deleted_index:
                        self.selected_roi_index = max(0, self.selected_roi_index - 1) if self.rois else None
                    if not self.rois:  # If no ROIs left
                        self.selected_roi_index = None
            
            # Reset any active modes
            self.reset_roi()
            self.reset_roi_editing()
            
            # Update display and side panel
            self.label.update_rois(self.rois)
            self.update_side_panel()
            
            QMessageBox.information(self, "ROI Deleted", f"Deleted ROI: {selected_name}")
                    
    def winner_counter(self):
        """Calculate winners for the current hand and update the display"""
        logger.info("=== WINNER COUNTER CALLED ===")
        dealer_hand = self.blackjack_game.hands.get('dealer', None)
        if not dealer_hand or len(dealer_hand.cards) == 0:
            logger.info("No dealer hand found - skipping winner calculation")
            return []

        dealer_value = dealer_hand.get_value()
        dealer_bust = dealer_hand.is_bust()
        dealer_blackjack = dealer_hand.is_blackjack()

        # FIXED: More lenient dealer completion check for automatic detection
        # For automatic detection, if dealer has at least 2 cards, consider it complete
        dealer_complete = (len(dealer_hand.cards) >= 2)
        
        # Additional check: if dealer has exactly 2 cards, it should be at least 17 OR bust OR blackjack
        if len(dealer_hand.cards) == 2:
            dealer_complete = (dealer_value >= 17 or dealer_bust or dealer_blackjack or dealer_value <= 11)
        
        logger.info(f"Dealer hand: {[str(card) for card in dealer_hand.cards]} = {dealer_value}")
        logger.info(f"Dealer complete: {dealer_complete} (cards: {len(dealer_hand.cards)}, value: {dealer_value}, bust: {dealer_bust}, blackjack: {dealer_blackjack})")

        if not dealer_complete:
            logger.info(f"Dealer hand not complete enough for winner calculation")
            return []

        winners_this_round = []
        
        # Check each player hand
        for player, hand in self.blackjack_game.hands.items():
            if player == 'dealer' or len(hand.cards) < 2:
                continue
                
            player_value = hand.get_value()
            player_bust = hand.is_bust()
            player_blackjack = hand.is_blackjack()
            player_wins = False

            logger.info(f"Checking {player}: {[str(card) for card in hand.cards]} = {player_value}")

            # Determine winner
            if player_bust:
                logger.info(f"  {player} busted - loses")
            elif dealer_bust:
                player_wins = True
                logger.info(f"  {player} wins - dealer busted")
            elif player_blackjack and not dealer_blackjack:
                player_wins = True
                logger.info(f"  {player} wins - player blackjack")
            elif dealer_blackjack and not player_blackjack:
                logger.info(f"  {player} loses - dealer blackjack")
            elif player_value > dealer_value:
                player_wins = True
                logger.info(f"  {player} wins - {player_value} vs {dealer_value}")
            elif player_value < dealer_value:
                logger.info(f"  {player} loses - {player_value} vs {dealer_value}")
            else:
                logger.info(f"  {player} ties - {player_value} vs {dealer_value}")

            if player_wins:
                # FIXED: Properly increment winner count
                if player not in self.winner_count:
                    self.winner_count[player] = 0
                self.winner_count[player] += 1
                winners_this_round.append(player)
                logger.info(f"  Added win for {player}: {self.winner_count[player]} total wins")

        # FIXED: If no players won, check if dealer actually won (not just ties)
        if not winners_this_round:
            dealer_won = False
            for player, hand in self.blackjack_game.hands.items():
                if player == 'dealer' or len(hand.cards) < 2:
                    continue
                player_value = hand.get_value()
                player_bust = hand.is_bust()
                
                # Dealer wins if player busted OR dealer has higher value without busting
                if player_bust or (not dealer_bust and dealer_value > player_value and not (dealer_blackjack and hand.is_blackjack())):
                    dealer_won = True
                    break
                    
            if dealer_won:
                if 'dealer' not in self.winner_count:
                    self.winner_count['dealer'] = 0
                self.winner_count['dealer'] += 1
                winners_this_round.append('dealer')
                logger.info(f"  Added win for dealer: {self.winner_count['dealer']} total wins")


        
        # Force update the display
        self.update_winner_display()
        self.ensure_winner_count_keys()
        # Force UI refresh
        QApplication.processEvents()
        
        return winners_this_round

    def compute_winners_from_hands(self, hands):

        
        # NEW: Increment round counter ONCE per calculation
        self.total_rounds += 1
        
        # Simple dealer detection
        dealer_hand = hands.get('dealer')
        if not dealer_hand or len(dealer_hand.cards) == 0:
            return []
        
        
        winners = []
        player_count = 0  # Count how many players are in this round
        
        for player_name, hand in hands.items():
            if player_name == 'dealer' or len(hand.cards) < 2:
                continue
                
            player_count += 1  # Count this as a player in the round
            player_value = hand.get_value()
            dealer_value = dealer_hand.get_value()
            
            
            # Simple win logic
            if hand.is_bust():
                logger.info(f"   ❌ {player_name} busted")
            elif dealer_hand.is_bust():
                winners.append(player_name)
                logger.info(f"   ✅ {player_name} wins - dealer busted")
            elif player_value > dealer_value:
                winners.append(player_name)
                logger.info(f"   ✅ {player_name} wins - {player_value} > {dealer_value}")
            else:
                logger.info(f"   ❌ {player_name} loses")
        
        # Update individual winner counts (multiple winners possible per round)
        for winner in winners:
            if winner not in self.winner_count:
                self.winner_count[winner] = 0
            self.winner_count[winner] += 1
        
        # Check if dealer won (no players won)
        if not winners and player_count > 0:
            if 'dealer' not in self.winner_count:
                self.winner_count['dealer'] = 0
            self.winner_count['dealer'] += 1
            winners.append('dealer')
        

        self.update_winner_display()
        return winners
    
    def load_video(self, video_source):
        self.capture_mode = False
        if hasattr(self, 'capture_hwnd'):
            delattr(self, 'capture_hwnd')
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(video_source)
        self.side_panel.update_video_info(video_source, self.cap)
        self.current_video_source = video_source

        # Extract video name for data collection
        import os
        self.video_name = os.path.splitext(os.path.basename(video_source))[0]
        logger.info(f"Video name set to: {self.video_name}")

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.side_panel.update_video_info(video_source, self.cap)
        self.is_playing = False
        if hasattr(self, 'play_pause_button'):
            self.play_pause_button.setText("▶")
            self.play_pause_button.setToolTip("Play")

        self.display_current_frame()

    def display_frame_static(self, frame):
        """Display a single frame without YOLO processing (for initial preview)"""
        logger.debug(f"display_frame_static called with frame shape: {frame.shape if frame is not None else 'None'}")
        
        if frame is None:
            logger.debug("Frame is None, returning")
            return
            
        # Draw ROIs on frame
        frame = self.draw_rois(frame)
        logger.debug("Drew ROIs on frame")
        
        # Convert to QImage and display
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w 
        q_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        logger.debug(f"Created QImage: {w}x{h}")
        
        # Scale the image to fit the label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(
            self.label.size(), 
            Qt.KeepAspectRatio, 
            Qt.SmoothTransformation
        )
        logger.debug(f"Scaled pixmap to: {scaled_pixmap.width()}x{scaled_pixmap.height()}")
    
        self.label.setPixmap(scaled_pixmap)
        logger.debug("Set pixmap to label")
        
        # Force update
        self.label.update()
        logger.debug("Called label.update()")

    def display_current_frame(self):
        logger.debug("display_current_frame called")
        
        # Handle window capture mode
        if getattr(self, 'capture_mode', False) and hasattr(self, 'capture_hwnd'):
            logger.debug("Window capture mode in display_current_frame")
            frame = capture_window(self.capture_hwnd)
            if frame is not None:
                logger.debug(f"Got frame in display_current_frame: {frame.shape}")
                # Store frame dimensions
                self.frame_height, self.frame_width = frame.shape[:2]
                frame = self.draw_rois(frame)


                if (self.manual_labeling_mode and self.manual_box_start and self.manual_box_current):
                    x1, y1 = self.manual_box_start
                    x2, y2 = self.manual_box_current
                    cv2.rectangle(frame, (min(x1,x2), min(y1,y2)), (max(x1,x2), max(y1,y2)), (255,0,255), 2)
                    cv2.putText(frame, "Manual Labeling", (min(x1,x2), min(y1,y2)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,0,255), 1)

                if self.roi_editing_mode and hasattr(self.label, 'editing_roi') and self.label.editing_roi:
                    roi = self.label.editing_roi
                    if roi.get('type', 'rectangle') == 'rectangle':
                        x1, y1, x2, y2 = int(roi['x1']), int(roi['y1']), int(roi['x2']), int(roi['y2'])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    elif roi.get('type') == 'circle':
                        cx, cy, radius = int(roi['center_x']), int(roi['center_y']), int(roi['radius'])
                        cv2.circle(frame, (cx, cy), radius, (255, 0, 0), 2)
                    elif roi.get('type') == 'polygon':
                        points = roi['points']
                        if len(points) >= 3:
                            pts = np.array(points, np.int32)
                            pts = pts.reshape((-1, 1, 2))
                            cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

                if (self.roi_drawing_mode and hasattr(self.label, 'roi_type') and self.current_roi_start and hasattr(self, "current_mouse_pos")):
                    roi_type = self.label.roi_type
                    if roi_type == 'rectangle':
                        x1, y1 = self.current_roi_start
                        x2, y2 = getattr(self, "current_mouse_pos", self.current_roi_start)
                        cv2.rectangle(frame, (min(x1, x2), min(y1,y2)), (max(x1, x2), max(y1, y2)), (0,0,255), 1)
                        cv2.putText(frame, f"Drawing {roi_type}", (min(x1, x2), min(y1,y2)-10), (max(x1, x2), max(y1, y2)), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,0,255), 2)
                    
                    elif roi_type == 'circle':
                        cx, cy = self.current_roi_start
                        x2, y2 = getattr(self, "current_mouse_pos", self.current_roi_start)
                        radius = int(((cx - x2)**2 + (cy - y2)**2)**0.5)
                        cv2.circle(frame, (cx, cy), radius, (0,0,255), 1)
                        cv2.putText(frame, f"Drawing {roi_type}", (cx + 5, cy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,0,255), 2)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                bytes_per_line = ch * w
                q_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)


                pixmap = QPixmap.fromImage(q_img)
                scaled_pixmap = pixmap.scaled(
                    self.label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                self.label.setPixmap(scaled_pixmap)
            else:
                logger.debug("No frame captured in display_current_frame")
            return
        
        # Handle regular video capture (existing code continues...)
        logger.debug("Regular video mode in display_current_frame")
        if not self.cap:
            return
        
        ret, frame = self.cap.read()
        if not ret:
            return

        # Store frame dimensions
        self.frame_height, self.frame_width = frame.shape[:2]

        # Go back one frame since read() advances position
        current_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos - 1)

        # Draw ROIs on frame (using frame coordinates)
        frame = self.draw_rois(frame)

        # Draw manual labeling box if in manual mode
        if (self.manual_labeling_mode and 
            self.manual_box_start and 
            self.manual_box_current):
            x1, y1 = self.manual_box_start
            x2, y2 = self.manual_box_current
            cv2.rectangle(frame, 
                        (min(x1, x2), min(y1, y2)), 
                        (max(x1, x2), max(y1, y2)), 
                        (255, 0, 255), 1)  
            cv2.putText(frame, "Manual Labeling", 
                    (min(x1, x2), min(y1, y2) - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 255), 1)

        # Convert to QImage and display (this scales the frame to fit the label)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w 
        q_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Scale the image to fit the label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(
            self.label.size(), 
            Qt.KeepAspectRatio, 
            Qt.SmoothTransformation
        )
        self.label.setPixmap(scaled_pixmap)

    def map_label_to_frame(self, x, y):
        """Map widget coordinates to frame coordinates"""
        if self.frame_width is None or self.frame_height is None:
            return x, y

        # Get the current pixmap and label dimensions
        pixmap = self.label.pixmap()
        if not pixmap:
            return x, y
            
        label_w = self.label.width()
        label_h = self.label.height()
        pixmap_w = pixmap.width()
        pixmap_h = pixmap.height()

        # Calculate the scale factor and offset
        scale_x = self.frame_width / pixmap_w
        scale_y = self.frame_height / pixmap_h
        
        # Calculate centering offset
        x_offset = (label_w - pixmap_w) / 2
        y_offset = (label_h - pixmap_h) / 2

        # Map coordinates
        frame_x = int((x - x_offset) * scale_x)
        frame_y = int((y - y_offset) * scale_y)

        # Clamp to frame bounds
        frame_x = max(0, min(self.frame_width - 1, frame_x))
        frame_y = max(0, min(self.frame_height - 1, frame_y))

        return frame_x, frame_y

    def map_frame_to_label(self, frame_x, frame_y):
        """Map frame coordinates to widget coordinates"""
        if self.frame_width is None or self.frame_height is None:
            return frame_x, frame_y

        pixmap = self.label.pixmap()
        if not pixmap:
            return frame_x, frame_y
            
        label_w = self.label.width()
        label_h = self.label.height()
        pixmap_w = pixmap.width()
        pixmap_h = pixmap.height()

        # Calculate scale and offset
        scale_x = pixmap_w / self.frame_width
        scale_y = pixmap_h / self.frame_height
        
        x_offset = (label_w - pixmap_w) / 2
        y_offset = (label_h - pixmap_h) / 2

        # Map coordinates
        label_x = int(frame_x * scale_x + x_offset)
        label_y = int(frame_y * scale_y + y_offset)

        return label_x, label_y

    def open_file(self):
        self.clear_old_session_data()
        self.reset_all_modes()
        # Clear window capture mode
        self.capture_mode = False
        if hasattr(self, 'capture_hwnd'):
            delattr(self, 'capture_hwnd')
        if hasattr(self, 'capture_title'):
            delattr(self, 'capture_title')
        file_name, _ = QFileDialog.getOpenFileName(self, "Open Video File", "", "Video Files (*.mp4 *.avi *.mov)")
        if file_name:
            # Reset all modes when loading new video
            
            self.load_video(file_name)
            self.rois = []

    def draw_rois(self, frame):
        for roi in self.rois:
            try:
                if roi.get('type', 'rectangle') == 'rectangle':
                    x1, y1, x2, y2 = int(roi['x1']), int(roi['y1']), int(roi['x2']), int(roi['y2'])
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)
                    cv2.putText(frame, roi['name'], (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
                    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
                elif roi['type'] == 'circle':
                    cx, cy, radius = int(roi['center_x']), int(roi['center_y']), int(roi['radius'])
                    overlay = frame.copy()  # FIXED: was frame.copy
                    cv2.circle(overlay, (cx, cy), radius, (0, 255, 0), 2)
                    cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)
                    cv2.putText(frame, roi['name'], (cx + 5, cy + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
                    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
                elif roi['type'] == 'polygon':
                    points = np.array([(int(x), int(y)) for x, y in roi['points']], np.int32)
                    overlay = frame.copy()
                    cv2.polylines(overlay, [points], isClosed=True, color=(0, 255, 0), thickness=2)
                    cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)
                    cv2.putText(frame, roi['name'], tuple(points[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
                    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
            except (ValueError, TypeError, KeyError) as e:
                logger.error(f"drawing ROI {roi.get('name', 'Unknown')}: {e}")
                continue  
        return frame
    def clear_auto_detected_cards_and_reset_hands(self, auto_detected_cards, manual_cards):
        """Clear auto-detected cards and properly reset blackjack hands"""
        # Remove auto-detected cards from persistent_cards
        for key in list(auto_detected_cards.keys()):
            del self.persistent_cards[key]
        
        # Completely clear and reset blackjack hands
        self.blackjack_game.clear_hands()
        
        # Rebuild hands from ONLY remaining manual cards
        for card_data in manual_cards.values():
            hand_name = card_data.get('hand')
            if hand_name:
                self.blackjack_game.add_card_to_hand(hand_name, card_data['name'])
                logger.info(f"Restored manual card {card_data['name']} to hand {hand_name}")

    def clear_all_cards_and_reset(self):
        """Clear all cards and completely reset the game state"""
        # Clear all cards from display
        self.persistent_cards.clear()
        
        # Clear all blackjack hands
        self.blackjack_game.clear_hands()
        
        # Clear manual labels and update card counter
        for label in self.manual_labels:
            card_name = label['class_name']
            if card_name in self.cards_counter:
                self.cards_counter[card_name] = max(0, self.cards_counter[card_name] - 1)
                if self.cards_counter[card_name] == 0:
                    del self.cards_counter[card_name]
        
        self.manual_labels.clear()
        
        # Force update displays
        self.update_manual_cards_display()
        self.update_winner_display()  # Make sure this is called
        
        logger.info("All cards and hands completely cleared and reset")

    def test_winner_display(self):
        """Test method to manually add winners for testing"""
        self.reset_all_modes()
        
        # Add test data
        test_player = "player1"
        test_dealer = "dealer"
        
        # Initialize if not exists
        if test_player not in self.winner_count:
            self.winner_count[test_player] = 0
        if test_dealer not in self.winner_count:
            self.winner_count[test_dealer] = 0
            
        # Increment counts
        self.winner_count[test_player] += 1
        self.winner_count[test_dealer] += 1
        
        logger.debug(f"Test winner count set to: {self.winner_count}")
        
        # Force update display
        self.update_winner_display()
        
        QMessageBox.information(
            self, "Test Complete", 
            f"Added test winners:\n{self.winner_count}\n\n"
            "Check the right panel for winner display.\n"
            f"Total games: {sum(self.winner_count.values())}"
        )

    def force_reset_game_state(self):
        """Force a complete reset of the game state - for manual use"""
        self.reset_all_modes()
        
        reply = QMessageBox.question(
            self, "Reset Game State", 
            "Are you sure you want to completely reset:\n"
            "• All persistent cards\n"
            "• All blackjack hands\n"
            "• All manual labels\n"
            "• Card counters\n"
            "• Winner counts?",
            QMessageBox.Yes | QMessageBox.No, 
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            # Complete reset
            self.clear_all_cards_and_reset()
            self.winner_count.clear()
            self.cards_counter.clear()
            
            # Reset frame counter
            self._frames_without_cards = 0
            
            QMessageBox.information(self, "Game Reset", "Game state has been completely reset.")
    def draw_hand_values(self, frame):
        y_offset = 30
        for hand_id in self.blackjack_game.hands.keys():
            status = self.blackjack_game.hand_status(hand_id)
            cv2.putText(frame, f"{hand_id}: {status}", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 30
        
        # Show auto data collection status
        frames_until_save = self.data_collection_interval - self.data_collection_counter

        
        return frame
    def clear_all_cards(self):
        self.persistent_cards.clear()
        self.blackjack_game.clear_hands()
        self.cards_counter.clear()
        self.manual_labels.clear()
        self.winner_count.clear()  # <-- Also clear winner count!
        self.update_manual_cards_display()
        self.winner_stats_label.setText("Winner Count:\nNo winners yet")
        self.card_stats_label.setText("No cards detected yet")

    def export_logs(self):
        """Export comprehensive logs including card counts, winner counts, and game statistics"""
        self.reset_all_modes()
        
        if not self.winner_count and not self.cards_counter:
            QMessageBox.information(self, "No Data", "No game data to export.")
            return
        
        # Get save location
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Export Game Logs", 
            f"game_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt", 
            "Text Files (*.txt);;All Files (*)"
        )
        
        if not file_name:
            return
        
        try:
            with open(file_name, 'w', encoding='utf-8') as f:
                # Header
                f.write("=" * 60 + "\n")
                f.write("BLACKJACK GAME LOGS\n")
                f.write("=" * 60 + "\n")
                f.write(f"Export Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                
                # Video source info
                video_source = getattr(self, 'current_video_source', 'Unknown')
                if hasattr(self, 'capture_title') and self.capture_title:
                    video_source = f"Window Capture: {self.capture_title}"
                elif hasattr(self, 'cap') and self.cap:
                    video_source = getattr(self, 'current_video_source', 'Video File')
                
                f.write(f"Video Source: {video_source}\n")
                f.write("\n")
                
                # Winner Statistics
                f.write("WINNER STATISTICS:\n")
                f.write("-" * 30 + "\n")
                if self.winner_count:
                    total_games = sum(self.winner_count.values())
                    f.write(f"Total Rounds Played: {self.total_rounds}\n")
                    f.write(f"Total Individual Wins: {sum(self.winner_count.values())}\n\n")
        
                    
                    # Sort winners by win count (descending)
                    sorted_winners = sorted(self.winner_count.items(), key=lambda x: x[1], reverse=True)
                    
                    for player, wins in sorted_winners:
                        win_percentage = (wins / total_games * 100) if total_games > 0 else 0
                        f.write(f"{player}: {wins} wins ({win_percentage:.1f}%)\n")
                    
                    # Dealer statistics
                    dealer_wins = self.winner_count.get('dealer', 0)
                    f.write(f"\nDealer Win Rate: {dealer_wins} wins out of {total_games} games ({(dealer_wins/total_games*100) if total_games > 0 else 0:.1f}%)\n")
                else:
                    f.write("No games completed yet.\n")
                
                f.write("\n")
                
                # Card Statistics
                f.write("CARD DETECTION STATISTICS:\n")
                f.write("-" * 30 + "\n")
                if self.cards_counter:
                    total_cards = sum(self.cards_counter.values())
                    f.write(f"Total Cards Detected: {total_cards}\n\n")
                    
                    # Group by suits
                    suits = {'h': 'Hearts', 'd': 'Diamonds', 'c': 'Clubs', 's': 'Spades'}
                    for suit_symbol, suit_name in suits.items():
                        f.write(f"{suit_name}:\n")
                        suit_cards = {card: count for card, count in self.cards_counter.items() 
                                    if card.endswith(suit_symbol)}
                        if suit_cards:
                            for card, count in sorted(suit_cards.items()):
                                f.write(f"  {card}: {count}\n")
                        else:
                            f.write(f"  No {suit_name.lower()} detected\n")
                        f.write("\n")
                    
                    # All cards summary
                    f.write("ALL CARDS SUMMARY:\n")
                    sorted_cards = sorted(self.cards_counter.items(), key=lambda x: x[1], reverse=True)
                    for card, count in sorted_cards:
                        f.write(f"{card}: {count}\n")
                else:
                    f.write("No cards detected yet.\n")
                
                f.write("\n")
                
                # ROI Information
                f.write("REGION OF INTEREST (ROI) SETUP:\n")
                f.write("-" * 30 + "\n")
                if self.rois:
                    f.write(f"Total ROIs: {len(self.rois)}\n\n")
                    for i, roi in enumerate(self.rois, 1):
                        f.write(f"ROI {i}: {roi['name']} ({roi.get('type', 'rectangle')})\n")
                        if roi.get('type', 'rectangle') == 'rectangle':
                            f.write(f"  Coordinates: ({roi['x1']}, {roi['y1']}) to ({roi['x2']}, {roi['y2']})\n")
                        elif roi.get('type') == 'circle':
                            f.write(f"  Center: ({roi['center_x']}, {roi['center_y']}), Radius: {roi['radius']}\n")
                        elif roi.get('type') == 'polygon':
                            f.write(f"  Points: {roi['points']}\n")
                else:
                    f.write("No ROIs configured.\n")
                
                f.write("\n")
                
                # Manual Labels Information
                f.write("MANUAL LABELS:\n")
                f.write("-" * 30 + "\n")
                if self.manual_labels:
                    f.write(f"Total Manual Labels: {len(self.manual_labels)}\n\n")
                    for i, label in enumerate(self.manual_labels, 1):
                        f.write(f"Label {i}: {label['class_name']} (Frame {label['frame_number']})\n")
                        if 'hand' in label:
                            f.write(f"  Assigned to: {label['hand']}\n")
                else:
                    f.write("No manual labels added.\n")
                
                f.write("\n")
                f.write("=" * 60 + "\n")
                f.write("End of Game Logs\n")
                f.write("=" * 60 + "\n")
            
            # Also export JSON format for machine reading
            json_file = file_name.replace('.txt', '.json')
            export_data = {
                'export_date': datetime.now().isoformat(),
                'video_source': video_source,
                'winner_count': self.winner_count,
                'cards_counter': self.cards_counter,
                'total_games': sum(self.winner_count.values()) if self.winner_count else 0,
                'dealer_wins': self.winner_count.get('dealer', 0),
                'rois': self.rois,
                'manual_labels_count': len(self.manual_labels),
                'total_cards_detected': sum(self.cards_counter.values()) if self.cards_counter else 0
            }
            
            import json
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2)
            
            QMessageBox.information(
                self, "Logs Exported", 
                f"Game logs exported successfully!\n\n"
                f"Text format: {file_name}\n"
                f"JSON format: {json_file}\n\n"
                f"Summary:\n"
                f"• Total games: {sum(self.winner_count.values()) if self.winner_count else 0}\n"
                f"• Dealer wins: {self.winner_count.get('dealer', 0)}\n"
                f"• Cards detected: {sum(self.cards_counter.values()) if self.cards_counter else 0}"
            )
            
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export logs:\n{str(e)}")

    def update_winner_display(self):
        """Updated display to show rounds vs individual wins"""
        logger.debug(f"update_winner_display called with winner_count: {self.winner_count}")
        winner_stats_lines = ["Winner Stats:"]
        
        # Show ROUNDS (not sum of wins)
        winner_stats_lines.append(f"Total Rounds: {self.total_rounds}")
        winner_stats_lines.append("")
        
        # All ROI names
        all_names = set(self.winner_count.keys())
        all_names.update(roi['name'] for roi in self.rois)
        
        for name in sorted(all_names):
            wins = self.winner_count.get(name, 0)
            win_percentage = (wins / self.total_rounds * 100) if self.total_rounds > 0 else 0
            winner_stats_lines.append(f"• {name}: {wins} wins ({win_percentage:.1f}%)")
        
        # Dealer stats based on rounds, not wins
        if 'dealer' in all_names:
            dealer_wins = self.winner_count.get('dealer', 0)
            dealer_percentage = (dealer_wins / self.total_rounds * 100) if self.total_rounds > 0 else 0
            winner_stats_lines.append("")
            winner_stats_lines.append(f"House Edge: {dealer_percentage:.1f}%")
        
        winner_stats_text = "\n".join(winner_stats_lines)
        self.winner_stats_label.setText(winner_stats_text)
    def update_card_counter_display(self):
        """Update the card counter display (this is a persistent log)"""
        # card_stats_line = ["Card Counter (Total Log):"]
        # if self.cards_counter:
        #     for card, count in self.cards_counter.items():
        #         card_stats_line.append(f"{card}: {count}")
        # else:
        #     card_stats_line.append("No cards detected yet")
        # card_stats_text = "\n".join(card_stats_line)
        # self.card_stats_label.setText(card_stats_text)
        # self.winner_stats_label.repaint()
        # QApplication.processEvents()
        pass
        
    def clear_display_cards_only(self):
        """Smart clear: Clear display cards but keep card counter and winner logs"""
        
        # Clear display cards and hands
        self.persistent_cards.clear()
        self.blackjack_game.clear_hands()
        self.manual_labels.clear()
        
        # Reset frame counter
        self._frames_without_cards = 0
        
        # Update displays (but keep counters as logs!)
        self.update_manual_cards_display()
        

    def clear_all_cards_and_counters(self):
        """Clear everything including card counter and winner count logs"""
        
        # Clear everything including logs
        self.persistent_cards.clear()
        self.blackjack_game.clear_hands()
        self.cards_counter.clear()
        self.manual_labels.clear()
        self.winner_count.clear()
        
        # Reset frame counter
        self._frames_without_cards = 0
        
        # Force update all displays
        self.update_manual_cards_display()
        self.update_card_counter_display()
        self.update_winner_display()
        

    def add_perfomance_monitoring(self):
        self.performance_stats = {
            'frames_processed': 0,
            'total_time': 0,
            'avg_fps': 0,
            'detection_time': 0,
            'display_time': 0,
        }

    def update_performance_stats(self, frame_time, detection_time, display_time):
        self.performance_stats['frames_processed'] += 1
        self.performance_stats['total_time'] += frame_time
        self.performance_stats['detection_time'] += detection_time
        self.performance_stats['display_time'] += display_time

        if self.performance_stats['total_time'] % 30 == 0:
            avg_time = self.performance_stats['total_time'] / self.performance_stats['frames_processed']
            self.performance_stats['avg_fps'] = 1.0 / avg_time if avg_time > 0 else 0

        logger.info(f"Performance: Frame Time: {frame_time:.3f}s, Detection Time: {detection_time:.3f}s, Display Time: {display_time:.3f}s, Avg FPS: {self.performance_stats['avg_fps']:.2f}")

    def clear_old_session_data(self):
        """Clear old session data when switching video sources"""
        
        # Clear all persistent cards and hands
        self.persistent_cards.clear()
        self.blackjack_game.clear_hands()
        self.total_rounds = 0
        # Clear manual labels
        self.manual_labels.clear()
        
        # FIXED: Clear ROI lists and counts
        self.rois.clear()
        self.winner_count.clear()
        self.cards_counter.clear()
        
        # Reset frame counters
        self._frames_without_cards = 0
        if hasattr(self, '_hand_complete_frames'):
            self._hand_complete_frames = 0
        
        # Update all displays
        self.update_manual_cards_display()
        self.update_card_counter_display()
        self.update_winner_display()
        self.update_side_panel()  # Update ROI list display
        

    def handle_capture_error(self):
        self.capture_error_count = getattr(self, 'capture_error_count', 0) + 1 
        
        if self.capture_error_count > 5:
            QMessageBox.warning(self, "Capture Failed", "Window capture failed multiple times. stopping capture.")
            self.capture_mode = False
            self.pause_video()
        time.sleep(0.1)
        return True

    def preprocess_frame_for_detection(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

        if frame.shape[0] > 1080:
            enhanced = cv2.resize(enhanced, (frame.shape[1]//3, frame.shape[1]//3), cv2.INTER_LINEAR)
        return enhanced

    def filter_detections(self, boxes):
        if not boxes:
            return []
        
        filtered = []

        for box in boxes:
            conf = float(box.conf)

            adaptive_threshold = self.get_adaptive_conf_threshold(box)
            if conf >= adaptive_threshold:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                width = x2 - x1
                height = y2 - y1
                if width < 20 or height < 30:
                    continue
                
                aspect_ratio = width/height
                if aspect_ratio < 0.5 or aspect_ratio > 1.2:
                    continue
                filtered.append(box)
        return filtered
    
    def get_adaptive_conf_threshold(self, box):
        base_threshold = conf_threshold

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        area = (x2 - x1) * (y2 - y1)

        if area > 5000:
            return base_threshold - 0.1
        elif area < 1500:
            return base_threshold + 0.1
        else:
            return base_threshold
        
    def preprocess_frame_for_yolo(self, original_frame):
        yolo_frame = original_frame.copy()

        height, width = yolo_frame.shape[:2]

        target_size = 640

        if width > height:
            new_width = target_size
            new_height = int(height * (target_size / width))
        else:
            new_height = target_size
            new_width = int(width * (target_size / height))

        new_width = (new_width // 32) * 32
        new_height = (new_height // 32) * 32

        yolo_frame = cv2.resize(yolo_frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

        lab = cv2.cvtColor(yolo_frame, cv2.COLOR_BGR2LAB)
        l, a, b= cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)

        yolo_frame = cv2.merge([l,a,b])
        yolo_frame = cv2.cvtColor(yolo_frame, cv2.COLOR_LAB2BGR)

        yolo_frame = cv2.bilateralFilter(yolo_frame, 9, 75,75)
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])

        yolo_frame = cv2.filter2D(yolo_frame, -1, kernel)

        return yolo_frame, (width / new_width, height / new_height)

    def ensure_winner_count_keys(self):
        """Ensure winner_count has keys for all ROIs and dealer."""
        # Add all current ROIs to winner count
        for roi in self.rois:
            if roi['name'] not in self.winner_count:
                self.winner_count[roi['name']] = 0
        
        # Always ensure dealer exists
        if 'dealer' not in self.winner_count:
            self.winner_count['dealer'] = 0
        
        # Force update the display
        self.update_winner_display()


    def cleanup_stale_cards(self, current_detections):
        if not hasattr(self, '_card_last_seen'):
            self._card_last_seen = {}
        
        current_frame = getattr(self, 'current_frame_number', 0)
        stale_threshold = 30
        for detection in current_detections:
            card_name = detection['card_name']
            center_x = (detection['original_coords'][0] + detection['original_coords'][2]) // 2
            center_y = (detection['original_coords'][1] + detection['original_coords'][3]) // 2

            for card_key, card_data in self.persistent_cards.items():
                if (card_data['name'] == card_name and abs(card_data['position'][0] - center_x) < 50 and abs(card_data['position'][1] - center_y) < 50):
                    self._card_last_seen[card_key] = current_frame
                    break
        stale_keys = []
        for card_key, card_data in self.persistent_cards.items():
            if (not card_data.get('manual_label', False) and card_key not in self._card_last_seen or current_frame - self._card_last_seen[card_key] - stale_threshold):
                stale_keys.append(card_key)   

        for key in stale_keys:
            card_data = self.persistent_cards[key]
            hand_name = card_data.get('hand')
            if hand_name and hand_name in self.blackjack_game.hands:
                hand = self.blackjack_game.hands[hand_name]
                for card in hand.cards[:]:
                    if str(card).lower() == card_data['name'].lower():
                        hand.cards.remove(card)
                        break
            del self.persistent_cards[key]
            if key in self._card_last_seen:
                del self._card_last_seen[key]   


    def process_frame_with_yolo(self, frame):
        """Process frame with YOLO detection (common for all capture modes)""" 
        # Keep original frame for display
        self.current_frame_number += 1
        display_frame = frame.copy()

        # Store ORIGINAL frame dimensions
        original_height, original_width = frame.shape[:2]

        # FIXED: Resize frame to YOLO inference size (640x640)
        yolo_size = 420
        yolo_frame = cv2.resize(frame, (yolo_size, yolo_size))
        
        # Calculate scale factors to map back to original
        scale_x = original_width / yolo_size
        scale_y = original_height / yolo_size
        
        # Run YOLO detection on 640x640 frame
        results = model(yolo_frame)[0]
        
        # Process detections and map coordinates back to original frame
        mapped_detections = []
        training_detections = []
        
        if results.boxes:
            for box in results.boxes:
                conf = float(box.conf)
                if conf >= conf_threshold:
                    class_id = int(box.cls[0])
                    card_name = model.names[class_id]
                    
                    if card_name.lower() in ['chips']:
                        continue

                    # Get coordinates from 640x640 inference
                    yolo_x1, yolo_y1, yolo_x2, yolo_y2 = map(int, box.xyxy[0])
                    
                    # FIXED: Scale coordinates back to original frame size
                    orig_x1 = int(yolo_x1 * scale_x)
                    orig_y1 = int(yolo_y1 * scale_y)
                    orig_x2 = int(yolo_x2 * scale_x)
                    orig_y2 = int(yolo_y2 * scale_y)
                    
                    # Clamp to original frame bounds
                    orig_x1 = max(0, min(original_width - 1, orig_x1))
                    orig_y1 = max(0, min(original_height - 1, orig_y1))
                    orig_x2 = max(0, min(original_width - 1, orig_x2))
                    orig_y2 = max(0, min(original_height - 1, orig_y2))

                    mapped_detections.append({
                        'box': box,
                        'conf': conf,
                        'class_id': class_id,
                        'card_name': card_name,
                        'original_coords': (orig_x1, orig_y1, orig_x2, orig_y2),
                        'yolo_coords': (yolo_x1, yolo_y1, yolo_x2, yolo_y2)
                    })


        # Filter card detections only (excluding chips)
        card_detection_only = []
        for det in mapped_detections:
            card_name = det['card_name']
            if card_name.lower() not in ['chips']:
                card_detection_only.append(det)


        # Initialize tracking variables
        if not hasattr(self, '_frames_without_cards'):
            self._frames_without_cards = 0
            
        if not hasattr(self, '_last_hands_snapshot'):
            self._last_hands_snapshot = None

        #Process new cards FIRST, then handle snapshot logic
        new_cards_this_frame = []
        for detection in mapped_detections:
            orig_x1, orig_y1, orig_x2, orig_y2 = detection['original_coords']
            center_x = (orig_x1 + orig_x2) // 2
            center_y = (orig_y1 + orig_y2) // 2
            card_name = detection['card_name']
            conf = detection['conf']
            class_id = detection['class_id']
            
            if card_name.lower() not in ['chips', 'chip']:
                #Check for existing card with same name and position
                existing_card_key = same_position(center_x, center_y, card_name, self.persistent_cards)
                
                if existing_card_key:
                    # Existing card found - compare confidence
                    existing_conf = self.persistent_cards[existing_card_key]['confidence']
                    if conf > existing_conf:
                        # New detection has higher confidence - update existing
                        logger.info(f"UPDATING CARD (higher conf): {card_name} from {existing_conf:.2f} to {conf:.2f} at ({center_x}, {center_y})")
                        
                        # Update existing card position and details
                        self.persistent_cards[existing_card_key]['position'] = (center_x, center_y)
                        self.persistent_cards[existing_card_key]['box'] = (orig_x1, orig_y1, orig_x2, orig_y2)
                        self.persistent_cards[existing_card_key]['confidence'] = conf
                        
                        # Re-assign to hand in case it moved to different ROI
                        old_hand = self.persistent_cards[existing_card_key].get('hand')
                        new_hand = self.assign_card_to_hand(center_x, center_y)
                        
                        if old_hand != new_hand:
                            logger.info(f"CARD MOVED TO DIFFERENT HAND: {card_name} from {old_hand} to {new_hand}")
                            
                            # Remove from old hand
                            if old_hand and old_hand in self.blackjack_game.hands:
                                old_hand_obj = self.blackjack_game.hands[old_hand]
                                for card in old_hand_obj.cards[:]:
                                    if str(card).lower() == card_name.lower():
                                        old_hand_obj.cards.remove(card)
                                        break
                            
                            # Add to new hand
                            if new_hand:
                                self.blackjack_game.add_card_to_hand(new_hand, card_name)
                            
                            # Update persistent card data
                            self.persistent_cards[existing_card_key]['hand'] = new_hand
                    else:
                        # New detection has lower or equal confidence - skip to avoid duplicates
                        logger.info(f"SKIPPING LOWER CONF CARD: {card_name} (existing: {existing_conf:.2f}, new: {conf:.2f})")
                        continue  # Do not add or update
                else:
                    # No existing card - add as new
                    logger.info(f"NEW CARD: {card_name} at ({center_x}, {center_y}) with conf {conf:.2f}")
                    
                    hand_name = self.assign_card_to_hand(center_x, center_y)
                    
                    if hand_name:
                        logger.info(f"ADDING to blackjack: {card_name} → {hand_name}")
                        self.blackjack_game.add_card_to_hand(hand_name, card_name)
                    else:
                        logger.info(f"NO HAND ASSIGNED for {card_name}")

                    display_x, display_y, stack_num = get_stack_position(center_x, center_y, self.persistent_cards)
                    card_key = f"{center_x}_{center_y}_{card_name}_{int(time.time())}"  
                    self.persistent_cards[card_key] = {
                        'name': card_name,
                        'class_id': class_id, 
                        'position': (center_x, center_y),
                        'box': (orig_x1, orig_y1, orig_x2, orig_y2),
                        'confidence': conf,
                        'stack_num': stack_num,
                        'hand': hand_name,
                        'manual': False,
                        'manual_label': False
                    }
                    new_cards_this_frame.append(card_name)


        # NOW handle snapshot logic AFTER cards are processed
        actual_cards_in_frame = len(card_detection_only) > 0

        logger.info(f"FRAME STATE: actual_cards={actual_cards_in_frame}, frames_without={self._frames_without_cards}")
        logger.info(f"HANDS STATE: {[(name, len(hand.cards)) for name, hand in self.blackjack_game.hands.items()]}")
        logger.info(f" HANDS DETAIL: {[(name, [str(card) for card in hand.cards]) for name, hand in self.blackjack_game.hands.items()]}")
        
        # FIXED: Check for dealer hand specifically
        dealer_exists = 'dealer' in self.blackjack_game.hands and len(self.blackjack_game.hands['dealer'].cards) > 0
        player_hands_exist = any(name != 'dealer' and len(hand.cards) > 0 for name, hand in self.blackjack_game.hands.items())


        if actual_cards_in_frame and not self.round_active:
            hands_with_cards = {name: hand for name, hand in self.blackjack_game.hands.items() if len(hand.cards) > 0}
            if hands_with_cards:
                self.round_active = True
                self._last_hands_snapshot = copy.deepcopy(self.blackjack_game.hands)

        # End round when no cards detected and round is active
        elif not actual_cards_in_frame and self.round_active:
            logger.info("ENDING ROUND: No cards detected, calculating winners")
            logger.info(f"FINAL HANDS: {[(name, len(hand.cards)) for name, hand in self._last_hands_snapshot.items()]}")
            logger.info(f"FINAL DETAIL: {[(name, [str(card) for card in hand.cards]) for name, hand in self._last_hands_snapshot.items()]}")
            
            # Trigger winner calculation
            winners = self.compute_winners_from_hands(self._last_hands_snapshot)
            
            # End round
            self.round_active = False
            self.clear_display_cards_only()
            self._last_hands_snapshot = None

        
        # Save snapshot WHEN we have cards AND hands are populated
        if actual_cards_in_frame and len(self.blackjack_game.hands) > 0:
            # Only save snapshot if hands actually have cards
            hands_with_cards = {name: hand for name, hand in self.blackjack_game.hands.items() if len(hand.cards) > 0}
            if hands_with_cards:
                self._last_hands_snapshot = copy.deepcopy(self.blackjack_game.hands)

                self._frames_without_cards = 0
        
        # Handle no cards case
        if not actual_cards_in_frame:
            self._frames_without_cards += 1
            logger.info(f"NO CARDS: Frame {self._frames_without_cards} without cards")
            
            # Trigger winner calculation on first frame without cards
            if self._frames_without_cards == 1 and self._last_hands_snapshot:
                logger.info("TRIGGERING WINNER CALCULATION!")
                logger.info(f"SNAPSHOT HANDS: {[(name, len(hand.cards)) for name, hand in self._last_hands_snapshot.items()]}")
                logger.info(f"SNAPSHOT DETAIL: {[(name, [str(card) for card in hand.cards]) for name, hand in self._last_hands_snapshot.items()]}")
                
                # FIXED: Enhanced winner calculation with detailed debugging
                winners = self.compute_winners_from_hands(self._last_hands_snapshot)
                logger.info(f"WINNERS CALCULATED: {winners}")
                self._last_hands_snapshot = None
            
            # Clear display after threshold
            elif self._frames_without_cards >= 30:
                self.clear_display_cards_only()
                self._frames_without_cards = 0

        # Handle data collection for training
        self.data_collection_counter += 1
        if self.data_collection_counter >= self.data_collection_interval:
            if mapped_detections: 
                for detection in mapped_detections:
                    orig_x1, orig_y1, orig_x2, orig_y2 = detection['original_coords']
                    training_detections.append({
                        'class_id': detection['class_id'],
                        'bbox': (orig_x1, orig_y1, orig_x2, orig_y2),
                        'confidence': detection['conf'],
                        'class_name': detection['card_name']
                    })
            
            self.auto_save_training_data(frame, training_detections)
            self.data_collection_counter = 0

        # Update card counter for NEW cards only
        for card_name in new_cards_this_frame:
            self.cards_counter[card_name] = self.cards_counter.get(card_name, 0) + 1

        # --- Draw overlays on DISPLAY frame ---
        for card_data in self.persistent_cards.values():
            x, y = card_data['position']
            name = card_data['name']
            x1, y1, x2, y2 = card_data['box']
            
            # Different color for manual vs detected cards
            if card_data.get('manual_label', False):
                color = (255, 0, 255)  # Magenta for manual cards
                text = f"{name}"
            else:
                color = (0, 0, 255)  # Red for detected cards
                text = name
                
            cv2.putText(display_frame, text, (x - 10, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

        # Draw manual labeling box if in manual mode
        if (self.manual_labeling_mode and 
            self.manual_box_start and 
            self.manual_box_current):
            x1, y1 = self.manual_box_start
            x2, y2 = self.manual_box_current
            cv2.rectangle(display_frame, 
                        (min(x1, x2), min(y1, y2)), 
                        (max(x1, x2), max(y1, y2)), 
                        (255, 0, 255), 2)  
            cv2.putText(display_frame, "Manual Labeling", 
                    (min(x1, x2), min(y1, y2) - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 255), 1)

        # Draw ROI editing if active
        if self.roi_editing_mode and hasattr(self.label, 'editing_roi') and self.label.editing_roi:
            roi = self.label.editing_roi
            if roi.get('type', 'rectangle') == 'rectangle':
                x1, y1, x2, y2 = int(roi['x1']), int(roi['y1']), int(roi['x2']), int(roi['y2'])
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            elif roi.get('type') == 'circle':
                cx, cy, radius = int(roi['center_x']), int(roi['center_y']), int(roi['radius'])
                cv2.circle(display_frame, (cx, cy), radius, (255, 0, 0), 2)
            elif roi.get('type') == 'polygon':
                points = roi['points']
                if len(points) >= 3:
                    pts = np.array(points, np.int32)
                    pts = pts.reshape((-1, 1, 2))
                    cv2.polylines(display_frame, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

        # Draw ROI drawing preview if active
        if (self.roi_drawing_mode and hasattr(self.label, 'roi_type') and 
            self.current_roi_start and hasattr(self, "current_mouse_pos")):
            roi_type = self.label.roi_type
            if roi_type == 'rectangle':
                x1, y1 = self.current_roi_start
                x2, y2 = getattr(self, "current_mouse_pos", self.current_roi_start)
                cv2.rectangle(display_frame, (min(x1, x2), min(y1, y2)), 
                            (max(x1, x2), max(y1, y2)), (0, 0, 255), 1)
                cv2.putText(display_frame, f"Drawing {roi_type}", 
                        (min(x1, x2), min(y1, y2) - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)
            elif roi_type == 'circle':
                cx, cy = self.current_roi_start
                x2, y2 = getattr(self, "current_mouse_pos", self.current_roi_start)
                radius = int(((cx - x2)**2 + (cy - y2)**2)**0.5)
                cv2.circle(display_frame, (cx, cy), radius, (0, 0, 255), 1)
                cv2.putText(display_frame, f"Drawing {roi_type}", 
                        (cx + 5, cy - 15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)

        # Draw ROIs and hand values on display frame
        display_frame = self.draw_rois(display_frame)
        display_frame = self.draw_hand_values(display_frame)

        # Update displays
        self.update_card_counter_display()
        self.update_manual_cards_display()
        self.update_detected_cards_display()
        # Convert and display the DISPLAY frame
        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        q_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Store frame dimensions for coordinate mapping
        self.frame_height, self.frame_width = h, w
        
        # Scale the image to fit the label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(
            self.label.size(), 
            Qt.KeepAspectRatio, 
            Qt.SmoothTransformation
        )

        self.label.setPixmap(scaled_pixmap)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = VideoPlayer(video_source=None, rois=[])
    window.resize(1000, 800)
    window.show()
    sys.exit(app.exec())