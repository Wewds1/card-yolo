import win32gui
from PIL import ImageGrab
import cv2
import numpy as np

def list_windows():
    hwnds = []
    def enum_callback(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd)
            if title.strip():
                hwnds.append((hwnd, title))
    win32gui.EnumWindows(enum_callback, None)
    return hwnds

def choose_window():
    windows = list_windows()
    print("\nAvailable Windows:\n")
    for i, (hwnd, title) in enumerate(windows):
        print(f"[{i}] {title}")
    choice = int(input("\nEnter number of window to capture: "))
    return windows[choice][0], windows[choice][1]

def capture_window(hwnd):
    rect = win32gui.GetWindowRect(hwnd)  # (x1, y1, x2, y2)
    img = ImageGrab.grab(bbox=rect)      # screenshot that region
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

if __name__ == "__main__":
    hwnd, title = choose_window()
    print(f"\nCapturing window: {title}")

    while True:
        frame = capture_window(hwnd)
        cv2.imshow("Window Capture", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()