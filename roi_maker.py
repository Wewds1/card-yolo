import cv2



class ROI:
    def __init__(self):
        self.rois = []
        self.drawing = False
        self.start_point = None
        self.end_point = None
        self.current_name = "player1"
        self.available_names = []
        self.name_index = 0
    
    
    def create_roi(self,event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end_point = (x,y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            self.end_point = (x,y)
            roi_name = self.current_name
            roi_name = f"{self.current_name}_{len(self.rois) + 1}"
            self.rois.append((self.start_point, self.end_point, roi_name))
            self.next_name()
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            for i, roi in enumerate(self.rois):
                start, end, name = roi
                if start[0] <= x <=end[0] and start[1] <= y <= end[1]:
                    deleted = self.rois.pop(i)
                    print(f"Deleted Roi: {deleted}")
                    break
    
    def draw_rois(self, frame):
        for roi in self.rois:
            start, end, roi_name = roi
            cv2.rectangle(frame, start, end, (0, 255, 0), 2)
            
        if self.drawing and self.start_point and self.end_point:
            cv2.rectangle(frame, self.start_point, self.end_point, (255, 0, 0), 2)
        
        return frame
    
    def next_name(self):
        self.name_index = (self.name_index + 1) % len(self.available_names)
        self.current_name = self.available_names[self.name_index]

    def set_custom_name(self, name):
        self.current_name = name

    
    def clear_rois(self):
        self.rois.clear()

    def delete_roi(self, roi_name):
        if self.rois:
            deleted = self.rois.pop()

    def save_rois(self, filename):
        with open(filename, 'w') as f:
            for roi in self.rois:
                start, end, roi_name = roi
                f.write(f"{roi_name},{start[0]},{start[1]},{end[0]},{end[1]}\n")
    

    def load_rois(self, filename):
        try:
            self.rois.clear()
            with open(filename, 'r') as f:
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) == 5:
                        name, x1, y1, x2, y2 = parts
                        start = (int(x1), int(y1))
                        end = (int(x2), int(y2))
                        self.rois.append((start, end, name))
        except FileNotFoundError:
            print(f"File {filename} not found. No ROIs loaded.")

    @staticmethod
    def create_rois_blackjack(video_path):
        cap = cv2.VideoCapture(video_path)
        roi_maker = ROI()
        
        if not cap.isOpened():
            print("Error Opening Video")
            return None
    
        cv2.namedWindow("Frame")
        cv2.setMouseCallback("Frame", roi_maker.create_roi)

        while True:
            ret, frame = cap.read()

            if not ret:
                break
            
            display_frame = roi_maker.draw_rois(frame.copy())
            cv2.imshow("Frame", display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('d'):
                roi_maker.set_custom_name("dealer")
            elif key == ord('1'):
                roi_maker.set_custom_name("player1")
            elif key == ord('2'):
                roi_maker.set_custom_name("player2")
            elif key == ord('3'):
                roi_maker.set_custom_name("player3")
            elif key == ord('4'):
                roi_maker.set_custom_name("player4")
            elif key == ord('c'):
                roi_maker.clear_rois()
            elif key == ord('n'):
                custom_name = roi_maker.set_custom_name(roi_maker.current_name)
                print(f"Next ROI: {custom_name}")
            elif key == ord('s'):
                roi_maker.save_rois("rois.txt")
            elif key == ord('l'):
                roi_maker.load_rois("rois.txt")
            elif key == ord('x'):
                roi_maker.delete_roi(roi_maker.current_name)
        cap.release()
        cv2.destroyAllWindows()
        return roi_maker.rois

if __name__ == "__main__":
    created_rois = ROI.create_rois_blackjack("c0.mp4")
    if created_rois:
        print("Created ROIs:")
        for roi in created_rois:
            print(roi)
    else:
        print("No ROIs created.")

