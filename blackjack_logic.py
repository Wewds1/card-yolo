import math 
import cv2
from ultralytics import YOLO
from roi_maker import ROI
from card_margins import same_position, get_stack_position 

class BlackJackCard:
    def __init__(self, name, value, suit=None):
        self.name = name
        self.value = value
        self.suit = suit
        
    def get_blackjack_value(self):
        if self.name in ['jd', 'js', 'jh', 'jc', 'qd', 'qs', 'qh', 'qc', 'kd', 'ks', 'kh', 'kc']:
            return 10
        elif self.name in ['ad', 'as', 'ah', 'ac']:
            return 11 
        else:
            try:
                return int(self.name)
            except:
                return 0
            
    
class BlackJackHand:
    def __init__(self, hand_id):
        self.cards = []
        self.hand_id = hand_id
        self.is_dealer = False
    
    def add_card(self, card):
        if not any(c.name == card.name for c in self.cards):
            self.cards.append(card)
    
    def remove_card(self, card_name):
        self.cards = [c for c in self.cards if c.name != card_name]
    
    def get_value(self):
        total = 0
        aces = 0
        
        for card in self.cards:
            value = card.get_blackjack_value()
            if card.name in ['ad', 'as', 'ah', 'ac']:
                aces += 1
            elif card.name in ['2d', '2s', '2h', '2c']:
                total += 2
            elif card.name in ['3d', '3s', '3h', '3c']:
                total += 3
            elif card.name in ['4d', '4s', '4h', '4c']:
                total += 4  
            elif card.name in ['5d', '5s', '5h', '5c']: 
                total += 5
            elif card.name in ['6d', '6s', '6h', '6c']:
                total += 6
            elif card.name in ['7d', '7s', '7h', '7c']:
                total += 7
            elif card.name in ['8d', '8s', '8h', '8c']:
                total += 8
            elif card.name in ['9d', '9s', '9h', '9c']:
                total += 9
            elif card.name in ['10d', '10s', '10h', '10c']:
                total += 10
            total += value
        
        while total > 21 and aces > 0:
            total -= 10
            aces -= 1
        
        return total
    
    def is_blackjack(self):
        return len(self.cards) == 2 and self.get_value() == 21
    
    def is_bust(self):
        return self.get_value() > 21
    
    def get_status(self):
        value = self.get_value()
        if self.is_blackjack():
            return f"BlackJack! ({value})"
        elif self.is_bust():
            return f"Bust! ({value})"
        elif value == 21:
            return f"21! ({value})"
        else: 
            return f"Value: ({value})"
        


class BlackJackGame:
    def __init__(self):
        self.hands = {}
        # Create dealer hand in self.hands for consistency
        self.hands['dealer'] = BlackJackHand("dealer")
        self.hands['dealer'].is_dealer = True
        self.cards = []  # If still needed, but seems unused
    
    def create_hand(self, hand_id):
        if hand_id not in self.hands:
            self.hands[hand_id] = BlackJackHand(hand_id)
    
    def add_card_to_hand(self, hand_id, card_name):
        # Unified: Always add to self.hands
        if hand_id not in self.hands:
            self.create_hand(hand_id)
        card = BlackJackCard(card_name, 0)
        self.hands[hand_id].add_card(card)
    
    def hand_status(self, hand_id):
        # Simplified: Check self.hands only
        if hand_id in self.hands:
            return self.hands[hand_id].get_status()
        else:
            return "Hand not found"
    
    def clear_hands(self):
        self.hands.clear()
        # Recreate dealer hand
        self.hands['dealer'] = BlackJackHand("dealer")
        self.hands['dealer'].is_dealer = True
        print("All hands cleared")
    
class BlackJackCardDetector:
    def __init__(self, model):
        self.model = YOLO(model)
        self.game = BlackJackGame()
        self.persistent_cards = {}
        self.confidence_threshold = 0.80
        self.roi_manager = ROI()
        
        
    def assign_card_to_hand(self, center_x, center_y):
        for roi in self.roi_manager.rois:
            (start, end, roi_name) = roi
            x1, y1 = start
            x2, y2 = end
            if x1 <= center_x <= x2 and y1 <= center_y <= y2:
                return roi_name
        return "Unknown"
    
    def process_frame(self, frame):
        results = self.model(frame)[0]
        
        any_cards_in_frame = len(results.boxes) > 0 if results.boxes else False
        
        if not any_cards_in_frame:
            print("No cards detected in frame")
            return
        
        current_frame_cards = set()
        
        for box in results.boxes:
            conf = float(box.conf)
            
            # Debug output
            print(f"Detection confidence: {conf:.2f}")
            
            if conf < self.confidence_threshold:
                print(f"Skipped - below threshold {self.confidence_threshold}")
                continue
                
            class_id = int(box.cls[0])
            card_name = self.model.names[class_id] if hasattr(self.model, 'names') else str(class_id)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            print(f"Detected: {card_name} at ({center_x}, {center_y})")

            roi_name = self.assign_card_to_hand(center_x, center_y)
            print(f"Assigned to ROI: {roi_name}")
            
            if not same_position(center_x, center_y, card_name, self.persistent_cards):
                self.game.add_card_to_hand(roi_name, card_name)
                print(f"Added {card_name} to {roi_name}")

                card_key = f"{center_x}_{center_y}_{card_name}"
                self.persistent_cards[card_key] = {
                    'name': card_name,
                    'class_id': class_id,
                    'position': (center_x, center_y),
                    'roi_name': roi_name,
                    'confidence': conf 
                }
            else:
                print(f"Card {card_name} already exists at this position")
                
            current_frame_cards.add(f"{center_x}_{center_y}_{card_name}")
        
    def draw_hand_values(self, frame):
        y_offset = 30
        for hand_id in ['dealer'] + list(self.game.hands.keys()):
            status = self.game.hand_status(hand_id)
            cv2.putText(frame, f"{hand_id}: {status}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 20

        return frame
    
    def draw_roi(self, frame):
        for roi in self.roi_manager.rois:
            (start, end, roi_name) = roi
            cv2.rectangle(frame, start, end, (0, 255, 0), 2)
            cv2.putText(frame, roi_name, (start[0] + 5, start[1] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return frame



if __name__ == "__main__":
    import torch
    
    # Add device setup like main_logic.py
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Initialize detector with your model path
    detector = BlackJackCardDetector('yolo_model_latest3/weights/best.pt')
    detector.model.to(device)  # Move model to GPU if available
    
    # Lower confidence threshold for testing
    detector.confidence_threshold = 0.5  # Try lower threshold first
    
    # Set up ROIs manually (adjust coordinates for your video)
    detector.roi_manager.rois = [
        ((200, 100), (500, 250), "dealer"),
        ((100, 350), (300, 500), "player1"),
        ((400, 350), (600, 500), "player2"),
    ]
    
    # Open video
    cap = cv2.VideoCapture('c0.mp4')
    
    if not cap.isOpened():
        print("Error: Cannot open video file")
        exit()
    
    print("Video opened successfully")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video")
            break
        
        # Process frame
        detector.process_frame(frame)
        
        # Draw ROIs and hand values
        frame = detector.draw_roi(frame)
        frame = detector.draw_hand_values(frame)
        
        cv2.imshow('Blackjack Detection', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            detector.game.clear_hands()
            detector.persistent_cards.clear()
            print("Hands cleared")
    
    cap.release()
    cv2.destroyAllWindows()

