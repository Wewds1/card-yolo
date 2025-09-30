conf_threshold = 0.6
enhanced_detection = True
temporal_filtering = True

class TemporalCardFilter:
    def __init__(self, memory_frames=10, confidence_boost=0.1):
        self.memory_frames = memory_frames
        self.confidence_boost = confidence_boost
        self.card_history = []


    def update_and_filter (self, detections):
        current_frame_cards = set()
        boosted_detections = []


        for detection in detections:
            x1, y1, x2, y2 = detection['box']
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) //2
            class_id = detection['class_id']
            conf = detection['conf']

            #Position Key
            pos_key = (round(center_x / 20) * 20, round(center_y/20)*20, class_id)
            current_frame_cards.add(pos_key)

            #Update history
            if pos_key not in self.card_history:
                self.card__history[pos_key] = 0

            self.card_history[pos_key].append(conf)

            #Keep Recent History
            if len(self.card_history[pos_key]) > self.memory_frames:
                self.card_history[pos_key] = self.card_history[pos_key][-self.memory_frames:]

            history_len = len(self.card_history[pos_key])
            avg_conf = sum(self.card_history[pos_key]) / history_len

            if history_len >= 3:
                boosted_conf = min(1.0, conf + (self.confidence_boost * (history_len / self.memory_frames)))
            else:
                boosted_conf = conf

            boosted_detection = detection.copy()
            boosted_detection['conf'] = boosted_conf
            boosted_detection['temporal_boost'] = boosted_conf - conf
            boosted_detections.append(boosted_detection)

        keys_to_remove = []
        for pos_key in self.card_history:
            if pos_key not in current_frame_cards:
                keys_to_remove.append(pos_key)

        for key in keys_to_remove:
            del self.card_history[key]


        return boosted_detections
    
        