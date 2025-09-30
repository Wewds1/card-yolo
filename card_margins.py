import math

margin_distance = 50
stack_offset = 20

def get_distance(pos1, pos2):
    return math.sqrt((pos1[0] - pos2[0])**2 +  (pos1[1] - pos2[1])**2)


def close_to_margin(center_x, center_y, existing_cards):
    new_pos = (center_x, center_y)
    
    for cards in existing_cards.values():
        existing_positions = cards['position']
        
        if get_distance(new_pos, existing_positions) < margin_distance:
            return True
    return False

def same_position(center_x, center_y, card_name, persistent_cards, tolerance=50):
    for existing_key, existing_card in persistent_cards.items():
        existing_x, existing_y = existing_card['position']
        existing_name = existing_card['name']

        distance  = ((center_x  - existing_x)**2 + (center_y - existing_y)**2)**0.5
        if existing_name == card_name and distance <= tolerance:
            return existing_key
    return None


def get_stack_position(center_x, center_y, existing_cards, margins=50):
    
    stack_count = 0
    for card_data in existing_cards.values():
        existing_pos = card_data['position']
        distance = get_distance((center_x, center_y), existing_pos)
        if distance < margins:
            stack_count += 1
            
    display_x = center_x + (stack_count * stack_offset)
    display_y = center_y + (stack_count * stack_offset)
    return display_x, display_y, stack_count


















# def get_models():
#     models = {}
#     models['primary'] = YOLO(get_model_path()).to(device)

#     try:
#         models['secondary'] = YOLO('best2.pt').to(device)
        
#     except Exception as e:
#         print(f'cant load the second model')
#     return models


# def ensemble_detect(frame, models, weights=None):
#     if weights is None:
#         weights = {'primary': 0.7, 'secodary': 0.5}

#     results = {}
#     merged_boxes = []


#     for model_name, model in models.items():
#         if model_name in weights:
#             start_time = time.time()
#             results[model_name] = model(frame, verbose=False)[0]

#     if len(results) == 1:
#         return next(iter(results.values()))
    

#     all_boxes = []
#     for model_name, result in results.items():
#         if not result.boxes:
#             continue

#         model_weight = weights.get(model_name, 1.0/ len(models))

#         for box in result.boxes:
#             x1, y1, x2, y2 = map(int, box.xyxy[0])
#             class_id = int(box.cls[0])
#             conf = float(box.conf) * model_weight

#             all_boxes.append({
#                 'xyxy': [x1, y1, x2, y2],
#                 'class_id': class_id,
#                 'conf': conf,
#                 'moodel': model_name
#             })
#     if not all_boxes:
#         return results['primary']

#     grouped_boxes = []
#     while all_boxes:
#         base_box = all_boxes.pop(0)
#         group = [base_box]

#         i = 0

#         while i < len(all_boxes):
#             box = all_boxes[i]
#             if same_class_and_overlaps(base_box, box):
#                 group.append(box)
#                 all_boxes.pop(i)

#             else:
#                 i += 1
#         grouped_boxes.append(group)
#     for group in grouped_boxes:
#         if len(group) == 1: 
#             box_data = group[0]
#             merged_boxes.append({
#                 'xyxy': box_data['xyxy'],
#                 'class_id': box_data['class_id'],
#                 'conf': box_data['conf']
#             })
#         else:
#             merged_box = merged_boxes(group)
#             merged_boxes.append(merged_box)

#     merged_boxes.sort(key=lambda x: x['conf'], reverse= True)

#     primary_result = results['primary']

#     for box in merged_boxes:
#         if box['conf'] >= 0.3:
#             primary_result.boxes.append(box)

#     return primary_result

        
# def same_class_and_overlaps(box1, box2, iou_threshold=0.5):
#     if box1['class_id'] != box2['class_id']:
#         return False

#     box1_xyxy = box1['xyxy']
#     box2_xyxy = box2['xyxy']
    
#     x1 = max(box1_xyxy[0], box2_xyxy[0])
#     y1 = max(box1_xyxy[1], box2_xyxy[1])
#     x2 = min(box1_xyxy[2], box2_xyxy[2])
#     y2 = min(box1_xyxy[3], box2_xyxy[3])

#     if x1 >= x2 or y1 >= y2:
#         return False

#     intersection = (x2 - x1) * (y2 - y1)

#     box1_area = (box1_xyxy[2] - box1_xyxy[0]) * (box1_xyxy[3] - box1_xyxy[1])
#     box2_area = (box2_xyxy[2] - box2_xyxy[0]) * (box2_xyxy[3] - box2_xyxy[1])

#     union = box1_area + box2_area - intersection
#     iou = intersection / union if union > 0 else 0

#     return iou >= iou_threshold


# def merged_boxes(boxes):
#     total_conf = sum(box['conf'] for box in boxes)


#     if total_conf == 0:
#         x1 = sum(box['xyxy'][0] for box in boxes) / len(boxes)
#         y1 = sum(box['xyxy'][1] for box in boxes) / len(boxes)
#         x2 = sum(box['xyxy'][2] for box in boxes) / len(boxes)
#         y2 = sum(box['xyxy'][3] for box in boxes) / len(boxes)
    
#     else:
#         x1 = sum(box['xyxy'][0] * box['conf'] for box in boxes) / total_conf
#         y1 = sum(box['xyxy'][1] * box['conf'] for box in boxes) / total_conf
#         x2 = sum(box['xyxy'][2] * box['conf'] for box in boxes) / total_conf
#         y2 = sum(box['xyxy'][3] * box['conf'] for box in boxes) / total_conf
    
#     x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

#     max_conf = max(box['conf'] for box in boxes)
#     class_id = max(set(box['class_id'] for box in boxes), key=lambda c: sum(1 for box in boxes if box['class_id'] == c))
#     return {
#         'xyxy': [x1,y1,x2,y2],
#         'class_id': class_id,
#         'conf': max_conf
#     }


# @lru_cache(maxsize=8)
# def get_adaptive_threshold(brightness, contrast, roi_name=None):
#     base_threshold = 0.65
#     if brightness < 80:
#         brightness_adjustment = -0.15
#     elif brightness < 120:
#         brightness_adjustment = -0.1
#     elif brightness > 200: 
#         brightness_adjustment = 0.05
#     elif brightness > 180:
#         brightness_adjustment = 0.02
#     else:
#         brightness_adjustment = 0.0

#     if contrast < 30:
#         contrast_adjustment = 0.1
#     elif contrast > 80:
#         contrast_adjustment = 0.05
#     else:
#         contrast_adjustment  = 0.0
#     roi_adjustment = 0.0
#     if roi_name:
#         if roi_name.lower() == 'lower':
#             roi_adjustment = -0.05
#         elif roi_name.lower() == 'player':
#             roi_adjustment = -0.02
#     threshold = base_threshold + brightness_adjustment + contrast_adjustment + roi_adjustment
#     return max(0.4, min(0.9,threshold))


# def analyze_frame(frame):
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     brightness = np.mean(gray)
#     contrast = np.std(gray)
#     return brightness, contrast