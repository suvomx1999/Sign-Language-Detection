import os
import pickle
import mediapipe as mp
import cv2
import numpy as np

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

DATA_DIR = './data'

data = []
labels = []

def process_dataset():
    if not os.path.exists(DATA_DIR):
        print(f"Directory {DATA_DIR} not found. Please place your dataset there.")
        return

    # Get list of classes (subdirectories in data folder)
    classes = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    
    if not classes:
        print("No class directories found in ./data")
        return

    print(f"Found classes: {classes}")

    for class_name in classes:
        class_dir = os.path.join(DATA_DIR, class_name)
        print(f"Processing class: {class_name}")
        
        for img_path in os.listdir(class_dir):
            if img_path.startswith('.'): continue # Skip hidden files like .DS_Store
            
            data_aux = []
            x_ = []
            y_ = []

            img = cv2.imread(os.path.join(class_dir, img_path))
            if img is None:
                continue
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks:
                # We only take the first detected hand to keep it simple for now
                hand_landmarks = results.multi_hand_landmarks[0]
                
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y

                    x_.append(x)
                    y_.append(y)

                # Normalize coordinates relative to the min value to make it translation invariant
                # And usually it's good to keep them relative to the wrist or bounding box
                # Here we simplify by subtracting the min x and y
                
                min_x = min(x_)
                min_y = min(y_)
                
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min_x)
                    data_aux.append(y - min_y)

                data.append(data_aux)
                labels.append(class_name)

    if data:
        print(f"Successfully processed {len(data)} images.")
        f = open('data.pickle', 'wb')
        pickle.dump({'data': data, 'labels': labels}, f)
        f.close()
        print("Data saved to data.pickle")
    else:
        print("No data extracted. Make sure images contain visible hands.")

if __name__ == "__main__":
    process_dataset()
