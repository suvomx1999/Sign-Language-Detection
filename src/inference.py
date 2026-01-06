import pickle
import cv2
import mediapipe as mp
import numpy as np
import os

def run_inference():
    model_path = './models/model.p'
    
    if not os.path.exists(model_path):
        print("Model file not found. Please train the model first.")
        return

    model_dict = pickle.load(open(model_path, 'rb'))
    model = model_dict['model']

    cap = cv2.VideoCapture(0)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.3)

    while True:

        data_aux = []
        x_ = []
        y_ = []

        ret, frame = cap.read()
        if not ret:
            break

        H, W, _ = frame.shape

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(frame_rgb)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,  # image to draw
                    hand_landmarks,  # model output
                    mp_hands.HAND_CONNECTIONS,  # hand connections
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style())

            for hand_landmarks in results.multi_hand_landmarks:
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y

                    x_.append(x)
                    y_.append(y)

                min_x = min(x_)
                min_y = min(y_)

                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min_x)
                    data_aux.append(y - min_y)

            # Note: This logic assumes single hand detection for prediction matching the training data shape.
            # If the model expects 42 features (21x2), make sure we feed that.
            # The current loop structure might process multiple hands and append to data_aux, making it too long if >1 hand.
            # Let's restrict prediction to the first detected hand for simplicity or handle shapes.
            
            # Since we trained on single hand (presumably), let's ensure we only predict if we have the right shape.
            # Or better, we modify the loop to predict per hand. 
            # For this simple v1, let's just predict on the collected features of the *first* hand if multiple are present 
            # (the loop above iterates all, but let's fix the prediction logic to be robust).
            
            # Actually, the loop above appends ALL hands to x_ and y_.
            # If there are 2 hands, data_aux will be double size.
            # Let's fix this to only process the first hand for prediction or iterate and predict each.
            
            # Resetting for correct per-hand prediction
            # We will iterate and predict for each hand individually
            
            for hand_landmarks in results.multi_hand_landmarks:
                data_aux = []
                x_ = []
                y_ = []
                
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    x_.append(x)
                    y_.append(y)
                
                min_x = min(x_)
                min_y = min(y_)

                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min_x)
                    data_aux.append(y - min_y)

                prediction = model.predict([np.asarray(data_aux)])
                predicted_character = prediction[0]

                # Draw bounding box and text
                x1 = int(min(x_) * W) - 10
                y1 = int(min(y_) * H) - 10
                x2 = int(max(x_) * W) - 10
                y2 = int(max(y_) * H) - 10

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
                cv2.putText(frame, predicted_character, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3,
                            cv2.LINE_AA)

        cv2.imshow('frame', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_inference()
