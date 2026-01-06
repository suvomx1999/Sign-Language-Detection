import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

def train_model():
    data_path = './data.pickle'
    
    if not os.path.exists(data_path):
        print("data.pickle not found. Please run preprocess_dataset.py first.")
        return

    data_dict = pickle.load(open(data_path, 'rb'))

    # Inspect data structure
    data = np.asarray(data_dict['data'])
    labels = np.asarray(data_dict['labels'])
    
    if len(data) == 0:
        print("No data found in pickle file.")
        return

    print(f"Data shape: {data.shape}")
    print(f"Labels shape: {labels.shape}")

    x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

    model = RandomForestClassifier()

    print("Training model...")
    model.fit(x_train, y_train)

    y_predict = model.predict(x_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_predict)
    print(f'Accuracy: {accuracy * 100:.2f}%')
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_predict))
    
    # Generate Confusion Matrix
    cm = confusion_matrix(y_test, y_predict)
    
    # Plot Confusion Matrix
    plt.figure(figsize=(12, 10))
    unique_labels = sorted(list(set(labels)))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=unique_labels, yticklabels=unique_labels)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    
    if not os.path.exists('evaluation'):
        os.makedirs('evaluation')
        
    plt.savefig('evaluation/confusion_matrix.png')
    print("Confusion matrix saved to evaluation/confusion_matrix.png")

    if not os.path.exists('models'):
        os.makedirs('models')

    f = open('models/model.p', 'wb')
    pickle.dump({'model': model}, f)
    f.close()
    print("Model saved to models/model.p")

if __name__ == "__main__":
    train_model()
