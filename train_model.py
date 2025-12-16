import cv2
import os
import numpy as np

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

dataset = "dataset"
faces = []
labels = []
label_map = {}
current_id = 0

for person in os.listdir(dataset):
    person_path = os.path.join(dataset, person)
    label_map[current_id] = person

    for img in os.listdir(person_path):
        img_path = os.path.join(person_path, img)
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        faces.append(gray)
        labels.append(current_id)

    current_id += 1

recognizer.train(faces, np.array(labels))
recognizer.save("trainer.yml")

print("Model trained successfully")
print("Label map:", label_map)
