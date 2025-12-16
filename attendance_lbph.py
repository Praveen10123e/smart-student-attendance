import cv2
import csv
from datetime import datetime
import os

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Label map (same order as training)
label_map = {}
dataset = "dataset"
for idx, name in enumerate(os.listdir(dataset)):
    label_map[idx] = name

CSV_FILE = "Attendance.csv"
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["Name", "Time", "Date"])

marked = set()
cap = cv2.VideoCapture(0)

print("Attendance system started. Press Q to exit.")

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h, x:x+w]
        id, confidence = recognizer.predict(face)

        if confidence < 80:
            name = label_map[id]

            if name not in marked:
                now = datetime.now()
                with open(CSV_FILE, "a", newline="") as f:
                    csv.writer(f).writerow(
                        [name, now.strftime("%H:%M:%S"), now.strftime("%d-%m-%Y")]
                    )
                marked.add(name)

            cv2.putText(frame, f"{name}", (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        else:
            cv2.putText(frame, "Unknown", (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

    cv2.imshow("Smart Attendance (LBPH)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
