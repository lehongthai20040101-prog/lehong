import cv2
import numpy as np
import os
import csv
from datetime import datetime
import time

def recognize_faces():
    # Load bộ nhận diện khuôn mặt HaarCascade
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # Kiểm tra file mô hình huấn luyện
    if not os.path.exists('trainer.yml'):
        print("Không tìm thấy file trainer.yml. Vui lòng huấn luyện mô hình trước.")
        return

    # Tải mô hình nhận diện LBPH
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read('trainer.yml')

    # Đọc dữ liệu sinh viên
    id_name_map = {}
    id_class_map = {}
    try:
        with open('students.csv', 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                id_name_map[row['ID']] = row['Name']
                id_class_map[row['ID']] = row['Class']
    except FileNotFoundError:
        print(" Không tìm thấy file students.csv")
        return

    # Đọc ánh xạ MappedID → ID gốc
    id_map = {}
    try:
        with open('id_map.csv', 'r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                id_map[int(row['MappedID'])] = row['ID']
    except FileNotFoundError:
        print("Không tìm thấy file id_map.csv")
        return

    # Tập hợp các ID đã điểm danh
    recognized = set()

    # Tạo file attendance.csv nếu chưa tồn tại
    if not os.path.exists('attendance.csv'):
        with open('attendance.csv', 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(['ID', 'Name', 'Class', 'Datetime'])

    cam = cv2.VideoCapture(0)
    countdown = None

    print("Đang khởi động camera. Nhấn ESC để thoát.")
    
    while True:
        ret, img = cam.read()
        if not ret:
            print("Không đọc được từ camera.")
            break

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

        for (x, y, w, h) in faces:
            id_, conf = recognizer.predict(gray[y:y+h, x:x+w])

            if conf < 60:
                id_str = id_map.get(id_, 'Unknown')
                name = id_name_map.get(id_str, 'Unknown')
                student_class = id_class_map.get(id_str, '')

                if id_str not in recognized and name != 'Unknown':
                    recognized.add(id_str)
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    with open('attendance.csv', 'a', newline='', encoding='utf-8') as f:
                        writer = csv.writer(f)
                        writer.writerow([id_str, name, student_class, timestamp])
                    print(f" Đã điểm danh: {name} (ID: {id_str}) - {student_class} lúc {timestamp}")
                    countdown = time.time()

                # Vẽ khung và ghi thông tin lên ảnh
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(img, f"{name} ({id_str})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(img, f"{student_class}", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            else:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(img, "Unknown", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if countdown and time.time() - countdown > 2:
            break

        cv2.imshow('Nhận diện khuôn mặt - Ấn ESC để thoát', img)
        if cv2.waitKey(10) & 0xFF == 27:
            break

    cam.release()
    cv2.destroyAllWindows()
    print(" Kết thúc nhận diện.")
