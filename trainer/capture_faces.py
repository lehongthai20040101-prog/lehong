import cv2
import os
import numpy as np
import uuid
import csv

def collect_faces(name, class_name, show_preview=True):
    cascade_path = 'trainer/haarcascade_frontalface_default.xml'
    if not os.path.exists(cascade_path):
        print(f"Không tìm thấy file haarcascade tại {cascade_path}")
        return

    face_cascade = cv2.CascadeClassifier(cascade_path)

    dataset_path = 'dataset'
    os.makedirs(dataset_path, exist_ok=True)

    name = name.strip()
    class_name = class_name.strip()
    if not name or not class_name:
        print("Tên và lớp không được để trống.")
        return

    user_id = str(uuid.uuid4())[:8]

    # === Ghi vào students.csv ===
    students_file = 'students.csv'
    is_new_file = not os.path.exists(students_file) or os.stat(students_file).st_size == 0

    with open(students_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if is_new_file:
            writer.writerow(['ID', 'Name', 'Class'])
        writer.writerow([user_id, name, class_name])

    # === Ghi vào id_map.csv ===
    id_map_file = 'id_map.csv'
    next_id_number = 0
    if os.path.exists(id_map_file):
        with open(id_map_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            all_ids = [int(row['MappedID']) for row in reader if row['MappedID'].isdigit()]
            next_id_number = max(all_ids) + 1 if all_ids else 0

    with open(id_map_file, 'a', newline='', encoding='utf-8') as f:
        is_new = not os.path.exists(id_map_file) or os.stat(id_map_file).st_size == 0
        writer = csv.writer(f)
        if is_new:
            writer.writerow(['ID', 'MappedID'])
        writer.writerow([user_id, next_id_number])

    # === Tạo thư mục lưu ảnh ===
    user_folder = os.path.join(dataset_path, user_id)
    os.makedirs(user_folder, exist_ok=True)

    # === Bắt đầu thu ảnh bằng webcam ===
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không mở được camera.")
        return

    print(f"[INFO] Bắt đầu thu ảnh cho {name} (ID: {user_id}, Lớp: {class_name})")
    count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y+h, x:x+w]
            cv2.imwrite(os.path.join(user_folder, f"{count}.jpg"), face_img)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, name, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

            print(f"[INFO] Đã chụp ảnh {count}/30")

        if show_preview:
            cv2.imshow('Thu thập ảnh', frame)

        if cv2.waitKey(1) == 27 or count >= 30:
            break

    cap.release()
    if show_preview:
        cv2.destroyAllWindows()

    print(f"[INFO] Đã thu xong {count} ảnh cho {name} (Lớp: {class_name}, MappedID: {next_id_number})")
