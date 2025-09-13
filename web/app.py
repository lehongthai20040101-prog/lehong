import sys
import os
import csv
import threading
from flask import Flask, render_template, request, redirect, flash, send_file
from datetime import datetime

# === Thêm trainer/ vào sys.path để import module ngoài ===
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from trainer.capture_faces import collect_faces
from trainer.train_model import train_model
from trainer.recognize_faces import recognize_faces

app = Flask(__name__)
app.secret_key = 'secret-key'

# === Hàm phụ: Lấy ảnh mới nhất từ dataset ===
def get_latest_image():
    dataset_path = os.path.join(os.path.dirname(__file__), '..', 'dataset')
    latest_file = None
    latest_time = 0
    for student_id in os.listdir(dataset_path):
        student_dir = os.path.join(dataset_path, student_id)
        if os.path.isdir(student_dir):
            for file in os.listdir(student_dir):
                file_path = os.path.join(student_dir, file)
                if os.path.isfile(file_path):
                    mtime = os.path.getmtime(file_path)
                    if mtime > latest_time:
                        latest_time = mtime
                        latest_file = file_path

    if latest_file:
        uploads_dir = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
        os.makedirs(uploads_dir, exist_ok=True)
        dest = os.path.join(uploads_dir, 'last.jpg')
        with open(latest_file, 'rb') as fsrc, open(dest, 'wb') as fdst:
            fdst.write(fsrc.read())
        return 'last.jpg'
    return None

# === Hàm phụ: Đọc attendance.csv mới nhất ===
def get_latest_attendance(n=5):
    attendance = []
    path = os.path.join(os.path.dirname(__file__), '..', 'attendance.csv')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            attendance = list(reader)[-n:]
    return attendance

# === Hàm phụ: Lọc sinh viên theo tên hoặc ID ===
def search_students(query):
    results = []
    path = os.path.join(os.path.dirname(__file__), '..', 'students.csv')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if query.lower() in row['ID'].lower() or query.lower() in row['Name'].lower():
                    results.append(row)
    return results

# === Trang chính ===
@app.route('/')
def index():
    query = request.args.get('q', '').strip()
    students = []
    path = os.path.join(os.path.dirname(__file__), '..', 'students.csv')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            reader = csv.DictReader(f)
            students = list(reader)

    if query:
        students = search_students(query)

    latest_img = get_latest_image()
    attendance = get_latest_attendance()
    return render_template("index.html", students=students, latest_image=latest_img, attendance=attendance)

# === Thu ảnh ===
@app.route('/capture', methods=['POST'])
def capture():
    name = request.form.get('name', '').strip()
    class_name = request.form.get('class', '').strip()

    if name and class_name:
        threading.Thread(target=collect_faces, args=(name, class_name)).start()
        flash(f"Đang thu thập ảnh cho: {name} - Lớp: {class_name}")
    else:
        flash("⚠️ Vui lòng nhập đầy đủ Tên và Lớp.")
    return redirect('/')

# === Huấn luyện ===
@app.route('/train', methods=['POST'])
def train():
    threading.Thread(target=train_model).start()
    flash("🔁 Đang huấn luyện mô hình...")
    return redirect('/')

# === Điểm danh ===
@app.route('/recognize', methods=['POST'])
def recognize():
    threading.Thread(target=recognize_faces).start()
    flash("Đang mở camera để điểm danh...")
    return redirect('/')

# === Xoá sinh viên ===
@app.route('/delete/<student_id>', methods=['POST'])
def delete_student(student_id):
    students_file = os.path.join(os.path.dirname(__file__), '..', 'students.csv')
    if os.path.exists(students_file):
        rows = []
        with open(students_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader if r['ID'] != student_id]
        with open(students_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['ID', 'Name', 'Class'])
            writer.writeheader()
            writer.writerows(rows)

    student_dir = os.path.join(os.path.dirname(__file__), '..', 'dataset', student_id)
    if os.path.isdir(student_dir):
        import shutil
        shutil.rmtree(student_dir)

    flash(f" Đã xoá sinh viên ID: {student_id}")
    return redirect('/')

# === Tải file CSV điểm danh ===
@app.route('/download')
def download_csv():
    path = os.path.join(os.path.dirname(__file__), '..', 'attendance.csv')
    if os.path.exists(path):
        return send_file(path, as_attachment=True)
    flash("⚠️ Không tìm thấy file attendance.csv")
    return redirect('/')

# === Tải file CSV điểm danh theo lớp ===
@app.route('/download_class', methods=['GET'])
def download_by_class():
    class_filter = request.args.get('class', '').strip()
    attendance_file = os.path.join(os.path.dirname(__file__), '..', 'attendance.csv')

    if not class_filter:
        flash("⚠️ Vui lòng nhập tên lớp để tải.")
        return redirect('/')

    if not os.path.exists(attendance_file):
        flash(" File attendance.csv không tồn tại.")
        return redirect('/')

    with open(attendance_file, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        filtered_rows = [row for row in reader if row.get('Class', '') == class_filter]

    if not filtered_rows:
        flash(f"⚠️ Không tìm thấy dữ liệu cho lớp: {class_filter}")
        return redirect('/')

    temp_path = os.path.join(os.path.dirname(__file__), '..', f'attendance_{class_filter}.csv')
    with open(temp_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=filtered_rows[0].keys())
        writer.writeheader()
        writer.writerows(filtered_rows)

    return send_file(temp_path, as_attachment=True)

# === Chạy server ===
if __name__ == '__main__':
    app.run(debug=True)
