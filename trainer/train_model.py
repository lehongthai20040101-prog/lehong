import cv2
import numpy as np
from PIL import Image
import os
import csv

def load_id_map(id_map_path='id_map.csv'):
    id_map = {}
    if os.path.exists(id_map_path):
        with open(id_map_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                id_map[row['ID']] = int(row['MappedID'])
    return id_map

def train_model(dataset_path='dataset', model_save_path='trainer.yml', id_map_path='id_map.csv'):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = cv2.CascadeClassifier("trainer/haarcascade_frontalface_default.xml")
    faces, ids = [], []
    id_map = load_id_map(id_map_path)
    for folder in os.listdir(dataset_path):
        path = os.path.join(dataset_path, folder)
        if not os.path.isdir(path): continue
        mapped_id = id_map.get(folder)
        if mapped_id is None: continue
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            try:
                img = Image.open(img_path).convert('L')
                img_np = np.array(img, 'uint8')
                faces.append(img_np)
                ids.append(mapped_id)
            except:
                continue
    if not faces: return
    recognizer.train(faces, np.array(ids))
    recognizer.save(model_save_path)