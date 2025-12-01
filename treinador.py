import cv2
import os
import numpy as np
from PIL import Image

CLASSIFICADOR_PATH = 'haarcascade_frontalface_default.xml'
FACES_DIR = 'known_faces'

print(">>> Verificando arquivos...")

if not os.path.exists(CLASSIFICADOR_PATH):
    print(f"ERRO: Classificador não encontrado: {CLASSIFICADOR_PATH}")
    exit()
if not os.path.exists(FACES_DIR):
    print(f"ERRO: Pasta '{FACES_DIR}' não encontrada.")
    exit()

print(">>> Arquivos encontrados. Inicializando...")
face_detector = cv2.CascadeClassifier(CLASSIFICADOR_PATH)
try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
except AttributeError:
    recognizer = cv2.createLBPHFaceRecognizer()

def get_image_data(base_path):
    face_samples = []
    ids = []
    label_ids = {}
    current_id = 0

    print(f"\n>>> Lendo pastas de pessoas em '{base_path}'...")
    for person_name in os.listdir(base_path):
        person_path = os.path.join(base_path, person_name)
        if not os.path.isdir(person_path): continue
        
        if person_name not in label_ids:
            label_ids[person_name] = current_id
            current_id += 1
        person_id = label_ids[person_name]
        
        print(f"--- Processando '{person_name}' (ID: {person_id})")
        for image_name in os.listdir(person_path):
            image_path = os.path.join(person_path, image_name)
            try:
                pil_image = Image.open(image_path).convert('L')
                image_array = np.array(pil_image, 'uint8')
            except: continue

            faces = face_detector.detectMultiScale(image_array, scaleFactor=1.1, minNeighbors=5)
            for (x, y, w, h) in faces:
                face_samples.append(image_array[y:y+h, x:x+w])
                ids.append(person_id)
                
    return face_samples, ids, label_ids

faces, ids, labels_map = get_image_data(FACES_DIR)
if not faces:
    print(f"\nAVISO: Nenhum rosto encontrado para treinar em '{FACES_DIR}'.")
else:
    recognizer.train(faces, np.array(ids))
    recognizer.save('trainer.yml')
    print(f"\n>>> SUCESSO! Modelo salvo como 'trainer.yml'")
    print(">>> Mapa de IDs:", labels_map)