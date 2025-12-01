import cv2
import os
import time
import sys

# --- CONFIGURAÇÕES ---
RECOGNIZER_PATH = 'trainer.yml'
CLASSIFICADOR_PATH = 'haarcascade_frontalface_default.xml'
KNOWN_FACES_DIR = 'known_faces'
CONFIANCA_MINIMA = 90
DISTANCIA_MAXIMA_RASTRO = 75
FRAMES_PARA_APRENDER = 20

# --- CARREGAR NOMES ---
known_faces_names = []
print("Carregando nomes...")
for name in sorted(os.listdir(KNOWN_FACES_DIR)):
    if os.path.isdir(os.path.join(KNOWN_FACES_DIR, name)):
        known_faces_names.append(name)
print(f"Pessoas conhecidas: {known_faces_names}")

# --- INICIALIZAÇÃO ---
try: recognizer = cv2.face.LBPHFaceRecognizer_create()
except: recognizer = cv2.createLBPHFaceRecognizer()

if os.path.exists(RECOGNIZER_PATH): recognizer.read(RECOGNIZER_PATH)
else: print("AVISO: 'trainer.yml' não encontrado. Iniciando em modo de aprendizado.")

face_detector = cv2.CascadeClassifier(CLASSIFICADOR_PATH)
rostos_rastreados = []

def calcular_centro(x, y, w, h): return (x + w // 2, y + h // 2)
def calcular_distancia(c1, c2): return ((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)**0.5

# --- LOOP PRINCIPAL ---
print(">>> Iniciando câmera...")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_detectadas = face_detector.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

    novos_rostos_rastreados = []
    indices_disponiveis = list(range(len(faces_detectadas)))

    # 1. RASTREAMENTO
    for (c_antigo, id_antigo, conf_antiga, frames_desc, roi_antigo) in rostos_rastreados:
        melhor_dist, melhor_idx = float('inf'), -1
        for i in indices_disponiveis:
            dist = calcular_distancia(c_antigo, calcular_centro(*faces_detectadas[i]))
            if dist < DISTANCIA_MAXIMA_RASTRO and dist < melhor_dist:
                melhor_dist, melhor_idx = dist, i
        
        if melhor_idx != -1:
            (x, y, w, h) = faces_detectadas[melhor_idx]
            roi_gray = gray[y:y+h, x:x+w]
            try: id_, conf = recognizer.predict(roi_gray)
            except: id_, conf = -1, 100

            nome, color, frames_novo = "Desconhecido", (0, 165, 255), frames_desc + 1
            # --- VERIFICAÇÃO ANTI-CRASH ---
            if conf < CONFIANCA_MINIMA and id_ < len(known_faces_names):
                 nome, color, frames_novo = known_faces_names[id_], (0, 255, 0), 0
            
            label = nome if nome != "Desconhecido" else f"Novo? ({frames_novo}/{FRAMES_PARA_APRENDER})"
            novos_rostos_rastreados.append([calcular_centro(x,y,w,h), id_, conf, frames_novo, roi_gray])
            indices_disponiveis.remove(melhor_idx)
            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # 2. NOVOS ROSTOS
    for i in indices_disponiveis:
        (x, y, w, h) = faces_detectadas[i]
        roi_gray = gray[y:y+h, x:x+w]
        try: id_, conf = recognizer.predict(roi_gray)
        except: id_, conf = -1, 100
        
        nome, color, frames_novo = "Desconhecido", (0, 165, 255), 1
        # --- VERIFICAÇÃO ANTI-CRASH ---
        if conf < CONFIANCA_MINIMA and id_ < len(known_faces_names):
             nome, color, frames_novo = known_faces_names[id_], (0, 255, 0), 0

        label = nome if nome != "Desconhecido" else f"Novo? (1/{FRAMES_PARA_APRENDER})"
        novos_rostos_rastreados.append([calcular_centro(x,y,w,h), id_, conf, frames_novo, roi_gray])
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    rostos_rastreados = novos_rostos_rastreados

    # 3. GATILHO AUTO-SAVE (ANTI-DUPLICATA)
    for (c, best_id, best_conf, frames_desc, roi_salvar) in rostos_rastreados:
        if frames_desc >= FRAMES_PARA_APRENDER:
            # --- VERIFICAÇÃO ANTI-CRASH E ANTI-DUPLICATA ---
            if best_id != -1 and best_id < len(known_faces_names):
                pasta = os.path.join(KNOWN_FACES_DIR, known_faces_names[best_id])
                print(f"[AUTO-IMPROVE] Melhorando: {known_faces_names[best_id]}")
            else:
                pasta = os.path.join(KNOWN_FACES_DIR, f"Pessoa_{int(time.time())}")
                os.makedirs(pasta)
                print(f"[AUTO-SAVE] Nova pessoa: {os.path.basename(pasta)}")
            
            cv2.imwrite(os.path.join(pasta, f"{int(time.time())}.jpg"), roi_salvar)
            cap.release()
            cv2.destroyAllWindows()
            sys.exit(10)

    cv2.imshow('Reconhecimento Final', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()