import cv2
import os
import time
import sys
import numpy as np

# --- CONFIGURAÇÕES AVANÇADAS ---
RECOGNIZER_PATH = 'trainer.yml'
CLASSIFICADOR_PATH = 'haarcascade_frontalface_default.xml'
KNOWN_FACES_DIR = 'known_faces'

# --- AJUSTE FINO DE SENSIBILIDADE ---
# Se continuar criando muita pasta nova, AUMENTE o LIMITE_DUVIDA para 110.
LIMITE_CERTEZA = 60       # Até 60, ele confirma na hora sem duvidar.
LIMITE_DUVIDA = 105       # Até 105 ele TENTA confirmar com alta precisão. Acima de 105 ele chuta que é novo.
LIMITE_ALTA_PRECISAO = 0.45 # Baixei para aceitar mais variações (luz/ângulo)

DISTANCIA_MAXIMA_RASTRO = 75
FRAMES_PARA_APRENDER = 30 
ESCALA_DETECCAO = 0.75 

# --- CARGA INICIAL ---
print(">>> RCF INICIADO: Carregando índices para análise prévia...")
known_faces_names = []
indice_alta_precisao = {}

if not os.path.exists(KNOWN_FACES_DIR): os.makedirs(KNOWN_FACES_DIR)

for name in sorted(os.listdir(KNOWN_FACES_DIR)):
    dir_path = os.path.join(KNOWN_FACES_DIR, name)
    if os.path.isdir(dir_path):
        known_faces_names.append(name)
        imagens = [f for f in os.listdir(dir_path) if f.endswith('.jpg') or f.endswith('.png')]
        if imagens:
            # Tenta carregar até 3 fotos de referência para ter mais chances de match
            indice_alta_precisao[len(known_faces_names)-1] = []
            for img_name in imagens[:3]: 
                img_ref = cv2.imread(os.path.join(dir_path, img_name), cv2.IMREAD_GRAYSCALE)
                if img_ref is not None:
                    hist_ref = cv2.calcHist([img_ref], [0], None, [256], [0, 256])
                    cv2.normalize(hist_ref, hist_ref, 0, 1, cv2.NORM_MINMAX)
                    indice_alta_precisao[len(known_faces_names)-1].append(hist_ref)

try: recognizer = cv2.face.LBPHFaceRecognizer_create()
except: recognizer = cv2.createLBPHFaceRecognizer()

if os.path.exists(RECOGNIZER_PATH): recognizer.read(RECOGNIZER_PATH)

face_detector = cv2.CascadeClassifier(CLASSIFICADOR_PATH)
if face_detector.empty(): sys.exit(1)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
rostos_rastreados = []

def calcular_centro(x, y, w, h): return (x + w // 2, y + h // 2)
def calcular_distancia(c1, c2): return ((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)**0.5
def verificar_nitidez(img): return cv2.Laplacian(img, cv2.CV_64F).var()

def consultar_indice_completo(roi_atual):
    """Testa a ROI contra TODAS as referências de TODAS as pessoas."""
    melhor_match = 0.0
    id_vencedor = -1
    
    hist_atual = cv2.calcHist([roi_atual], [0], None, [256], [0, 256])
    cv2.normalize(hist_atual, hist_atual, 0, 1, cv2.NORM_MINMAX)

    for id_pessoa, lista_hists in indice_alta_precisao.items():
        for hist_ref in lista_hists:
            score = cv2.compareHist(hist_ref, hist_atual, cv2.HISTCMP_CORREL)
            if score > melhor_match:
                melhor_match = score
                id_vencedor = id_pessoa
                
    return id_vencedor, melhor_match

cap = cv2.VideoCapture(0)
FATOR_ESCALA = 1 / ESCALA_DETECCAO

try:
    while True:
        ret, frame = cap.read()
        if not ret: break

        small_frame = cv2.resize(frame, (0, 0), fx=ESCALA_DETECCAO, fy=ESCALA_DETECCAO)
        gray_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        gray_full_enhanced = clahe.apply(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

        faces_small = face_detector.detectMultiScale(gray_small, 1.1, 5, minSize=(30, 30))
        faces_detectadas = [(int(x*FATOR_ESCALA), int(y*FATOR_ESCALA), int(w*FATOR_ESCALA), int(h*FATOR_ESCALA)) for (x,y,w,h) in faces_small]

        novos_rastreados, indices_livres = [], list(range(len(faces_detectadas)))

        for (c_ant, id_ant, conf_ant, f_desc, best_roi, best_nit, ja_salvo) in rostos_rastreados:
            m_dist, m_idx = float('inf'), -1
            for i in indices_livres:
                d = calcular_distancia(c_ant, calcular_centro(*faces_detectadas[i]))
                if d < DISTANCIA_MAXIMA_RASTRO and d < m_dist: m_dist, m_idx = d, i
            
            if m_idx != -1:
                (x,y,w,h) = faces_detectadas[m_idx]
                roi_atual = gray_full_enhanced[y:y+h, x:x+w]
                nit_atual = verificar_nitidez(roi_atual)
                if nit_atual > best_nit: best_nit, best_roi = nit_atual, roi_atual

                try: id_lbph, conf_lbph = recognizer.predict(roi_atual)
                except: id_lbph, conf_lbph = -1, 100

                nome, cor = "Desconhecido", (0, 0, 255)
                
                # --- LÓGICA DE DECISÃO RELAXADA ---
                if id_lbph < len(known_faces_names) and id_lbph != -1:
                    # 1. Certeza imediata
                    if conf_lbph < LIMITE_CERTEZA:
                        nome, cor, f_desc = known_faces_names[id_lbph], (0, 255, 0), 0
                    
                    # 2. Zona de dúvida (agora mais ampla, até 105)
                    elif conf_lbph < LIMITE_DUVIDA:
                        # Tenta confirmar com o índice
                        id_match, score_match = consultar_indice_completo(roi_atual)
                        # Se o índice confirmar que é a MESMA pessoa que o LBPH sugeriu
                        if id_match == id_lbph and score_match > LIMITE_ALTA_PRECISAO:
                             nome, cor, f_desc = known_faces_names[id_lbph] + " (Vrf)", (0, 255, 255), 0

                label = f"Analisando: {int((f_desc/FRAMES_PARA_APRENDER)*100)}%" if "Desconhecido" in nome else nome
                if "Desconhecido" in nome: cor = (0, 165, 255)

                novos_rastreados.append([calcular_centro(x,y,w,h), id_lbph, conf_lbph, f_desc + 1, best_roi, best_nit, ja_salvo])
                indices_livres.remove(m_idx)
                cv2.rectangle(frame, (x,y), (x+w,y+h), cor, 2)
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)

        for i in indices_livres:
            (x,y,w,h) = faces_detectadas[i]
            roi = gray_full_enhanced[y:y+h, x:x+w]
            novos_rastreados.append([calcular_centro(x,y,w,h), -1, 100, 1, roi, verificar_nitidez(roi), False])

        rostos_rastreados = novos_rastreados

        # --- 3. TRIBUNAL DE ÚLTIMA INSTÂNCIA ANTES DE SALVAR ---
        for i, (c, id_, conf, f_desc, best_roi, best_nit, ja_salvo) in enumerate(rostos_rastreados):
            if f_desc >= FRAMES_PARA_APRENDER and not ja_salvo:
                
                print("[RCF] Analisando se realmente é novo...")
                # ÚLTIMA CHANCE: Testa a MELHOR FOTO contra TODO MUNDO
                id_final, score_final = consultar_indice_completo(best_roi)
                
                # Se mesmo na melhor foto, a semelhança for baixa (menor que 0.45), aí sim é novo.
                if score_final < LIMITE_ALTA_PRECISAO:
                    ts = str(int(time.time()*1000))
                    nova_pasta = os.path.join(KNOWN_FACES_DIR, f"Novo_Rosto_{ts}")
                    os.makedirs(nova_pasta, exist_ok=True)
                    cv2.imwrite(os.path.join(nova_pasta, f"ref_{ts}.jpg"), best_roi)
                    print(f"[RCF] CONFIRMADO: Rosto novo salvo. Iniciando otimização.")
                    cap.release()
                    cv2.destroyAllWindows()
                    sys.exit(10)
                else:
                    # Se bateu na trave, NÃO SALVA como novo. Reseta a contagem e tenta de novo.
                    nome_suspeito = known_faces_names[id_final]
                    print(f"[RCF] ALARME FALSO: Parece muito com {nome_suspeito} (Score: {score_final:.2f}). Não vou criar pasta nova.")
                    rostos_rastreados[i][3] = 0 # Reseta f_desc para zero para continuar analisando

        cv2.imshow('SISTEMA VIGILANTE OTIMIZADO', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): sys.exit(0)

finally:
    cap.release()
    cv2.destroyAllWindows()