import cv2
import os
import numpy as np
import shutil
from PIL import Image

# --- CONFIGURAÇÕES OTIMIZADOR ---
KNOWN_FACES_DIR = 'known_faces'
CLASSIFICADOR = 'haarcascade_frontalface_default.xml'
LIMITE_CONFIANCA_FUSAO = 75 # Um pouco mais permissivo para offline
PORCENTAGEM_APROVACAO = 0.5 # Se 50% das fotos baterem, funde.

def carregar_imagens_da_pasta(pasta):
    imagens = []
    if not os.path.isdir(pasta): return []
    for nome_arq in os.listdir(pasta):
        caminho = os.path.join(pasta, nome_arq)
        try:
            img = Image.open(caminho).convert('L')
            imagens.append(np.array(img, 'uint8'))
        except: pass
    return imagens

def tentar_fundir(pasta_nova_generica, pasta_conhecida_nomeada):
    print(f"  > Comparando '{os.path.basename(pasta_nova_generica)}' com '{os.path.basename(pasta_conhecida_nomeada)}'...")
    
    # 1. O 'conhecido' vira o mestre do treino temporário
    fotos_conhecidas = carregar_imagens_da_pasta(pasta_conhecida_nomeada)
    if not fotos_conhecidas: return False
    labels = np.zeros(len(fotos_conhecidas), dtype=np.int32)
    
    try: recognizer = cv2.face.LBPHFaceRecognizer_create()
    except: recognizer = cv2.createLBPHFaceRecognizer()
    recognizer.train(fotos_conhecidas, labels)

    # 2. As fotos do 'novo rosto' são testadas contra o mestre
    fotos_novas = carregar_imagens_da_pasta(pasta_nova_generica)
    if not fotos_novas: return False

    acertos = 0
    face_detector = cv2.CascadeClassifier(CLASSIFICADOR)

    for foto in fotos_novas:
        try:
            faces = face_detector.detectMultiScale(foto, 1.05, 3) # Detecção bem sensível
            for (x,y,w,h) in faces:
                roi = foto[y:y+h, x:x+w]
                id_, conf = recognizer.predict(roi)
                if id_ == 0 and conf < LIMITE_CONFIANCA_FUSAO:
                    acertos += 1
                    break # Se uma face na foto bateu, conta como acerto
        except: pass

    taxa = acertos / len(fotos_novas)
    print(f"    -> Similaridade: {taxa*100:.1f}% (Necessário: {PORCENTAGEM_APROVACAO*100:.0f}%)")

    if taxa >= PORCENTAGEM_APROVACAO:
        print(f"    [!!!] FUSÃO APROVADA! Movendo arquivos para {os.path.basename(pasta_conhecida_nomeada)}...")
        for nome_arq in os.listdir(pasta_nova_generica):
            origem = os.path.join(pasta_nova_generica, nome_arq)
            # Adiciona prefixo para evitar sobrepor arquivos com mesmo nome (timestamps parecidos)
            destino = os.path.join(pasta_conhecida_nomeada, f"merged_{os.path.basename(pasta_nova_generica)}_{nome_arq}")
            shutil.move(origem, destino)
        os.rmdir(pasta_nova_generica)
        return True
    return False

print("--- OTIMIZADOR INICIADO ---")
if not os.path.exists(KNOWN_FACES_DIR): exit()

pastas = [os.path.join(KNOWN_FACES_DIR, d) for d in os.listdir(KNOWN_FACES_DIR) if os.path.isdir(os.path.join(KNOWN_FACES_DIR, d))]

# CRITÉRIO ATUALIZADO: Procura por pastas que começam com "Novo_Rosto_" ou "Desconhecido_"
genericas = [p for p in pastas if "Novo_Rosto_" in os.path.basename(p) or "Desconhecido_" in os.path.basename(p)]
# Nomeadas são todas as outras
nomeadas = [p for p in pastas if p not in genericas]

print(f"Fila de otimização: {len(genericas)} pastas novas vs {len(nomeadas)} conhecidas.")

fusões = 0
for p_gen in genericas:
    if not os.path.exists(p_gen): continue
    # Tenta fundir a pasta nova com CADA pasta conhecida
    for p_nom in nomeadas:
        if tentar_fundir(p_gen, p_nom):
            fusões += 1
            break 

print(f"--- OTIMIZAÇÃO FINALIZADA: {fusões} fusões realizadas ---")