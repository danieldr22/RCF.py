import subprocess
import time
import os
import sys

PYTHON_CMD = sys.executable

print("--- GERENCIADOR DE SISTEMA DE RASTREAMENTO ---")
print(f"Usando: {PYTHON_CMD}")
print("CRTL+C para encerrar o sistema completo.\n")

RCF_SCRIPT = 'RCF.py'
TRAINER_SCRIPT = 'treinador.py'
OTIMIZADOR_SCRIPT = 'otimizador.py' # Novo integrante

def verificar_arquivos():
    faltantes = [f for f in [RCF_SCRIPT, TRAINER_SCRIPT, OTIMIZADOR_SCRIPT] if not os.path.exists(f)]
    if faltantes:
        print(f"ERRO FATAL: Arquivos faltando: {faltantes}")
        input("Pressione Enter para sair...")
        sys.exit(1)

verificar_arquivos()

while True:
    print(f"\n[MANAGER] >>> Iniciando Vigilância ({RCF_SCRIPT})...")
    try:
        # Roda a câmera e espera ela fechar
        result = subprocess.run([PYTHON_CMD, RCF_SCRIPT], check=False)
        codigo = result.returncode
    except KeyboardInterrupt:
        print("\n[MANAGER] Interrupção manual detectada. Encerrando.")
        break
    except Exception as e:
         print(f"[MANAGER] Erro inesperado ao rodar RCF: {e}")
         break

    # CÓDIGO 10 = NOVO ROSTO DETECTADO E SALVO
    if codigo == 10:
        print(f"\n[MANAGER] (!) NOVO ROSTO CAPTURADO. INICIANDO PROTOCOLO DE OTIMIZAÇÃO.")
        time.sleep(1)
        
        try:
            # PASSO 1: Tenta fundir com pastas existentes
            print("[MANAGER] >>> Executando Otimizador...")
            subprocess.run([PYTHON_CMD, OTIMIZADOR_SCRIPT], check=True)
            
            # PASSO 2: Re-treina o modelo com as novas pastas (fundidas ou não)
            print("[MANAGER] >>> Executando Treinamento...")
            subprocess.run([PYTHON_CMD, TRAINER_SCRIPT], check=True)
            
            print("[MANAGER] >>> Ciclo concluído. Reiniciando vigilância em 3s...")
            time.sleep(3)
            
        except subprocess.CalledProcessError as e:
             print(f"[MANAGER] ERRO durante otimização/treinamento: {e}")
             input("Pressione Enter para tentar reiniciar o ciclo...")

    # CÓDIGO 0 = FECHAMENTO MANUAL (Tecla 'q')
    elif codigo == 0:
        print("\n[MANAGER] Sistema encerrado pelo usuário.")
        break
    
    # OUTROS CÓDIGOS = ERRO
    else:
        print(f"\n[MANAGER] RCF fechou inesperadamente (código {codigo}).")
        time.sleep(5) # Espera um pouco antes de tentar reabrir para não ficar em loop frenético de erro