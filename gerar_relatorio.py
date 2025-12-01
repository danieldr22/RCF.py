import sqlite3
from datetime import datetime
import os

DB_FILE = 'sistema_facial.db'
PASTA_RELATORIOS = 'relatorios' # Pasta onde os relatórios serão salvos

def formatar_data(timestamp):
    """Converte um timestamp UNIX para uma data legível."""
    if not timestamp: return "N/A"
    return datetime.fromtimestamp(timestamp).strftime('%d/%m/%Y às %H:%M:%S')

def formatar_tempo(segundos):
    """Converte segundos totais em horas, minutos e segundos."""
    m, s = divmod(segundos, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{int(h)}h {int(m)}m {int(s)}s"
    elif m > 0:
        return f"{int(m)}m {int(s)}s"
    else:
        return f"{int(s)}s"

def gerar():
    if not os.path.exists(DB_FILE):
        print(f"ERRO: Banco de dados '{DB_FILE}' não encontrado.")
        print("Rode o sistema de câmera primeiro para gerar dados.")
        return

    # --- CRIAÇÃO DA PASTA DE RELATÓRIOS ---
    if not os.path.exists(PASTA_RELATORIOS):
        os.makedirs(PASTA_RELATORIOS)
        print(f"Pasta '{PASTA_RELATORIOS}' criada.")
    
    # Define o caminho completo do arquivo
    nome_arquivo = f"Relatorio_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
    caminho_completo = os.path.join(PASTA_RELATORIOS, nome_arquivo)
    # --------------------------------------

    print(f"Lendo banco de dados: {DB_FILE}...")
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    try:
        cursor.execute("SELECT * FROM pessoas ORDER BY ultima_vez_visto DESC")
        pessoas = cursor.fetchall()
    except sqlite3.OperationalError:
        print("ERRO: A tabela 'pessoas' ainda não existe no banco de dados.")
        return

    if not pessoas:
        print("O banco de dados está vazio.")
        conn.close()
        return

    print(f"Gerando relatório para {len(pessoas)} pessoas...")

    with open(caminho_completo, "w", encoding="utf-8") as f:
        f.write("="*50 + "\n")
        f.write(f"RELATÓRIO DE SISTEMA DE RECONHECIMENTO FACIAL\n")
        f.write(f"Gerado em: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n")
        f.write("="*50 + "\n\n")

        for p in pessoas:
            # p[0]=id, p[1]=nome, p[2]=primeira_vez, p[3]=ultima_vez, p[4]=visitas, p[5]=tempo_total
            nome = p[1]
            primeira_vez = formatar_data(p[2])
            ultima_vez = formatar_data(p[3])
            visitas = p[4]
            tempo_total = formatar_tempo(p[5])
            # Evita divisão por zero se visitas for 0 (improvável, mas seguro)
            media = p[5] / visitas if visitas > 0 else 0
            media_por_visita = formatar_tempo(media)

            f.write(f"PESSOA: {nome}\n")
            f.write(f"  - Visto pela primeira vez: {primeira_vez}\n")
            f.write(f"  - Visto pela última vez:   {ultima_vez}\n")
            f.write(f"  - Total de Visitas:        {visitas}\n")
            f.write(f"  - Tempo Total Presente:    {tempo_total}\n")
            f.write(f"  - Média de Tempo/Visita:   {media_por_visita}\n")
            f.write("-" * 50 + "\n")

    conn.close()
    print(f"\nSUCESSO! Relatório salvo em: {caminho_completo}")
    
    # Tenta abrir o arquivo automaticamente para o usuário ver
    try:
        os.startfile(caminho_completo)
    except:
        pass # Se não conseguir abrir (ex: linux sem config), apenas ignora

if __name__ == "__main__":
    gerar()