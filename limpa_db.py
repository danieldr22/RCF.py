import sqlite3
import os

DB_FILE = 'sistema_facial.db'
KNOWN_FACES_DIR = 'known_faces'

def limpar():
    if not os.path.exists(DB_FILE):
        print("Banco de dados não encontrado. Nada para limpar.")
        return

    # 1. Lista quem REALMENTE existe na pasta known_faces
    if not os.path.exists(KNOWN_FACES_DIR):
        print(f"ERRO: Pasta {KNOWN_FACES_DIR} não encontrada.")
        return
        
    pessoas_reais = []
    for item in os.listdir(KNOWN_FACES_DIR):
        if os.path.isdir(os.path.join(KNOWN_FACES_DIR, item)):
            pessoas_reais.append(item)
            
    print(f"Pessoas reais encontradas nas pastas: {len(pessoas_reais)}")

    # 2. Conecta no banco e vê quem está lá
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    
    try:
        cursor.execute("SELECT nome FROM pessoas")
        pessoas_db = [r[0] for r in cursor.fetchall()]
    except sqlite3.OperationalError:
        print("A tabela 'pessoas' ainda não existe no banco.")
        conn.close()
        return

    print(f"Registros encontrados no banco de dados: {len(pessoas_db)}")

    # 3. Compara e encontra os "fantasmas"
    fantasmas = []
    for nome_db in pessoas_db:
        if nome_db not in pessoas_reais:
            fantasmas.append(nome_db)

    if not fantasmas:
        print("\nO banco de dados já está limpo! Nenhuma inconsistência encontrada.")
        conn.close()
        return

    print(f"\nATENÇÃO: Encontrados {len(fantasmas)} registros 'fantasmas' (que não têm mais pasta):")
    for f in fantasmas:
        print(f" - {f}")

    # 4. Pergunta se quer apagar
    confirmacao = input("\nDeseja apagar estes registros do histórico? (S/N): ")
    
    if confirmacao.lower() == 's':
        print("\nApagando...")
        for fantasma in fantasmas:
            cursor.execute("DELETE FROM pessoas WHERE nome = ?", (fantasma,))
        conn.commit()
        print(f"SUCESSO! {cursor.rowcount} registros antigos foram removidos.")
        print("Agora gere o relatório novamente.")
    else:
        print("Operação cancelada. Nenhum registro foi apagado.")

    conn.close()

if __name__ == "__main__":
    limpar()