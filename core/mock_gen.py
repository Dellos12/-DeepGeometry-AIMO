
import networkx as nx
import re
import os
import json
import pandas as pd

def build_math_logic_graph(problem_text):
    """
    Transforma o enunciado matemático em um grafo de adjacência funcional.
    """
    G = nx.Graph()
    # Tokenização para capturar a estrutura da equação (números, ops, variáveis)
    tokens = re.findall(r'[a-zA-Z]+|\d+|[\+\-\*/=\(\)\^]', str(problem_text))
    
    for i, token in enumerate(tokens):
        node_type = "operator" if token in '+-*/=^()' else "operand"
        G.add_node(i, label=token, type=node_type)
        
        # Conexão linear (fluxo do texto)
        if i > 0:
            G.add_edge(i-1, i, weight=1.0)
            
        # Conexão de precedência (gera a densidade para o Ricci Engine)
        if token in ['*', '/', '^']:
            if i > 1: G.add_edge(i, i-2, weight=2.0)
            if i < len(tokens) - 2: G.add_edge(i, i+2, weight=2.0)

    return nx.to_numpy_array(G).tolist()

def generate_train_data():
    # Caminhos Absolutos para evitar erro de 'file not found'
    # Pega o caminho da pasta 'core'
    script_dir = os.path.dirname(os.path.abspath(__file__)) 
    # Sobe um nível para a raiz do projeto
    project_root = os.path.dirname(script_dir) 

    # Define os caminhos apontando para a pasta 'data'
    input_path = os.path.join(project_root, 'data', 'external_df.csv')
    output_path = os.path.join(project_root, 'data', 'train.csv')
    
    if not os.path.exists(input_path):
        print(f"❌ Erro: {input_path} não encontrado.")
        return

    print("--- 🧠 Iniciando Geração de Geometria de Dados ---")
    df = pd.read_csv(input_path)
    
    # O dataset Kaggle usa 'solution' como target
    target_col = 'solution' 
    processed_rows = []

    for i, row in df.head(500).iterrows():
        adj_matrix = build_math_logic_graph(row['problem'])
        
        processed_rows.append({
            'id': i,
            'problem': row['problem'],
            'adj_matrix': json.dumps(adj_matrix),
            'target': row[target_col]
        })
        
    train_df = pd.DataFrame(processed_rows)
    train_df.to_csv(output_path, index=False)

    print(f"\n--- ✅ VERIFICAÇÃO DE DISCO ---")
    if os.path.exists(output_path):
        print(f"ARQUIVO GERADO: {output_path}")
        print(f"TOTAL DE GRAFOS: {len(train_df)}")
    else:
        print("FALHA: O arquivo não pôde ser gravado.")

if __name__ == "__main__":
    generate_train_data()