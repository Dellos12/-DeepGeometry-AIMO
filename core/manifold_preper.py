import h5py
import os
import pandas as pd
import numpy as np
import hashlib
import re
import networkx as nx

def build_math_logic_graph(problem_text):
    """Transforma o enunciado matemático em um grafo de adjacência funcional."""
    G = nx.Graph()
    # Tokenização refinada
    tokens = re.findall(r'[a-zA-Z]+|\d+|[\+\-\*/=\(\)\^]', str(problem_text))
    for i, token in enumerate(tokens):
        node_type = "operator" if token in '+-*/=^()' else "operand"
        G.add_node(i, label=token, type=node_type)
        if i > 0:
            G.add_edge(i-1, i, weight=1.0)
        # Conexões de precedência para densidade de Ricci
        if token in ['*', '/', '^']:
            if i > 1: G.add_edge(i, i-2, weight=2.0)
            if i < len(tokens) - 2: G.add_edge(i, i+2, weight=2.0)
    
    # Retorna como float32 para compatibilidade total com MXNet
    return nx.to_numpy_array(G, dtype='float32')

def prepare_binary_geometry():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    input_path = os.path.join(project_root, 'data', 'external_df.csv')
    output_h5 = os.path.join(project_root, 'data', 'geometry_data.h5')
    
    # Limpa arquivo anterior para evitar corrupção de metadados
    if os.path.exists(output_h5):
        os.remove(output_h5)
        print("🗑️ Arquivo H5 antigo removido.")

    if not os.path.exists(input_path):
        print(f"❌ Erro: {input_path} não encontrado.")
        return

    print("--- 🚀 MANIFOLD PREPER: Gerando HDF5 de Alta Performance ---")
    df = pd.read_csv(input_path)
    
    # Uso de GZIP nível 4 (Equilíbrio entre compressão e velocidade de leitura)
    with h5py.File(output_h5, 'w') as hf:
        for i, row in df.head(1000).iterrows():
            adj_matrix = build_math_logic_graph(row['problem'])
            
            # Chave rigorosamente formatada como idx_N
            g = hf.create_group(f"idx_{i}")
            g.create_dataset('matrix', data=adj_matrix, compression="gzip", compression_opts=4)
            g.attrs['problem'] = str(row['problem'])
            g.attrs['solution'] = str(row['solution'])
            
            if i % 100 == 0:
                print(f"📦 Empacotando Topologia: {i}/1000", flush=True)

    print(f"--- ✅ HDF5 Gerado com Sucesso em: {output_h5} ---")

if __name__ == "__main__":
    prepare_binary_geometry()

