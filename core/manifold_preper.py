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
    tokens = re.findall(r'[a-zA-Z]+|\d+|[\+\-\*/=\(\)\^]', str(problem_text))
    for i, token in enumerate(tokens):
        node_type = "operator" if token in '+-*/=^()' else "operand"
        G.add_node(i, label=token, type=node_type)
        if i > 0:
            G.add_edge(i-1, i, weight=1.0)
        if token in ['*', '/', '^']:
            if i > 1: G.add_edge(i, i-2, weight=2.0)
            if i < len(tokens) - 2: G.add_edge(i, i+2, weight=2.0)
    return nx.to_numpy_array(G, dtype='float32')

def generate_checksum(file_path):
    """Gera um Hash SHA-256 para garantir a integridade do hiperplano."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def prepare_binary_geometry():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    input_path = os.path.join(project_root, 'data', 'external_df.csv')
    output_h5 = os.path.join(project_root, 'data', 'geometry_data.h5')
    
    if not os.path.exists(input_path):
        print(f"❌ Erro: {input_path} não encontrado.")
        return

    print("--- 🚀 MANIFOLD PREPER: Gerando HDF5 de Alta Performance ---")
    df = pd.read_csv(input_path)
    
    with h5py.File(output_h5, 'w') as hf:
        for i, row in df.head(1000).iterrows():
            # Gera a matriz de adjacência binária
            adj_matrix = build_math_logic_graph(row['problem'])
            
            # Cria o grupo para o problema específico
            g = hf.create_group(f"idx_{i}")
            g.create_dataset('matrix', data=adj_matrix, compression="gzip", compression_opts=9)
            g.attrs['problem'] = str(row['problem'])
            g.attrs['solution'] = str(row['solution'])
            
            if i % 100 == 0:
                print(f"Processados: {i}/1000")

    # GERAÇÃO DO SELO DE INTEGRIDADE
    h5_hash = generate_checksum(output_h5)
    with open(output_h5 + ".sha256", "w") as f:
        f.write(h5_hash)
    
    print(f"--- ✅ HDF5 Gerado com Sucesso! ---")
    print(f"--- 🛡️ SHA256: {h5_hash} ---")

if __name__ == "__main__":
    prepare_binary_geometry()
