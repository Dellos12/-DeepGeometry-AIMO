

import numpy as np
np.bool = np.bool_
np.float = float  # O MXNet costuma pedir este também
np.int = int      # E este para evitar o próximo erro
np.PZERO = 0.0
np.NZERO = -0.0
import networkx as nx
from GraphRicciCurvature.FormanRicci import FormanRicci

class RicciEngine:
    def __init__(self):
        print("--- 🚀 Motor Ricci Otimizado (Direct NumPy Mode) ---")

    def compute_geometry(self, adj_matrix):
        """
        Recebe a matriz como NumPy Array diretamente do HDF5.
        Elimina o gargalo de conversão JSON.
        """
        # Garante que os dados sejam um array NumPy para o NetworkX
        if not isinstance(adj_matrix, np.ndarray):
            adj_matrix = np.array(adj_matrix)

        # Reconstrói o grafo para análise geométrica
        G = nx.from_numpy_array(adj_matrix)
        
        # Instancia o calculador de Ricci (Forman)
        frc = FormanRicci(G)
        frc.compute_ricci_curvature()
        
        # Extrai as curvaturas das arestas (usadas para o Glow visual)
        curvatures = nx.get_edge_attributes(frc.G, "formanCurvature")
        
        return frc.G, curvatures

    def get_critical_nodes(self, G):
        """Mapeia a importância dos nós baseada na geometria local"""
        node_importance = {}
        for node in G.nodes():
            edges = G.edges(node)
            if edges:
                avg_curv = np.mean([G[u][v].get('formanCurvature', 0) for u, v in edges])
                node_importance[node] = avg_curv
        return node_importance
