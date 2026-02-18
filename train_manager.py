import numpy as np
# Compatibilidade NumPy/MXNet
np.bool, np.float, np.int = np.bool_, float, int
np.PZERO, np.NZERO = 0.0, -0.0

import h5py
import time
import os
import re
import networkx as nx
from mxnet import nd
import geomstats.backend as gs
from geomstats.geometry.hyperbolic import Hyperbolic

# Motores do Projeto
from core.model import init_model
from core.trainer import GeometryTrainer
from core.ricci_engine import RicciEngine
from core.oscillator import Oscillator
from telemetry.osc_bridge import OSCBridge

def extract_numeric_answer(text):
    if not isinstance(text, str): return 0.0
    match = re.findall(r'\\boxed\{(-?\d+\.?\d*)\}', text)
    return float(match[-1]) if match else 0.0

# 1. INICIALIZAÇÃO DA VARIEDADE DE POINCARÉ (CORRIGIDO)
# coords_type='ball' define o modelo de Disco de Poincaré
manifold = Hyperbolic(dim=2, coords_type='ball')
metric = manifold.metric

def start_manager():
    print("--- 🧠 MANAGER: INICIANDO FLUXO GEODÉSICO HIPERBÓLICO ---", flush=True)
    h5_path = os.path.join('data', 'geometry_data.h5')
    
    if not os.path.exists(h5_path):
        print(f"❌ Erro: {h5_path} não encontrado.", flush=True)
        return

    # INICIALIZAÇÃO DOS MOTORES
    bridge = OSCBridge(host="127.0.0.1", port=5005)
    engine = RicciEngine()
    net = init_model(embed_dim=128)
    trainer_logic = GeometryTrainer(net, lr=0.0008)
    osc = Oscillator(frequency=2.0, amplitude=0.4)

    with h5py.File(h5_path, 'r+') as hf:
        epoch = 0
        while True:
            # Ordenação segura das chaves
            keys = sorted(hf.keys(), key=lambda x: int(x.split('_')[-1]))
            
            for key in keys:
                group = hf[key]
                adj_np = group['matrix'][:]
                
                # A) ALVO LOGARÍTMICO
                actual_target = extract_numeric_answer(group.attrs['solution'])
                target_log = np.sign(actual_target) * np.log1p(abs(actual_target))
                
                # B) CÁLCULO DA GEOMETRIA (RICCI)
                G, curvatures = engine.compute_geometry(adj_np)
                ricci_nd = nd.array([list(curvatures.values())])
                
                # C) ENVIO DE ARESTAS PARA O MONITOR (PLEXUS)
                for node_id in G.nodes():
                    neighbors = list(G.neighbors(node_id))
                    if neighbors:
                        bridge.send_telemetry("/node/edges", [int(node_id)] + [int(n) for n in neighbors])

                # D) DIJKSTRA (GEODÉSICA)
                try:
                    target_node = len(G.nodes) - 1
                    path_len = nx.dijkstra_path_length(G, 0, target_node, weight='weight')
                    geodesic_nodes = nx.dijkstra_path(G, 0, target_node, weight='weight')
                    bridge.send_telemetry("/node/geodesic", [int(n) for n in geodesic_nodes])
                except:
                    path_len = float(len(G.nodes))

                # E) SPRING LAYOUT (PROJEÇÃO VISUAL)
                pos = nx.spring_layout(G, dim=3, k=1.2, seed=42)
                for node_id, coords in pos.items():
                    bridge.send_telemetry("/node/pos", [int(node_id)] + [float(c*450) for c in coords])

                # F) PASSO DE TREINO (COM PESO GEODÉSICO)
                loss_val, pred_log, improved = trainer_logic.train_step(
                    nd.ones((1, len(G.nodes))), nd.array([adj_np]), ricci_nd, target_log, 
                    nd.array(osc.get_pulse(dim=128)), geodesic_dist=path_len
                )

                # G) PLASTICIDADE DE RICCI AGRESSIVA (CORRIGIDO)
                if improved:
                    raw_curv = np.abs(list(curvatures.values()))
                    ricci_influence = np.outer(raw_curv, raw_curv)
                    
                    # np.zeros recebe a tupla shape diretamente
                    n_shape = adj_np.shape
                    ricci_weights = np.zeros(n_shape)
                    
                    limit_i = min(ricci_influence.shape[0], n_shape[0])
                    limit_j = min(ricci_influence.shape[1], n_shape[1])
                    ricci_weights[:limit_i, :limit_j] = ricci_influence[:limit_i, :limit_j]
                    
                    loss_tension = np.clip(loss_val * 0.15, 0.02, 0.6)
                    adj_np = np.clip(adj_np + (ricci_weights * loss_tension), 0.0, 5.0)
                    bridge.send_telemetry("/brain/glow", float(1.5 + loss_tension)) 
                else:
                    decay_rate = 0.995 - (min(loss_val, 1.0) * 0.01)
                    adj_np *= decay_rate
                    bridge.send_telemetry("/brain/glow", 0.5)

                # H) TELEMETRIA DE TERMINAL (CORRIGIDO)
                try:
                    idx_num = int(key.split('_')[-1])
                except (ValueError, IndexError):
                    idx_num = 0

                if idx_num % 10 == 0:
                    pred_real = np.sign(pred_log) * (np.expm1(abs(pred_log)))
                    print(f"Epo {epoch} | {key} | PathLen: {path_len:.2f} | Loss: {loss_val:.4f} | Pred: {pred_real:.2f} | Imp: {improved}", flush=True)

                if idx_num % 100 == 0:
                    net.save_parameters("data/latent_space/manifold_auto.params")

                time.sleep(0.01)
            epoch += 1

if __name__ == "__main__":
    start_manager()

