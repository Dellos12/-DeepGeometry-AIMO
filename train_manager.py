import numpy as np
# Compatibilidade NumPy 1.23.5 / MXNet
np.bool, np.float, np.int = np.bool_, float, int
np.PZERO, np.NZERO = 0.0, -0.0

import h5py
import time
import os
import re
import hashlib
import networkx as nx
from mxnet import nd
from core.model import init_model
from core.trainer import GeometryTrainer
from core.ricci_engine import RicciEngine
from core.oscillator import Oscillator
from telemetry.osc_bridge import OSCBridge

def generate_checksum(file_path):
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def extract_numeric_answer(text):
    if not isinstance(text, str): return 0.0
    match = re.findall(r'\\boxed\{(-?\d+\.?\d*)\}', text)
    return float(match[-1]) if match else 0.0

def start_manager():
    print("--- 🧠 MANAGER: VALIDANDO INTEGRIDADE DO HIPERPLANO ---")
    h5_path = os.path.join('data', 'geometry_data.h5')
    hash_path = h5_path + ".sha256"

    # 1. VALIDAÇÃO SHA-256
    if not os.path.exists(h5_path) or not os.path.exists(hash_path):
        print("❌ Erro: Dataset binário ou Checksum ausente!")
        return

    with open(hash_path, "r") as f:
        expected_hash = f.read().strip()
    
    if generate_checksum(h5_path) != expected_hash:
        print("❌ ALERTA: Checksum falhou! O dataset foi alterado.")
        return
    print("--- ✅ Integridade de Dados Confirmada ---")

    # 2. INICIALIZAÇÃO DOS SISTEMAS
    bridge = OSCBridge(host="127.0.0.1", port=5005)
    engine = RicciEngine()
    net = init_model(embed_dim=128)
    trainer_logic = GeometryTrainer(net, lr=0.0008)
    osc = Oscillator(frequency=2.0, amplitude=0.4)

    # 3. LOOP DE TREINO HDF5
    with h5py.File(h5_path, 'r') as hf:
        epoch = 0
        while True:
            for key in sorted(hf.keys()):
                group = hf[key]
                adj_np = group['matrix'][:]
                
                # Alvo Real e Escalonamento Logarítmico (Weber-Fechner)
                actual_target = extract_numeric_answer(group.attrs['solution'])
                target_log = np.sign(actual_target) * np.log1p(abs(actual_target))

                # Geometria de Ricci e Layout 3D
                G, curvatures = engine.compute_geometry(adj_np)
                pos = nx.spring_layout(G, dim=3, k=1.2, seed=42)

                # TELEMETRIA VISUAL (OF)
                for node_id, coords in pos.items():
                    bridge.send_telemetry("/node/pos", [
                        int(node_id),
                        float(coords[0] * 450),
                        float(coords[1] * 450),
                        float(coords[2] * 450)
                    ])
                    neighbors = list(G.neighbors(node_id))
                    if neighbors:
                        bridge.send_telemetry("/node/edges", [int(node_id)] + [int(n) for n in neighbors])

                # PASSO DE TREINO COM INJEÇÃO SINÁPTICA
                pulse_nd = nd.array(osc.get_pulse(dim=128))
                loss_val, pred_log = trainer_logic.train_step(
                    nd.ones((1, len(G.nodes))), 
                    nd.array([adj_np]), 
                    nd.array([list(curvatures.values())]), 
                    target_log, 
                    pulse_nd
                )

                # DECODIFICAÇÃO PARA MONITORAMENTO
                pred_real = np.sign(pred_log) * (np.expm1(abs(pred_log)))

                # TELEMETRIA DE ESTADO (BRILHO E COR)
                bridge.send_telemetry("/brain/glow", float(nd.mean(pulse_nd).asscalar() + 0.5))
                bridge.send_telemetry("/brain/error", float(min(loss_val, 1.0)))

                # Feedback do Oscilador
                osc.update_frequency(2.0 + min(loss_val * 2, 8.0))

                if int(key.split('_')[1]) % 20 == 0:
                    print(f"Epo {epoch} | {key} | Loss: {loss_val:.4f} | Pred: {pred_real:.2f} | Real: {actual_target}")

                time.sleep(0.01)
            epoch += 1

if __name__ == "__main__":
    start_manager()
