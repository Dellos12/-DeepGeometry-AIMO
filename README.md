
🧠 Ricci Neural Manifold: Bio-inspired IA para AIMO
Este projeto implementa uma arquitetura de rede neural bio-inspirada de alta performance, projetada para resolver problemas de raciocínio matemático complexo (AIMO). Através da fusão de Geometria Diferencial (Curvatura de Ricci), Grafos Dinâmicos e Neurociência Computacional, o sistema estabiliza magnitudes extremas em um hiperplano ancorado, com telemetria 3D em tempo real via OpenFrameworks.

## 📊 Fonte de Dados (Kaggle)

O sistema foi treinado utilizando dados de competições matemáticas internacionais (AIME, AMC, IMO) consolidados para o desafio **AI Mathematical Olympiad**.

*   **Dataset:** [AIMO External Dataset](https://www.kaggle.com)
*   **Comando para Download:**
    ```bash
    kaggle datasets download -d alejopaullier/aimo-external-dataset --unzip -p data/
    ```
*   **Arquivo Principal:** `external_df.csv` (Deve ser movido para a pasta `/data` antes de rodar o `manifold_preper.py`).



🚀 Estrutura de Diretórios
Para construir a árvore do projeto via terminal:

Arquitetura do Diretório:

bash

mkdir -p DeepField_Project/{core,telemetry,visualizer/src,data/latent_space} && \
touch DeepField_Project/core/{__init__,model,manifold_preper,ricci_engine,oscillator,mock_gen,trainer}.py && \
touch DeepField_Project/telemetry/{__init__,osc_bridge}.py && \
touch DeepField_Project/train_manager.py && \
echo "Estrutura Bio-Inspirada SHA-256 Criada!"



.
├── core/                       # Motores Geométricos e Neurais
│   ├── manifold_preper.py      # Conversor HDF5 de Alta Performance
│   ├── model.py                # Arquitetura DeepGeometryNet (MXNet)
│   ├── ricci_engine.py         # Motor de Curvatura de Ricci de Forman
│   ├── oscillator.py           # Gerador de Ressonância Bio-Sináptica
│   └── trainer.py              # Lógica de Treino (Huber Loss + Adam)
├── data/                       # Armazenamento de Dados (HDF5 / CSV)
│   ├── external_df.csv         # Dataset AIMO Original
│   ├── geometry_data.h5        # Dataset Binário Comprimido
│   └── latent_space/           # Checkpoints e Pesos da Rede
├── telemetry/                  # Protocolos de Comunicação
│   └── osc_bridge.py           # Ponte OSC (Python -> C++)
├── train_manager.py            # Orquestrador Central do Sistema
└── visualizer/                 # Monitor de Membrana Neural (C++)
    └── menbrana_IA/            # Projeto OpenFrameworks (OF)
        └── src/                # main.cpp, ofApp.cpp, ofApp.h


🛠 Preparação do Ambiente (Conda + Pip)
Execute a sequência exata abaixo para garantir a compatibilidade entre o legado MXNet e bibliotecas modernas de geometria:
bash
# 1. Criação do Ambiente
conda create -n deep_geometry python=3.10 -y
conda activate deep_geometry

# 2. Otimização Intel MKL (Essencial para MXNet)
conda install -c intel mkl=2024.0.0 -y
conda config --add channels https://software.repos.intel.com
conda install -c https://software.repos.intel.com mkl=2024.0.0

# 3. Core Engine & Compatibilidade NumPy
pip install mxnet==1.9.1 pandas numpy==1.23.5 scikit-learn joblib

# 4. Processamento de Linguagem e Telemetria
pip install torch --index-url https://download.pytorch.org
pip install sentence-transformers umap-learn python-osc

# 5. Geometria Diferencial e Grafos
pip install geomstats GraphRicciCurvature networkx h5py


🚦 Sequência de Execução
Monitor Visual (OF): Inicie o receptor antes da IA para evitar perda de pacotes.
bash
cd visualizer/menbrana_IA && make && ./bin/menbrana_IA


Manifold Prep: Gere os binários HDF5 para leitura ultra-rápida.
bash
python core/manifold_preper.py


Train Manager: Inicie o motor de inferência e treinamento.
bash
python train_manager.py
Use o código com cuidado.

🔬 Conceitos Chave do Projeto
Weber-Fechner Scaling: Utilizamos o escalonamento logarítmico (log1p) para comprimir a imensidão matemática (0 a 400.000) em um intervalo estável, protegendo a ancoragem do hiperplano.
Ruído Sináptico: Um oscilador harmônico de 2.0Hz injeta vibração nos neurônios durante o treino, aumentando a resiliência do modelo a variações de entrada.
Plexus Telemetry: O monitor em C++ traduz o Loss em estados cromáticos (Azul/Calma -> Magenta/Erro) e desenha as arestas do grafo conforme a tensão geométrica de Ricci.

### 🛡️ Selo de Integridade de Dados
**Versão Atual do Hiperplano (HDF5):**  
`SHA-256: 2f164d3d958e47eaf643ec01d813b60c03ee6d48dd2fb7b26f44e9cc1c931a2b`  
*Assinado via GPG para garantir a ancoragem imutável dos dados de treino.*

