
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





## 🛠️ Configuração do Ambiente (Conda + Pip)

```bash
# 1. Criação do Ambiente
conda create -n deep_geometry python=3.10 -y
conda activate deep_geometry

# 2. Motores de IA e Otimização Intel
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
conda config --add channels https://software.repos.intel.com/python/conda/
conda config --add channels conda-forge
conda install -c https://software.repos.intel.com/python/conda/ -c conda-forge mkl=2024.0.0

# 3. Dependências de Processamento e Geometria
pip install mxnet==1.9.1 pandas numpy==1.23.5 scikit-learn joblib
pip install sentence-transformers umap-learn python-osc
pip install geomstats GraphRicciCurvature networkx h5py kaggle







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

