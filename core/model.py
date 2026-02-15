
import mxnet as mx
from mxnet import gluon, nd
from mxnet.gluon import nn

class DeepGeometryNet(gluon.Block):
    def __init__(self, vocab_size=5000, embed_dim=128, hidden_dim=256, **kwargs):
        super(DeepGeometryNet, self).__init__(**kwargs)
        with self.name_scope():
            self.embedding = nn.Embedding(vocab_size, embed_dim)
            self.g_conv = nn.Dense(hidden_dim, flatten=False)
            self.norm = nn.LayerNorm()
            
            self.classifier = nn.Sequential()
            with self.classifier.name_scope():
                self.classifier.add(nn.Dense(hidden_dim // 2, activation='tanh'))
                self.classifier.add(nn.Dropout(0.1))
                self.classifier.add(nn.Dense(1))
    def forward(self, tokens, adj_matrix, ricci_curvatures, pulse_vector):
        # 1. Embedding + Injeção de Pulso
        x = self.embedding(tokens) # Shape: [1, N_tokens, 128]
        x = x + nd.expand_dims(pulse_vector, axis=0)

        # 2. SINCRONIZAÇÃO ELÁSTICA (Correção do Erro de Shape)
        target_n = x.shape[1]   # Ex: 60
        current_n = ricci_curvatures.shape[1] # Ex: 59

        if current_n < target_n:
            # Se faltar curvatura, fazemos o padding com zeros
            diff = target_n - current_n
            padding = nd.zeros((1, diff), ctx=x.context)
            ricci_curvatures = nd.concat(ricci_curvatures, padding, dim=1)
        elif current_n > target_n:
            # Se sobrar, cortamos o excesso
            ricci_curvatures = nd.slice_axis(ricci_curvatures, axis=1, begin=0, end=target_n)

        # 3. Pesagem Ricci (Agora os shapes estarão [1, 60, 128] e [1, 60, 1])
        ricci_expanded = nd.expand_dims(ricci_curvatures, axis=-1)
        x = nd.broadcast_mul(x, ricci_expanded)
        
        # 4. Processamento de Grafo (Restante do código...)
        h = self.g_conv(x)
        # ...

        if h.ndim == 2: h = h.expand_dims(0)
        h = nd.batch_dot(adj_matrix, h)
        h = self.norm(h)
        
        # 4. Pooling e Predição
        pooled = nd.mean(h, axis=1)
        return self.classifier(pooled)

def init_model(vocab_size=5000, embed_dim=128, hidden_dim=256):
    net = DeepGeometryNet(vocab_size, embed_dim, hidden_dim)
    net.initialize(mx.init.Xavier(), ctx=mx.cpu())
    return net
