
import mxnet as mx
from mxnet import gluon, autograd, nd

class GeometryTrainer:
    def __init__(self, net, lr=0.0008):
        self.net = net
        # Adam: Otimizador resiliente para grafos complexos
        self.trainer = gluon.Trainer(
            net.collect_params(), 
            'adam', 
            {'learning_rate': lr, 'wd': 0.001}
        )
        # HuberLoss: Amortece outliers matemáticos no hiperplano
        self.loss_fn = gluon.loss.HuberLoss(rho=1.0)

    def train_step(self, tokens, adj, ricci, target_log, pulse_vector):
        """Executa o passo de treino com injeção de pulso sináptico."""
        with autograd.record():
            # Forward pass com o pulso do oscilador
            output = self.net(tokens, adj, ricci, pulse_vector)
            
            # Alvo já deve vir escalonado em log1p do manager
            target_nd = nd.array([target_log]).reshape(output.shape)
            
            # Cálculo da perda
            loss = self.loss_fn(output, target_nd)
        
        # Backpropagation
        loss.backward()
        
        # Atualização dos parâmetros
        self.trainer.step(1)
        
        return float(nd.mean(loss).asnumpy()), float(output.asnumpy())
