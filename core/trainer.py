import numpy as np
# Compatibilidade NumPy 1.23.5 / MXNet
np.bool, np.float, np.int = np.bool_, float, int
np.PZERO, np.NZERO = 0.0, -0.0

import mxnet as mx
from mxnet import gluon, autograd, nd

class GeometryTrainer:
    def __init__(self, net, lr=0.0008):
        self.net = net
        # Adam com Weight Decay para regularizar a superfície da variedade
        self.trainer = gluon.Trainer(
            net.collect_params(), 
            'adam', 
            {'learning_rate': lr, 'wd': 0.001}
        )
        self.loss_fn = gluon.loss.HuberLoss(rho=1.0)
        self.prev_loss = float('inf')

    def train_step(self, tokens, adj, ricci, target_log, pulse_vector, geodesic_dist=None):
        with autograd.record():
            # Predição no espaço latente
            output = self.net(tokens, adj, ricci, pulse_vector)
            target_nd = nd.array([target_log]).reshape(output.shape)
            
            # Cálculo de erro base
            base_loss = self.loss_fn(output, target_nd)
            
            # AJUSTE GEOMÉTRICO: Se o caminho geodésico for complexo, o erro pesa mais.
            # Isso força a rede a "aprender a topologia" do caminho correto.
            if geodesic_dist is not None:
                geo_tensor = nd.array([geodesic_dist]).reshape(base_loss.shape)
                # O fator 0.1 controla a influência da topologia no aprendizado
                total_loss = base_loss * (1.0 + 0.1 * nd.log1p(geo_tensor))
            else:
                total_loss = base_loss
        
        total_loss.backward()
        self.trainer.step(1)
        
        current_loss = float(nd.mean(total_loss).asnumpy())
        improved = current_loss < self.prev_loss
        self.prev_loss = current_loss
        
        return current_loss, float(output.asnumpy()), improved