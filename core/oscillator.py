	
import numpy as np
np.bool = np.bool_
np.float = float  # O MXNet costuma pedir este também
np.int = int      # E este para evitar o próximo erro


import time

class Oscillator:
    def __init__(self, frequency=1.0, amplitude=0.5):
        self.frequency = frequency
        self.amplitude = amplitude
        self.start_time = time.time()
        print(f"--- 🌊 Gerador de Ressonância Ativo ({frequency}Hz) ---")

    def get_pulse(self, dim):
        """
        Gera um vetor de estímulo baseado em oscilação harmônica.
        dim: Dimensão do embedding do modelo (ex: 128)
        """
        elapsed = time.time() - self.start_time
        
        # Cria uma onda senoidal baseada no tempo para cada dimensão
        # Adicionamos uma fase levemente diferente para cada neurônio 'vibrar' diferente
        phases = np.linspace(0, 2 * np.pi, dim)
        pulse = self.amplitude * np.sin(2 * np.pi * self.frequency * elapsed + phases)
        
        return pulse.astype('float32')

    def update_frequency(self, new_freq):
        """Ajusta a frequência conforme a 'excitação' do cérebro (Loss ou Curvatura)"""
        self.frequency = new_freq

if __name__ == "__main__":
    # Teste rápido de vibração
    osc = Oscillator(frequency=2.0)
    print(f"Pulso de teste (primeiros 5 valores): {osc.get_pulse(128)[:5]}")
