
# /home/devildev/DeepField_Project/telemetry/osc_bridge.py
from pythonosc import udp_client

class OSCBridge:
    def __init__(self, host="127.0.0.1", port=5005):
        """Inicializa o cliente OSC para comunicação com o OpenFrameworks."""
        self.client = udp_client.SimpleUDPClient(host, port)
        print(f"📡 OSC Bridge conectada em {host}:{port}")

    def send_telemetry(self, address, value):
        """Envia mensagens via protocolo OSC."""
        try:
            self.client.send_message(address, value)
        except Exception as e:
            print(f"❌ Erro ao enviar OSC: {e}")

	
