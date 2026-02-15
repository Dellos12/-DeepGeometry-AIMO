#pragma once

#include "ofMain.h"
#include "ofxOsc.h"

// 1. Definição da estrutura que o compilador não estava encontrando
struct Neuron {
    glm::vec3 pos;               // Posição no espaço 3D
    vector<int> neighborIDs;     // IDs dos neurônios conectados
};

class ofApp : public ofBaseApp{

	public:
		void setup() override;
		void update() override;
		void draw() override;
		void exit() override;

		void keyPressed(int key) override;
		void keyReleased(int key) override;
		void mouseMoved(int x, int y ) override;
		void mouseDragged(int x, int y, int button) override;
		void mousePressed(int x, int y, int button) override;
		void mouseReleased(int x, int y, int button) override;
		void mouseScrolled(int x, int y, float scrollX, float scrollY) override;
		void mouseEntered(int x, int y) override;
		void mouseExited(int x, int y) override;
		void windowResized(int w, int h) override;
		void dragEvent(ofDragInfo dragInfo) override;
		void gotMessage(ofMessage msg) override;
		
		vector<Neuron> neurons;
    	ofEasyCam cam;
    
		// ... dentro da class ofApp

		// ... dentro da class ofApp
    float inferenceError;
    ofColor currentColor;
    ofColor targetColor;

    float repulsionStrength; // Força de afastamento entre neurônios
    float friction;          // Para o movimento não ser infinito e caótico

		ofxOscReceiver receiver;
    
    
    // Variáveis que o compilador sentiu falta:
    float currentCurvature;
    float currentResonance;
    float rotationY;
	float brainGlow; 
	float hue;            // Matiz atual
	float targetHue;      // Matiz desejada pelo Python
	float pulseVelocity;  // Velocidade do batimento

};
