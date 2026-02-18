#include "ofApp.h"

//--------------------------------------------------------------
void ofApp::setup(){
    ofSetFrameRate(60);
    ofBackground(0);
    ofEnableSmoothing();
    
    receiver.setup(5005);
    
    // Inicialização do Estado Bio-Inspirado
    rotationY = 0;
    brainGlow = 1.0;
    hue = 160;       // Ciano inicial
    targetHue = 160;
    neurons.clear();     
}

//--------------------------------------------------------------
void ofApp::update(){
     // 1. CINEMÁTICA DO AMBIENTE
    rotationY += 0.2f;

    // 2. FÍSICA E RESTRIÇÃO HIPERBÓLICA (POINCARÉ)
    for(size_t i = 0; i < neurons.size(); i++){
        for(size_t j = i + 1; j < neurons.size(); j++){
            glm::vec3 dir = neurons[i].pos - neurons[j].pos;
            float dist = glm::length(dir);
            if(dist < 55.0f && dist > 0.0f){
                float f = (1.0f - dist/55.0f) * 0.4f;
                neurons[i].pos += glm::normalize(dir) * f;
                neurons[j].pos -= glm::normalize(dir) * f;
            }
        }

        // BLOCO CORRIGIDO: Restrição de Poincaré usando funções globais GLM
        float distFromCenter = glm::length(neurons[i].pos);
        if(distFromCenter > hyperbolicRadius) {
            neurons[i].pos = glm::normalize(neurons[i].pos) * (hyperbolicRadius * 0.98f); 
        }
    }

    // 3. RECEPTOR OSC (PROCESSAMENTO DE DADOS)
    while(receiver.hasWaitingMessages()){
        ofxOscMessage m; 
        receiver.getNextMessage(m);

        if(m.getAddress() == "/node/pos"){
            size_t id = (size_t)m.getArgAsInt(0);
            if(id >= neurons.size()) neurons.resize(id + 1);
            
            glm::vec3 targetPos;
            targetPos.x = m.getArgAsFloat(1);
            targetPos.y = m.getArgAsFloat(2);
            targetPos.z = m.getArgAsFloat(3);

            // Interpolação suave para evitar saltos na membrana
            neurons[id].pos.x = ofLerp(neurons[id].pos.x, targetPos.x, 0.08f);
            neurons[id].pos.y = ofLerp(neurons[id].pos.y, targetPos.y, 0.08f);
            neurons[id].pos.z = ofLerp(neurons[id].pos.z, targetPos.z, 0.08f);
        }
        
        if(m.getAddress() == "/node/geodesic"){
            for(auto &n : neurons) n.isGeodesic = false;
            geodesicPath.clear();

            for(size_t k = 0; k < (size_t)m.getNumArgs(); k++){
                int gId = m.getArgAsInt(k);
                if(gId >= 0 && (size_t)gId < neurons.size()){
                    neurons[gId].isGeodesic = true;
                    geodesicPath.addVertex(neurons[gId].pos);
                }
            }
            if(geodesicPath.size() > 2){
                geodesicPath = geodesicPath.getSmoothed(3);
            }
        }

        if(m.getAddress() == "/node/edges"){
            size_t id = (size_t)m.getArgAsInt(0);
            if(id < neurons.size()){
                neurons[id].neighborIDs.clear();
                for(size_t k=1; k<(size_t)m.getNumArgs(); k++){
                    neurons[id].neighborIDs.push_back(m.getArgAsInt(k));
                }
            }
        }

        if(m.getAddress() == "/brain/glow") brainGlow = ofLerp(brainGlow, m.getArgAsFloat(0), 0.1f);
        if(m.getAddress() == "/brain/error") targetColor = (m.getArgAsFloat(0) > 0.5f) ? ofColor(255, 10, 150) : ofColor(0, 200, 255);
    }
    currentColor.lerp(targetColor, 0.05f);    

      
}

//--------------------------------------------------------------
void ofApp::draw(){    
 ofEnableDepthTest(); 
    ofEnableBlendMode(OF_BLENDMODE_ADD); // Soma de luz para brilho Neon
    
    cam.begin();
    ofRotateYDeg(rotationY); 

    float time = ofGetElapsedTimef();
    float waveSpeed = time * 2.5f; // Velocidade da ressonância de 2.0Hz

    // 1. REDOMA DE POINCARÉ (ESTRUTURA LÍMPIDA)
    ofNoFill();
    ofSetLineWidth(0.5f); // Espessura uniforme para toda a estrutura
    ofSetColor(currentColor, 35); 
    ofDrawSphere(0, 0, 0, 450); // Malha da esfera
    
    ofSetLineWidth(1.0f); // Apenas o horizonte de eventos um pouco mais nítido
    ofSetColor(currentColor, 60);
    ofDrawCircle(0, 0, 0, 450); 
    ofFill();

    // 2. GRAFO UNIFICADO (ESTÉTICA PLEXUS HAIRLINE)
    ofSetLineWidth(0.5f); // <--- RIGOROSAMENTE UNIFORME

    for(size_t i = 0; i < neurons.size(); i++){
        // Cálculo do Pulso de Ressonância (Onda de Choque)
        float distToCenter = glm::length(neurons[i].pos);
        float ripple = sin(distToCenter * 0.05f - waveSpeed);
        ripple = pow(max(0.0f, ripple), 4.0f); // Pulso agudo e futurista

        for(int nId : neurons[i].neighborIDs){
            if(nId >= 0 && (size_t)nId < neurons.size()){
                float distEdge = glm::distance(neurons[i].pos, neurons[(size_t)nId].pos);
                float alpha = ofMap(distEdge, 0, 250, 140, 0, true);
                
                if(alpha > 0){
                    ofColor edgeColor = currentColor;
                    
                    // DESTAQUE POR LUMINOSIDADE (Não por espessura)
                    // Se for geodésico (Dijkstra), o brilho é fixo e alto.
                    // Se for comum, o brilho depende do pulso (Ripple).
                    float highlight = (neurons[i].isGeodesic && neurons[(size_t)nId].isGeodesic) ? 0.8f : ripple;
                    
                    if(highlight > 0.2f) {
                        // O branco "incandescente" substitui a necessidade de linhas grossas
                        edgeColor.lerp(ofColor(255, 255, 255), highlight * 0.8f);
                    }

                    // Renderização final da aresta
                    ofSetColor(edgeColor, alpha * (0.4f + highlight * 0.6f) * brainGlow);
                    ofDrawLine(neurons[i].pos, neurons[(size_t)nId].pos);
                }
            }
        }

        // 3. NEURÔNIOS (ÁTOMOS DA TOPOLOGIA)
        float topoStress = ofMap(distToCenter, 0, 450, 0, 1.0f);
        
        // Transição CROMÁTICA: Ciano (estável) -> Magenta (estresse/borda)
        ofColor nodeColor = currentColor.getLerped(ofColor(255, 0, 180), topoStress);
        
        // Ativação visual por geodésica ou pulso
        if(ripple > 0.8f || neurons[i].isGeodesic) {
            nodeColor = ofColor(255, 255, 255); // Branco puro na ativação
        }

        // Núcleo central minimalista
        ofSetColor(nodeColor, 220 * brainGlow);
        ofDrawSphere(neurons[i].pos, 1.1f);
        
        // Aura Neon sutil
        ofSetColor(nodeColor, 40 * brainGlow);
        ofDrawSphere(neurons[i].pos, 3.0f);
    }

    // 4. HUD DE ESTADO (TELEMETRIA VISUAL)
    ofSetColor(255, 180);
    ofDrawBitmapString("TOPOLOGY: HYPERBOLIC POINCARE DISK", -440, -310);
    ofDrawBitmapString("RESONANCE: 2.0Hz", -440, -290);
    ofDrawBitmapString("RICCI PLASTICITY: " + ofToString(brainGlow, 2), -440, -270);

    cam.end();
    ofDisableBlendMode();
}   

//--------------------------------------------------------------
void ofApp::exit(){

}

//--------------------------------------------------------------
void ofApp::keyPressed(int key){

}

//--------------------------------------------------------------
void ofApp::keyReleased(int key){
    if(key == 's' || key == 'S'){
        // Gera um nome de arquivo baseado no tempo para não sobrescrever
        string fileName = "screenshot_" + ofGetTimestampString() + ".png";
        ofSaveScreen(fileName);
        ofLogNotice() << "--- 📸 Captura de Tela Salva: " << fileName << " ---";
    }
}

//--------------------------------------------------------------
void ofApp::mouseMoved(int x, int y ){

}

//--------------------------------------------------------------
void ofApp::mouseDragged(int x, int y, int button){

}

//--------------------------------------------------------------
void ofApp::mousePressed(int x, int y, int button){

}

//--------------------------------------------------------------
void ofApp::mouseReleased(int x, int y, int button){

}

//--------------------------------------------------------------
void ofApp::mouseScrolled(int x, int y, float scrollX, float scrollY){

}

//--------------------------------------------------------------
void ofApp::mouseEntered(int x, int y){

}

//--------------------------------------------------------------
void ofApp::mouseExited(int x, int y){

}

//--------------------------------------------------------------
void ofApp::windowResized(int w, int h){

}

//--------------------------------------------------------------
void ofApp::gotMessage(ofMessage msg){

}

//--------------------------------------------------------------
void ofApp::dragEvent(ofDragInfo dragInfo){ 

}
