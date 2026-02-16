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
     // 1. ROTAÇÃO E ESCALONAMENTO DO AMBIENTE
    rotationY += 0.2f;
    ofVec3f mainScale(360, 320, 360); // Volume da Membrana Neural

    // 2. FÍSICA BIO-INSPIRADA (REPULSÃO E RESTRIÇÃO)
    for(size_t i = 0; i < neurons.size(); i++){
        // Loop de colisão/repulsão para evitar sobreposição de neurônios
        for(size_t j = i + 1; j < neurons.size(); j++){
            ofVec3f dir = neurons[i].pos - neurons[j].pos;
            float dist = dir.length();
            // Se a distância for menor que 55, os neurônios se empurram
            if(dist < 55 && dist > 0){
                float f = (1.0 - dist/55.0) * 0.4f;
                neurons[i].pos += dir.getNormalized() * f;
                neurons[j].pos -= dir.getNormalized() * f;
            }
        }

        // Restrição Elipsoide: Mantém todos os neurônios dentro da "bolha" cerebral
        float check = pow(neurons[i].pos.x/mainScale.x, 2) + 
                      pow(neurons[i].pos.y/mainScale.y, 2) + 
                      pow(neurons[i].pos.z/mainScale.z, 2);
        
        if(check > 1.0) {
            // Puxa suavemente o neurônio de volta para o limite da membrana
            neurons[i].pos *= 0.97; 
        }
    }

    // 3. RECEPTOR OSC (PROCESSAMENTO DE DADOS DO PYTHON)
    while(receiver.hasWaitingMessages()){
        ofxOscMessage m; 
        receiver.getNextMessage(m);

        // Recebe posições X, Y, Z calculadas pelo Spring Layout do Python
        if(m.getAddress() == "/node/pos"){
            size_t id = (size_t)m.getArgAsInt(0);
            if(id >= neurons.size()) neurons.resize(id + 1);
            
            // ofLerp garante que o movimento entre os problemas seja suave e orgânico
            neurons[id].pos.x = ofLerp(neurons[id].pos.x, m.getArgAsFloat(1), 0.05);
            neurons[id].pos.y = ofLerp(neurons[id].pos.y, m.getArgAsFloat(2), 0.05);
            neurons[id].pos.z = ofLerp(neurons[id].pos.z, m.getArgAsFloat(3), 0.05);
        }
        
        // Recebe a lista de conexões (Arestas) do Grafo de Ricci
        if(m.getAddress() == "/node/edges"){
            size_t id = (size_t)m.getArgAsInt(0);
            if(id < neurons.size()){
                neurons[id].neighborIDs.clear();
                for(size_t k=1; k<(size_t)m.getNumArgs(); k++){
                    neurons[id].neighborIDs.push_back(m.getArgAsInt(k));
                }
            }
        }

        // Recebe o Pulso do Oscillator.py (Batimento Cardíaco da IA)
        if(m.getAddress() == "/brain/glow"){
            brainGlow = ofLerp(brainGlow, m.getArgAsFloat(0), 0.1);
        }

        // Recebe o Nível de Erro (Loss) para mudar a cor da membrana
        if(m.getAddress() == "/brain/error"){
            // Se o erro for alto (> 0.5), a meta de cor vira Magenta, senão Azul Ciano
            targetColor = (m.getArgAsFloat(0) > 0.5) ? ofColor(255, 10, 150) : ofColor(0, 200, 255);
        }
    }
    
    // Transição suave de cor entre estados (Normal vs Erro)
    currentColor.lerp(targetColor, 0.05);    
}

//--------------------------------------------------------------
void ofApp::draw(){
     ofEnableDepthTest(); // Habilita profundidade 3D
    ofEnableBlendMode(OF_BLENDMODE_ADD); // Modo de brilho aditivo para luz intensa
    
    cam.begin();
    ofRotateYDeg(rotationY); // Rotação harmônica do cérebro e da grade

    // 1. DESENHO DA "BANDEJA" (GRID DE BASE NO PEDESTAL)
    ofPushMatrix();
        ofTranslate(0, -350, 0); // Posiciona a grade abaixo do cérebro
        ofRotateXDeg(90); // Deita a grade no plano horizontal
        ofSetColor(currentColor, 60); // Cor azulada com transparência suave
        ofDrawGridPlane(100, 20, false); 
    ofPopMatrix();

    // 2. DESENHO DAS ARESTAS (ESTÉTICA INSPIRADORA DE LINHAS DUPLAS)
    ofSetLineWidth(1.0);
    // Sincronização do pulso local do C++ com o batimento real do Python (brainGlow)
    float localPulse = (sin(ofGetElapsedTimef() * 3.0) * 0.35) + 0.65; 
    float finalPulse = localPulse * (brainGlow * 0.5 + 0.5);

    for(size_t i = 0; i < neurons.size(); i++){
        for(int nId : neurons[i].neighborIDs){
            // Verifica se o ID do vizinho é válido
            if(nId >= 0 && (size_t)nId < neurons.size()){
                float dist = glm::distance(neurons[i].pos, neurons[nId].pos);
                // Mapeia a transparência: conexões curtas brilham mais, longas somem
                float alpha = ofMap(dist, 0, 250, 180, 0, true);
                
                // PRIMEIRA CAMADA: Pulsação dinâmica (Fibra Ótica)
                ofSetColor(currentColor, alpha * finalPulse); 
                ofDrawLine(neurons[i].pos, neurons[nId].pos);

                // SEGUNDA CAMADA: Estrutura Sólida/Esmagada (O detalhe inspirador)
                ofSetColor(currentColor, alpha * 0.4); 
                ofDrawLine(neurons[i].pos, neurons[nId].pos);
            }
        }
    }

    // 3. DESENHO DOS NEURÔNIOS (PONTOS DE LUZ REATIVOS)
    for(auto &n : neurons){
        // Núcleo do Neurônio: Sólido e Intenso
        ofSetColor(currentColor, 255);
        ofDrawSphere(n.pos, 1.5);
        
        // Aura Glow: Reage diretamente ao batimento do oscillator.py
        ofSetColor(currentColor, 45 * brainGlow);
        ofDrawSphere(n.pos, 4.5 * brainGlow); 
    }

    // 4. TRONCO DE DADOS (CONEXÃO VERTICAL COM A GRADE)
    ofSetColor(currentColor, 40);
    for(int i=0; i<40; i++){
        // Linhas de "energia" que flutuam ao redor do eixo central
        float x = ofSignedNoise(i, ofGetElapsedTimef()*0.1) * 200;
        float z = ofSignedNoise(i+10, ofGetElapsedTimef()*0.1) * 200;
        ofDrawLine(x, -350, z, x, 350, z);
    }
  
    // 5. HUD - IDENTIFICAÇÃO DOS MÓDULOS NA TELA
    ofSetColor(255, 220);
    ofDrawBitmapString("BIO-SINAPTIC LINK: ACTIVE", 300, 100);
    ofDrawBitmapString("core/model.py", 300, 120);
    ofDrawBitmapString("core/ricci_engine.py", -450, -50);
    ofDrawBitmapString("OSC PULSE: " + ofToString(brainGlow), -450, 250);

    cam.end();
    ofDisableBlendMode();
    ofDisableDepthTest();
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
