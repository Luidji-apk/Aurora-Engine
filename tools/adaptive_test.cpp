#include "adaptive.hpp"
#include <iostream>

int main() {
    aurora::AdaptiveEngine engine;
    
    // Step 1: Inspecionar o hardware em tempo real
    engine.inspect();
    
    // Step 2: Se adaptar dinamicamente
    engine.adapt_kernels();
    
    std::cout << "\nStatus: Aurora v2 operando em modo adaptativo." << std::endl;
    return 0;
}
