#include "src/chat_engine.hpp"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Uso: ./aurora-chat <caminho_modelo_gguf>" << std::endl;
        return 1;
    }

    aurora::ChatEngine chat;
    chat.init(argv[1]);

    std::string input;
    while (true) {
        std::cout << "\n\033[1;36mVocê:\033[0m ";
        std::getline(std::cin, input);
        
        if (input == "sair" || input == "exit" || input == "quit") break;
        if (input.empty()) continue;

        chat.generate_response(input);
    }

    std::cout << "\033[1;31mSaindo do Aurora Chat... Até logo!\033[0m" << std::endl;
    return 0;
}
