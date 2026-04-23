#ifndef AURORA_TOKENIZER_HPP
#define AURORA_TOKENIZER_HPP

#include <iostream>
#include <vector>
#include <string>
#include <map>
#include <fstream>
#include <algorithm>
#include "gguf.hpp"

namespace aurora {

    class Tokenizer {
    public:
        std::map<std::string, int> token_to_id;
        std::map<int, std::string> id_to_token;
        int unk_token_id = -1;
        int bos_token_id = -1;
        int eos_token_id = -1;

        // Load vocabulary directly from the GGUFModel instance
        bool load_from_model(const GGUFModel& model) {
            std::cout << "[TOKENIZER] Loading vocabulary from model..." << std::endl;
            
            if (model.vocab.empty()) {
                std::cerr << "[TOKENIZER] Error: Model vocabulary is empty!" << std::endl;
                return false;
            }

            for (size_t i = 0; i < model.vocab.size(); ++i) {
                std::string token = model.vocab[i];
                token_to_id[token] = i;
                id_to_token[i] = token;
            }
            
            // Try to find special tokens (simplified logic)
            if (token_to_id.count("<unk>")) unk_token_id = token_to_id["<unk>"];
            if (token_to_id.count("<s>")) bos_token_id = token_to_id["<s>"];
            if (token_to_id.count("</s>")) eos_token_id = token_to_id["</s>"];
            
            std::cout << "[TOKENIZER] Vocab size: " << token_to_id.size() << std::endl;
            return true;
        }

        // Simplified encoding: Splitting by space and looking up tokens
        // Real BPE requires merge rules which are not always simple to parse from GGUF KV without complex logic.
        // This is a fallback to allow basic interaction.
        std::vector<int> encode(const std::string& text, bool add_bos = true) {
            std::vector<int> tokens;
            if (add_bos && bos_token_id != -1) tokens.push_back(bos_token_id);

            std::string processed_text = text;
            
            // Check if model uses SentencePiece-style spaces (common in Llama)
            // The special character is " " (U+2581)
            std::string spiece_space = "\xe2\x96\x81"; 
            bool use_spiece = false;
            for (auto const& [key, val] : token_to_id) {
                if (key.find(spiece_space) != std::string::npos) {
                    use_spiece = true;
                    break;
                }
            }

            if (use_spiece) {
                // Prepend space and replace normal spaces with spiece spaces
                std::string replaced = spiece_space;
                for (char c : text) {
                    if (c == ' ') replaced += spiece_space;
                    else replaced += c;
                }
                processed_text = replaced;
            }

            size_t start = 0;
            while (start < processed_text.length()) {
                bool found = false;
                // Maximal Match: Try to find the longest token starting at 'start'
                // Most tokens are shorter than 32 characters
                size_t max_len = std::min((size_t)32, processed_text.length() - start);
                
                for (size_t len = max_len; len > 0; --len) {
                    std::string sub = processed_text.substr(start, len);
                    if (token_to_id.count(sub)) {
                        tokens.push_back(token_to_id[sub]);
                        start += len;
                        found = true;
                        break;
                    }
                }

                if (!found) {
                    // Fallback to single character or UNK
                    if (unk_token_id != -1) tokens.push_back(unk_token_id);
                    start++;
                }
            }

            return tokens;
        }

        std::string decode(int id) {
            if (id_to_token.count(id)) {
                std::string s = id_to_token[id];
                // Replace SPIECE underline with space if needed (simplified)
                if (s.rfind(" ", 0) == 0) { // Starts with SPIECE space
                     s.replace(0, 3, " "); // Replace hex e2 96 81 with space
                }
                return s;
            }
            return "";
        }
        
        std::string decode(const std::vector<int>& ids) {
            std::string text = "";
            for (int id : ids) {
                text += decode(id);
            }
            return text;
        }
    };
}

#endif

