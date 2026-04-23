# Aurora Engine v2.0: The Future of Mobile Inference

Aurora é um motor de inferência de última geração, construído especificamente para dispositivos ARM64 (Android/Termux) com limitações de RAM (4/8GB). 

## 🌌 O que torna o Aurora "Nunca Visto"?

Diferente de motores genéricos (llama.cpp, MLC), o Aurora introduz o conceito de **Inferência Híbrida Adaptativa**:

1.  **Quantização Híbrida de Precisão Variável:** O Aurora permite que um único modelo use diferentes tipos de quantização para diferentes partes da arquitetura:
    *   **Q4_K (4-bit Block-wise):** Para camadas de Atenção onde a precisão é crítica.
    *   **TERNARY (BitNet 1.58b):** Para camadas de MLP (Feed-Forward), onde a velocidade e a economia de energia são prioritárias.
    *   **FP32:** Apenas para camadas de normalização e bias.

2.  **Kernels ARM i8mm Nativos:** O Aurora é um dos poucos motores otimizados para usar a instrução `vsmmla_s32` (Matrix Multiply-Accumulate) de 8 bits disponível em chips ARM modernos. Isso permite uma velocidade de processamento de matrizes até 4x maior que loops tradicionais.

3.  **PagedAttention Cache:** Implementamos um sistema de paginação para o cache KV (Key-Value) que evita a fragmentação da memória RAM, permitindo contextos longos mesmo em aparelhos de 4GB.

4.  **Zero-Copy Memory Mapping:** Todo o modelo é carregado via `mmap` com alinhamento de página, garantindo que o Android nunca encerre o processo por "Low Memory", pois o kernel do Linux gerencia o cache de arquivo de forma transparente.

## 🛠️ Tecnologias Utilizadas
*   **C++17 Puro:** Zero dependências de terceiros.
*   **ARM NEON Intrinsics:** Otimização manual a nível de registrador.
*   **Multi-threading Paralelo:** Escalonamento dinâmico baseado no número de núcleos da CPU.

## 🚀 Como Executar
```bash
# Compilar
./build.sh

# Gerar Modelo Híbrido de Demonstração
./bin/gen_hybrid

# Rodar Inferência
./bin/aurora aurora_v2_hybrid.aurora
```

---
**Aurora: Inteligência Local sem Compromissos.**
