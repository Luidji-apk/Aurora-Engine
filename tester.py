import subprocess
import time
import sys

def test_model(model_path, prompt):
    print(f"\n--- Testando Modelo: {model_path} ---")
    process = subprocess.Popen(
        ['./aurora-chat', model_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    # Espera o motor iniciar
    output = ""
    start_time = time.time()
    while "Status: Aurora Chat Online" not in output:
        line = process.stdout.readline()
        output += line
        if time.time() - start_time > 30:
            print("Tempo esgotado ao iniciar o motor.")
            process.terminate()
            return
    
    print("Motor iniciado. Enviando prompt...")
    process.stdin.write(prompt + "\n")
    process.stdin.flush()

    # Captura a resposta
    response = ""
    start_time = time.time()
    try:
        while True:
            line = process.stdout.readline()
            if not line: break
            if "Você:" in line and response: # Detecta o próximo prompt do usuário
                break
            if "Aurora:" not in line and "Você:" not in line and line.strip():
                print(line.strip())
                response += line
            if time.time() - start_time > 60: # 1 minuto de limite
                break
    except Exception as e:
        print(f"Erro: {e}")

    process.stdin.write("sair\n")
    process.stdin.flush()
    process.terminate()
    print("--- Teste Finalizado ---\n")

if __name__ == "__main__":
    model = sys.argv[1]
    prompt = "Um tijolo pesa um quilo mais meio tijolo. Quanto pesa um tijolo? Responda apenas o resultado e a explicação curta."
    test_model(model, prompt)
