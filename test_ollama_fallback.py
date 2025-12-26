from src.llm import LLMClient
import logging
import time

logging.basicConfig(level=logging.INFO)

def test_ollama_direct():
    print("Testing Direct Ollama Call...")
    client = LLMClient(provider="gemini") # Setup but we will call internal method
    
    # Manually invoke the fallback logic
    prompt = "System: You are a JSON generator. Return {\"status\": \"alive\"}.\n\nUser: Status check.\n\nReturn ONLY raw JSON."
    
    start = time.time()
    response = client._call_ollama(prompt, model="llama3.1:8b", json_mode=True)
    duration = time.time() - start
    
    print(f"Ollama Response ({duration:.2f}s):")
    print(response)
    
    if "alive" in response:
        print("✅ SUCCESS: Ollama is reachable and reasoning.")
    else:
        print("❌ FAILURE: Ollama response invalid or empty.")

if __name__ == "__main__":
    test_ollama_direct()
