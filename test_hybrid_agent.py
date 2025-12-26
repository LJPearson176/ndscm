from src.agents.analyst import AnalystAgent
import os
import logging

logging.basicConfig(level=logging.INFO)

def test_hybrid_agent():
    print("Testing Hybrid Analyst Fallback...")
    
    # 1. Initialize Agent
    agent = AnalystAgent()
    if agent.df is None:
        print("Skipping - Data not loaded.")
        return

    # 2. Poison the Gemini Client to force failure
    # We monkey-patch the 'call' to raise 429 immediately
    import google.generativeai as genai
    
    print("💉 Injecting Poison into Global Gemini Client...")
    original_generate = genai.GenerativeModel.generate_content

    def poisoned_generate(*args, **kwargs):
        raise Exception("429 ResourceExhausted: Quota exceeded (SIMULATED)")
    
    # Patch the class method used by GoogleGemini
    genai.GenerativeModel.generate_content = poisoned_generate

    try:
        # 3. Ask a question
        print("\nAsking: 'What is the sum of CPI?'...")
        response = agent.ask("What is the sum of CPI?")
        
        print(f"\nResponse: {response}")
        
        if "Analyst Error" in str(response):
             if "429" in str(response):
                  print("❌ FAILURE: Agent reported 429 Error (did not catch it).")
             else:
                  print(f"❌ FAILURE: Agent crashed with: {response}")
        elif response:
            print("✅ SUCCESS: Agent provided an answer (likely via Ollama).")
            
    finally:
        # Restore just in case
        genai.GenerativeModel.generate_content = original_generate

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Ensure data path exists relative to execution
    os.chdir(current_dir)
    test_hybrid_agent()
