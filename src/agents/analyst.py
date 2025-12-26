import pandas as pd
import os
import matplotlib.pyplot as plt

# Apply Python 3.14 compatibility patch BEFORE importing PandasAI
try:
    from src import pandasai_patch
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src import pandasai_patch

# Handle PandasAI Import (May fail on Python 3.14 due to Pydantic V1)
try:
    from pandasai import SmartDataframe
    from pandasai.llm import OpenAI, GoogleGemini
    import google.generativeai as genai
    import requests
    import time
    PANDASAI_AVAILABLE = True
except Exception as e:
    print(f"⚠️ PandasAI Import Failed: {e}")
    PANDASAI_AVAILABLE = False
    SmartDataframe = None
    OpenAI = None
    GoogleGemini = None

class RobustAnalystLLM(GoogleGemini):
    """
    Hybrid LLM that tries Cloud (Gemini) first, 
    then falls back to Local (Ollama) on 429/Quota limit.
    """
    def call(self, instruction: str, value: str, suffix: str = "") -> str:
        # 1. Try Gemini with Retries (managed by base class or below)
        try:
           # Manually implementing retry loop since base might not have it exposed easy
           for attempt in range(3):
               try:
                   return super().call(instruction, value, suffix)
               except Exception as e:
                   if "429" in str(e) or "quota" in str(e).lower():
                       time.sleep(2 ** attempt)
                       continue
                   raise e
        except Exception as e:
            print(f"⚠️ Gemini Analyst 429/Error: {e}. Switching to Ollama...")
            return self._call_ollama(instruction, value, suffix)

    def _call_ollama(self, instruction, value, suffix) -> str:
        # Reconstruct the prompt PandasAI sent
        prompt = str(instruction) + str(value) + str(suffix)
        # Add Python 3.8 compatibility instruction (PandasAI uses astor which doesn't support f-strings)
        prompt += "\n\nIMPORTANT: Generate Python 3.8 compatible code. Use .format() or string concatenation instead of f-strings. Avoid print statements with f-strings."
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": "llama3.1:8b",
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1}
        }
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            return resp.json().get("response", "")
        except Exception as e:
            print(f"❌ Ollama Fallback Failed: {e}")
            return ""

class AnalystAgent:
    def __init__(self, data_path="data/macro/macro_history.csv"):
        # Load Data
        try:
            self.df = pd.read_csv(data_path, index_col=0, parse_dates=True)
            print(f"✅ Analyst Agent loaded data from {data_path} (Shape: {self.df.shape})")
        except FileNotFoundError:
            print(f"❌ Data file {data_path} not found.")
            self.df = None
            return

        if not PANDASAI_AVAILABLE:
            print("⚠️ Analyst Agent running in Fallback Mode (PandasAI missing).")
            self.agent = None
            return

        # Configure LLM (Reuse your existing keys)
        llm = None
        if os.getenv("OPENAI_API_KEY"):
            llm = OpenAI(api_token=os.getenv("OPENAI_API_KEY"))
            print("🤖 Analyst Agent using OpenAI.")
        elif os.getenv("GEMINI_API_KEY"):
            # Use Hybrid Wrapper
            llm = RobustAnalystLLM(api_key=os.getenv("GEMINI_API_KEY"))
            # Force override internal client 
            llm.google_gemini = genai.GenerativeModel("models/gemini-2.0-flash-exp")
            print("🤖 Analyst Agent using HybridMinds (Gemini 2.0 -> Llama 3.1) [Resilient].")
        else:
            print("⚠️ No API Key found for Analyst Agent (OpenAI/Gemini).")
            pass

        # Initialize the Smart Dataframe
        if llm:
            os.makedirs("./exports/charts", exist_ok=True)
            self.agent = SmartDataframe(
                self.df, 
                config={
                    "llm": llm,
                    "save_charts": True,
                    "save_charts_path": "./exports/charts",
                    "conversational": False, 
                    "enable_cache": False
                }
            )
        else:
            self.agent = None

    def ask(self, query):
        """
        Input: "Compare the volatility of Bitcoin vs Gold in 2024"
        Output: Text Answer OR Path to Generated Plot Image
        """
        # Guard clause removed due to PandasAI __len__ bug
        # if self.agent is None:
        #    return "⚠️ Analyst Agent is not initialized."
            
        print(f"🤖 Analyst thinking: '{query}'...")
        try:
            response = self.agent.chat(query)
            
            # PandasAI returns a path to an image if it plotted something,
            # or a string/number if it calculated a stat.
            return response
        except Exception as e:
            return f"❌ Analyst Error: {e}"
    
    def get_summary_stats(self):
        """Quick health check of the data"""
        if self.df is not None:
            return self.df.describe()
        return "No Data Loaded."
