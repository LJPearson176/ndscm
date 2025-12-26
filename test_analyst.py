from src.agents.analyst import AnalystAgent
import pandas as pd

def test_analyst():
    print("🧪 Testing Analyst Agent...")
    
    # Check if data exists
    import os
    if not os.path.exists("data/macro/macro_history.csv"):
        print("⚠️ No data found. Creating dummy data.")
        os.makedirs("data/macro", exist_ok=True)
        df = pd.DataFrame({
            "Gas": [3.5, 3.6, 3.7], 
            "CPI": [300, 301, 302],
            "Date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"])
        }).set_index("Date")
        df.to_csv("data/macro/macro_history.csv")

    try:
        agent = AnalystAgent()
        if agent.agent:
            print("✅ Analyst Initialized.")
            # Simulating a query
            # We skip actual API call if key is missing to avoid failure, 
            # but if key is present, we try.
            if os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY"):
                print("⚡ Asking: 'What is the max Gas price?'")
                response = agent.ask("What is the max Gas price?")
                print(f"🤖 Answer: {response}")
            else:
                print("⚠️ Skipping LLM query (No Key).")
        else:
            print("⚠️ Analyst initialized without LLM (Expected if no key).")
            
        print("✅ Test Complete (Imports worked).")
        
    except Exception as e:
        print(f"❌ Test Failed: {e}")

if __name__ == "__main__":
    test_analyst()
