import google.generativeai as genai
import os

API_KEY = "AIzaSyCuSCXQ354G8SHXp0o16kgwbILPcCm-Z7Y"
genai.configure(api_key=API_KEY)

print("Listing available models...")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"- {m.name}")
except Exception as e:
    print(f"Error listing models: {e}")
