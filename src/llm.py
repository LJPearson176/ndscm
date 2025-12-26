import os
import json
import logging
from typing import List, Dict, Any, Optional
import time
import requests
from collections import deque

# Mocking OpenAI for demo if dependency/key missing? 
# Ideally we assume 'openai' is installed and KEY is in env.
# But for robustness in this environment, I'll add a safety wrapper.

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import google.generativeai as genai
except ImportError:
    genai = None

logger = logging.getLogger(__name__)

class CircuitBreaker:
    """
    Smart circuit breaker to prevent wasteful Gemini API retries.
    Opens after N failures in a sliding window, forcing Ollama-only mode.
    """
    def __init__(self, failure_threshold=3, timeout_seconds=600, window_seconds=300):
        self.failure_threshold = failure_threshold  # 3 failures
        self.timeout_seconds = timeout_seconds      # 10 min cooldown
        self.window_seconds = window_seconds        # 5 min sliding window
        self.failures = deque()  # timestamps
        self.circuit_open_until = 0.0
    
    def record_failure(self):
        """Log a Gemini failure with timestamp"""
        now = time.time()
        self.failures.append(now)
        # Remove old failures outside window
        while self.failures and self.failures[0] < now - self.window_seconds:
            self.failures.popleft()
        
        # Open circuit if threshold exceeded
        if len(self.failures) >= self.failure_threshold:
            self.circuit_open_until = now + self.timeout_seconds
            logger.warning(f"🚨 Circuit Breaker OPEN. Ollama-only mode for {self.timeout_seconds/60:.1f} min.")
    
    def is_open(self) -> bool:
        """Check if circuit is open (Gemini blocked)"""
        if time.time() < self.circuit_open_until:
            return True
        # Reset if cooldown expired
        if self.circuit_open_until > 0:
            logger.info("✅ Circuit Breaker CLOSED. Retrying Gemini.")
            self.circuit_open_until = 0
            self.failures.clear()
        return False

class LLMClient:
    """
    Wrapper for LLM interactions (OpenAI & Gemini Compatible).
    Handles Prompt Engineering for Causal Extraction and Inquiry.
    """
    def __init__(self, api_key: str = None, provider: str = "auto", model: str = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
        self.provider = provider
        self.client = None
        
        # Auto-detect provider if not specified
        if self.provider == "auto":
            if self.api_key and self.api_key.startswith("AIza"): # Gemini keys start with AIza
                self.provider = "gemini"
            elif self.api_key and self.api_key.startswith("sk-"): # OpenAI starts with sk-
                self.provider = "openai"
                
        if self.provider == "openai" and OpenAI:
            self.model = model or "gpt-4o"
            self.client = OpenAI(api_key=self.api_key)
            logger.info(f"Initialized LLMClient with OpenAI ({self.model})")
            
        elif self.provider == "gemini" and genai:
            self.model = model or "gemini-2.0-flash-exp"
            genai.configure(api_key=self.api_key)
            self.client = genai.GenerativeModel(self.model)
            logger.info(f"Initialized LLMClient with Gemini ({self.model})")
            
        else:
            logger.warning("LLM Client not initialized. Missing dependencies or API Key.")
        
        # Initialize circuit breaker for Gemini
        self.circuit_breaker = CircuitBreaker()

    def _call_llm(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        """Helper to abstract provider differences"""
        if not self.client:
            raise ValueError("Client not initialized")
            
        if self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.0 if json_mode else 0.7,
                response_format={"type": "json_object"} if json_mode else None
            )
            return response.choices[0].message.content
            
        elif self.provider == "gemini":
            # Check circuit breaker first
            if self.circuit_breaker.is_open():
                logger.info("Circuit breaker open. Skipping Gemini, using Ollama directly.")
                full_prompt = f"System: {system_prompt}\n\nUser: {user_prompt}"
                if json_mode:
                    full_prompt += "\n\nReturn ONLY raw JSON."
                return self._call_ollama(full_prompt, json_mode=json_mode)
            
            # Gemini Python SDK structure
            full_prompt = f"System: {system_prompt}\n\nUser: {user_prompt}"
            if json_mode:
                full_prompt += "\n\nReturn ONLY raw JSON."
            
            # Robust Retry Logic (Manual Backoff)
            for attempt in range(5):
                try:
                    response = self.client.generate_content(
                        full_prompt,
                        generation_config=genai.types.GenerationConfig(
                            temperature=0.1 if json_mode else 0.7
                        )
                    )
                    return response.text
                except Exception as e:
                    if "429" in str(e) or "quota" in str(e).lower():
                        self.circuit_breaker.record_failure()
                        wait_time = (2 ** attempt) + 1 # 2, 3, 5, 9...
                        logger.warning(f"Gemini 429 Rate Limit. Retrying in {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        raise e
            
            logger.error("Gemini Retry exhausted. Switching to Local Ollama.")
            return self._call_ollama(full_prompt, json_mode=json_mode)

        return ""
    
    def _call_ollama(self, prompt: str, model: str = "llama3.1:8b", json_mode: bool = False) -> str:
        """
        Fallback to local Ollama instance (localhost:11434).
        """
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json" if json_mode else None,
            "options": {
                "temperature": 0.1 if json_mode else 0.7
            }
        }
        try:
            logger.info(f"Calling Local Ollama ({model})...")
            response = requests.post(url, json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")
        except Exception as e:
            logger.error(f"Ollama Fallback Failed: {e}")
            return ""

    def extract_causal_events(self, text: str, ontology: Dict[str, int]) -> List[Dict[str, Any]]:
        """
        Extracts structured CausalEvents from unstructured text.
        """
        if not self.client:
            return self._mock_extraction(text)
            
        nodes_list = ", ".join(ontology.keys())
        
        system_prompt = f"""
        You are an expert Causal Analyst. 
        Your task is to extract 'CausalEvents' from the provided news text.
        The known system nodes are: [{nodes_list}].
        If a cause or effect maps to a known node, use the exact node name.
        If it's a new external factor, create a descriptive name (e.g., 'Oil_Prices').
        
        IMPORTANT: Extract at least 5-10 distinct causal relationships. Look for:
        - Direct impacts (A causes B)
        - Indirect effects (A affects B which influences C)
        - Multiple interpretations of the same event
        - Both positive (Excitatory) and negative (Inhibitory) relationships
        
        Output JSON format:
        {{
            "events": [
                {{
                    "source_node": "string",
                    "target_node": "string",
                    "interaction_type": "Excitatory" | "Inhibitory",
                    "magnitude": float (0.0 to 1.0),
                    "description": "string"
                }}
            ]
        }}
        """
        
        try:
            content = self._call_llm(system_prompt, f"News Text:\n{text}", json_mode=True)
            
            if not content:
                raise ValueError("Empty response from LLM (Retry exhausted)")

            # Clean formatting
            if "```json" in content:
                content = content.replace("```json", "").replace("```", "")
            
            data = json.loads(content)
            return data.get("events", [])
        except Exception as e:
            logger.error(f"LLM Extraction Failed: {e}. Falling back to MOCK.")
            return self._mock_extraction(text)

    def generate_inquiry(self, node_name: str, context_trace: str = "") -> List[str]:
        """
        Generates search queries.
        """
        if not self.client:
            return [f"{node_name} supply chain news", f"{node_name} shortage update"]
            
        system_prompt = """
        You are an Epistemic Controller agent.
        Generate 3 distinct search queries to resolve uncertainty about a node.
        Return JSON Key 'queries': list of strings.
        """
        
        user_prompt = f"Unstable Node: '{node_name}'.\nContext: {context_trace}"
        
        try:
            content = self._call_llm(system_prompt, user_prompt, json_mode=True)
            if "```json" in content:
                 content = content.replace("```json", "").replace("```", "")
            data = json.loads(content)
            return data.get("queries", [])
        except Exception as e:
            logger.error(f"LLM Inquiry Failed: {e}")
            return [f"{node_name} complex dynamics"]

    def generate_hypothesis(self, event_desc: str, change_val: float, uncertainty: float) -> str:
        """
        Generates hypothesis.
        """
        if not self.client:
            return f"Heuristic Hypothesis: Change of {change_val:.2f} detected."
            
        system_prompt = """
        You are an Epistemic Journal. Write a 1-sentence hypothesis explaining the simulation outcome.
        Speculate on confounders if uncertainty is high.
        """
        
        user_prompt = f"""
        Event: {event_desc}
        Outcome: Target changed by {change_val:.4f}.
        Uncertainty: {uncertainty:.4f}.
        """
        
        try:
            return self._call_llm(system_prompt, user_prompt, json_mode=False).strip()
        except Exception as e:
            logger.error(f"LLM Hypothesis Failed: {e}")
            return "Hypothesis generation failed."

    def _mock_extraction(self, text: str) -> List[Dict[str, Any]]:
        # Fallback to key-word logic
        events = []
        lower_text = text.lower()
        if "strike" in lower_text or "shortage" in lower_text:
             events.append({
                "source_node": "External_Shock",
                "target_node": "Logistics_Throughput", 
                "interaction_type": "Inhibitory",
                "magnitude": 0.5,
                "description": "Mock extracted strike event."
            })
        return events
