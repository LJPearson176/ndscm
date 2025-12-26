import numpy as np
from sentence_transformers import SentenceTransformer

class SemanticEncoder:
    """
    Encodes text into dense causal vectors using SBERT.
    """
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        print(f"🧠 Loading SBERT model: {model_name}...")
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as e:
            print(f"⚠️ Failed to load SBERT: {e}")
            self.model = None

    def encode(self, text):
        """
        Returns np.array (dim=384 for MiniLM).
        Accepts str or list of str.
        """
        if self.model is None:
            return np.zeros(384) # Fallback
            
        return self.model.encode(text)

    def get_embedding_dim(self):
        if self.model:
            return self.model.get_sentence_embedding_dimension()
        return 384
