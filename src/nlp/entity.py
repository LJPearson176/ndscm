from sentence_transformers import CrossEncoder

class EntityLinker:
    """
    Zero-Shot Entity Linking using Cross-Encoders.
    Measures semantic similarity between a candidate text and a schema node.
    """
    def __init__(self, model_name='cross-encoder/ms-marco-MiniLM-L-6-v2'):
        print(f"🔗 Loading Cross-Encoder: {model_name}...")
        try:
            from sentence_transformers import CrossEncoder
            import torch
            
            # Force CPU on Apple Silicon to avoid MPS float64 errors
            device = 'cpu' if torch.backends.mps.is_available() else None
            
            self.model = CrossEncoder(model_name, device=device)
            
            # Force float32 precision for Apple Silicon compatibility
            if hasattr(self.model, 'model'):
                self.model.model = self.model.model.float()
            
            print(f"✅ Cross-Encoder loaded successfully on {device or 'auto'}")
        except Exception as e:
            print(f"⚠️ Failed to load Cross-Encoder: {e}")
            print(f"   Continuing without re-ranking capability")
            self.model = None

    def link_entity(self, text, candidates):
        """
        Returns (best_match_candidate, score).
        Input: 
            text: "Port of LA"
            candidates: ["Node: Logistics", "Node: Finance", ...]
        """
        if not candidates:
             return "Unknown", 0.0

        # Create pairs: (text, candidate)
        pairs = [(text, cand) for cand in candidates]

        # Predict scores
        scores = self.model.predict(pairs)
        
        # Find max
        best_idx = scores.argmax()
        return candidates[best_idx], float(scores[best_idx])
