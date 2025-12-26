
import re
import collections

class SemanticRefiner:
    def __init__(self, model_name="en_core_web_sm"):
        print(f"🔧 Initializing Semantic Refiner with {model_name}...")
        self.nlp = None
        try:
            import spacy
            try:
                self.nlp = spacy.load(model_name)
                print("✅ Spacy Model Loaded successfully.")
            except OSError:
                print(f"⚠️ Spacy model '{model_name}' not found. Downloading...")
                from spacy.cli import download
                download(model_name)
                self.nlp = spacy.load(model_name)
                print("✅ Spacy Model Downloaded & Loaded.")
        except ImportError:
            print("⚠️ Spacy not installed. Using Regex Heuristic fallback.")
        except Exception as e:
            print(f"⚠️ Spacy init failed: {e}. Using Regex Heuristic fallback.")

        self.contagion_words = {
            "insolvency": 2.5,
            "liquidity": 2.0,
            "panic": 2.0,
            "halt": 1.5,
            "freeze": 1.5,
            "default": 2.5,
            "crash": 2.0,
            "contagion": 3.0,
            "bailout": 1.5,
            "crisis": 2.0,
            "collapse": 2.0
        }

    def process_spacy(self, text):
        """Advanced NLP using Spacy"""
        if not self.nlp:
            return None
            
        doc = self.nlp(text)
        entities = collections.defaultdict(list)
        triplets = []
        
        # NER
        for ent in doc.ents:
            entities[ent.label_].append(ent.text)
            
        # Dependency Parsing for Triplets (SVO)
        for token in doc:
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                subj = [w.text for w in token.lefts if w.dep_ in ("nsubj", "nsubjpass")]
                obj = [w.text for w in token.rights if w.dep_ in ("dobj", "pobj")]
                if subj and obj:
                    triplets.append((subj[0], token.text, obj[0]))
                    
        return entities, triplets

    def process(self, text):
        """
        Full semantic refinement pipeline (Hybrid Mode).
        Returns a dict with entities, triplets, and multiplier.
        """
        entities = collections.defaultdict(list)
        triplets = []
        
        # 1. Try Spacy First
        if self.nlp:
            try:
                spacy_res = self.process_spacy(text)
                if spacy_res:
                    entities_spacy, triplets_spacy = spacy_res
                    # Convert DefaultDict to Dict for merging if needed, mostly just use Spacy
                    entities = entities_spacy
                    triplets = triplets_spacy
            except Exception as e:
                print(f"⚠️ Spacy processing error: {e}. Falling back to Regex.")
                self.nlp = None # Disable for this call to trigger fallback

        # 2. Fallback to Regex if Spacy failed or produced nothing (optional logic, usually fallback is for crash)
        if not self.nlp or (not entities and not triplets):
             # Regex Logic from previous version
             pass
             # (Self-correction: I should keep the regex logic as the 'else' block or merged logic)
             
        # Re-implementing Regex fallback for robust diff replacement
        if not entities and not triplets:
            # NER Iteration (Regex)
            sentences = re.split(r'[.!?]+', text)
            for sent in sentences:
                words = sent.strip().split()
                for i, word in enumerate(words):
                    clean_word = re.sub(r'[^\w]', '', word)
                    if not clean_word: continue
                    if word[0].isupper():
                        is_start = (i == 0)
                        if not is_start or (len(words) > 1 and words[1][0].isupper()):
                             entities['ORG_OR_GPE'].append(clean_word)
            
            # Triplets Iteration (Regex)
            for sent in sentences:
                match = re.search(r'(\w+)\s+(causes|triggers|tumbles|surges|drops|hikes|cuts|raises)\s+(\w+)', sent, re.IGNORECASE)
                if match:
                    triplets.append((match.group(1), match.group(2), match.group(3)))

        # 3. Contagion Multiplier (Always runs)
        multiplier = 1.0
        text_lower = text.lower()
        found_contagion = []
        for word, weight in self.contagion_words.items():
            if word in text_lower:
                if weight > multiplier:
                    multiplier = weight
                found_contagion.append(word)
                
        return {
            "entities": dict(entities),
            "triplets": triplets,
            "contagion_multiplier": multiplier,
            "contagion_words_found": found_contagion
        }

if __name__ == "__main__":
    # Quick Test
    refiner = SemanticRefiner()
    sample = "The Federal Reserve raised interest rates to combat inflation. Markets panic over liquidity freeze."
    result = refiner.process(sample)
    print("Sample:", sample)
    print("Refined:", result)
