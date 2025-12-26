import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
from src.nlp.embeddings import SemanticEncoder

class SemanticMacroDataset(Dataset):
    """
    Advanced Adapter for Macro-Economic Data with Semantic Vectors.
    
    Structure:
    - Nodes: [Shipping_Cost, Gas_Price, CPI, News_Tone]
    - Semantic Node: Node 3 (News) uses SBERT embeddings.
    - Physical Nodes: Nodes 0-2 use Scalar Values mapped to vector.
    
    Output Shape: [Time, Nodes, Embedded_Dim=16]
    """
    def __init__(self, csv_file="data/macro/macro_history.csv", window_size=30, predict_horizon=7, embedding_dim=16):
        self.window_size = window_size
        self.full_seq_len = window_size + predict_horizon
        self.embedding_dim = embedding_dim
        
        # Load Data
        try:
            df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
        except FileNotFoundError:
            print(f"⚠️  File {csv_file} not found. Returning empty dataset.")
            self.data_tensor = torch.empty(0)
            return

        # 1. Scalar Normalization
        # Auto-detect all columns except 'News_Headline' and 'Contagion_Score'
        all_cols = df.columns.tolist()
        exclude_cols = ["News_Headline", "Contagion_Score"]
        scalar_cols = [c for c in all_cols if c not in exclude_cols]
            
        print(f"📊 Detected {len(scalar_cols)} Scalar Nodes.")
        self.node_names = scalar_cols
        self.df = df
        
        # Extract Contagion Score (Default 1.0)
        if "Contagion_Score" in df.columns:
            contagion_mult = df["Contagion_Score"].values.reshape(-1, 1) # [Time, 1]
            print("🚀 Contagion Score Found. Applying multiplier.")
        else:
            contagion_mult = np.ones((len(df), 1))
        
        scaler = StandardScaler()
        scaled_scalars = scaler.fit_transform(df[scalar_cols].values)
        
        # 2. Semantic Embedding
        print("🧠 Vectorizing Headlines (this may take a moment)...")
        self.encoder = SemanticEncoder()
        headlines = df.get("News_Headline", pd.Series([""] * len(df))).fillna("").tolist()
        
        # SBERT returns [N, 384]
        raw_embeddings = self.encoder.encode(headlines)
        
        # APPLY CONTAGION MULTIPLIER to Semantic Vector
        # We amplify the vector magnitude to represent "High Impact News"
        raw_embeddings = raw_embeddings * contagion_mult
        
        # 3. Projection to Target Dim (384 -> 16)
        from sklearn.decomposition import PCA
        pca = PCA(n_components=embedding_dim)
        if raw_embeddings.shape[0] > embedding_dim:
             news_vectors = pca.fit_transform(raw_embeddings)
        else:
             news_vectors = raw_embeddings[:, :embedding_dim]
            
        # 4. Construct Node States
        num_samples = len(df)
        num_nodes = len(scalar_cols) 
        
        # Identify News Node Index (Assume Last?)
        # In ingest_25, News_Tone is appended last. 
        # So typically scalar_cols[-1] == 'News_Tone'
        news_idx = -1
        if "News_Tone" in scalar_cols:
            news_idx = scalar_cols.index("News_Tone")
        
        # Initialize zero tensor
        node_states = np.zeros((num_samples, num_nodes, embedding_dim), dtype=np.float32)
        
        for t in range(num_samples):
            # Fill Scalars
            for n in range(num_nodes):
                node_states[t, n, 0] = scaled_scalars[t, n]
                
            # Embed Semantic Vector into News Node
            if news_idx != -1:
                # Slot 0 is Tone (already set), Slots 1..15 = Vector
                node_states[t, news_idx, 1:] = news_vectors[t, :embedding_dim-1]
            
        self.raw_data = torch.FloatTensor(node_states)
        
        # Create Windows
        self.samples = []
        total_len = len(self.raw_data)
        
        for i in range(total_len - self.full_seq_len + 1):
            # [Seq_Len, Nodes, Dim]
            window = self.raw_data[i : i + self.full_seq_len]
            self.samples.append(window)
            
        if not self.samples:
            print("⚠️  Not enough data for windowing.")
            self.data_tensor = torch.empty(0)
        else:
            self.data_tensor = torch.stack(self.samples)
            print(f"✅ SemanticMacroDataset Loaded. Shape: {self.data_tensor.shape}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.data_tensor[idx]
