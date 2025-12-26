import torch
import pandas as pd
import numpy as np
import networkx as nx
import argparse

def load_model_and_adj(model_path, num_nodes=10, dims=16):
    """
    Loads a trained N-DSCM model and extracts the learned Adjacency Matrix.
    """
    from src.dynamics import NeuralDSCM
    
    # Initialize Model Structure
    # Note: We need to match the architecture used in training (10 nodes for Macro, 50 for Deep)
    # Heuristic: Try to infer from path or assume Macro (10) for now
    model = NeuralDSCM(latent_dim=dims, num_heads=1) # Assuming standard head=1 for now
    
    try:
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"✅ Model loaded from {model_path}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return None

    # Extract Adjacency
    # In NeuralDSCM, adjacency is often computed dynamically. 
    # If we used the 'Soft Adjacency' parameter parameterization (G_t), we might not have a static matrix.
    # However, earlier phases (Structural Causal) often save a 'frozen' adjacency or we can probe it.
    
    # Let's inspect the model. 
    # If 'attention' module has 'query' and 'key', we can compute the AVERAGE adjacency over a dummy input.
    
    return model

def extract_rules(model, node_names, threshold=0.01):
    """
    Probes the model to generate IF-THEN rules based on Attention Weights.
    Returns: DataFrame of Rules (Source, Target, Weight)
    """
    dummy_z = torch.randn(100, 1, len(node_names), model.latent_dim).to(next(model.parameters()).device)
    
    # Forward Pass through Attention
    # We call the attention layer directly
    # NeuralDSCM uses self.causal_transformer (MultiHeadCausalAttention)
    with torch.no_grad():
        _, adj_matrix = model.causal_transformer(dummy_z)
        # adj_matrix shape: [Batch, Time, Heads, Nodes, Nodes]
        # We average over Batch, Time, Heads
        if adj_matrix.dim() == 5:
             # [Batch, Time, Heads, Nodes, Nodes]
             avg_adj = adj_matrix.mean(dim=(0, 1, 2))
        elif adj_matrix.dim() == 4:
             # [Batch, Heads, Nodes, Nodes]
             avg_adj = adj_matrix.mean(dim=(0, 1))
        else:
             # Fallback
             avg_adj = adj_matrix.mean(dim=0)
             if avg_adj.dim() > 2:
                  avg_adj = avg_adj.mean(dim=0)
        
    print(f"📊 Extracted Adjacency Matrix: {avg_adj.shape}")
    
    # Decode into Rules
    rules = []
    matrix = avg_adj.cpu().numpy()
    
    for i, target in enumerate(node_names):
        # Parents for Target i
        row = matrix[i]
        for j, source in enumerate(node_names):
            weight = row[j]
            if weight > threshold:
                rules.append({"Source": source, "Target": target, "Weight": weight})
                
    if not rules:
        print("⚠️ No rules found above threshold. Returning empty DataFrame.")
        return pd.DataFrame(columns=["Source", "Target", "Weight"])
        
    df_rules = pd.DataFrame(rules).sort_values("Weight", ascending=False)
    return df_rules

def visualize_logic_graph(df_rules):
    """
    Generates a DOT graph from the rules.
    """
    try:
        from graphviz import Digraph
        dot = Digraph(comment='Causal Logic')
        dot.attr(rankdir='LR')
        
        for _, row in df_rules.iterrows():
            # Scale penwidth by weight
            w = row['Weight']
            dot.edge(row['Source'], row['Target'], label=f"{w:.2f}", penwidth=str(1 + w*5), color='#0066cc')
            
        return dot
    except ImportError:
        print("⚠️ Graphviz not installed. Skipping DOT generation.")
        return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="model_semantic.pth", help="Path to learned weights")
    args = parser.parse_args()
    
    print("🔍 Decoding Causal Logic...")
    
    # Map Node Indices to Names (Macro Schema - 10 Nodes)
    nodes = ["Shipping", "Gas", "CPI", "Fed_Funds", "Yield_10Y", "VIX", "Housing", "Unemployment", "Tech_Supply", "News"]
    
    # Load
    # We need to ensure dims match the saved model (Semantic = 16)
    model = load_model_and_adj(args.model, num_nodes=len(nodes), dims=16)
    if not model: return

    # Extract
    # Extract
    df = extract_rules(model, nodes, threshold=0.05) # Lower threshold for Mean Field detection
    
    print("\n📜 Top Causal Rules (Learned Physics):")
    print(df.head(20))
    
    # Save
    df.to_csv("causal_rules.csv", index=False)
    
    # Visualize
    dot = visualize_logic_graph(df)
    if dot:
        dot.render("causal_logic_graph", format="png")
        print("🎨 Saved Graph to causal_logic_graph.png")

if __name__ == "__main__":
    main()
