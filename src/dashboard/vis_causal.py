"""
Causal Graph Visualization Bridge
Renders the discovered 49-node NOTEARS structure.
"""

import pandas as pd
import networkx as nx
from pyvis.network import Network
import streamlit as st
import os

def render_causal_graph(csv_path="data/processed/causal_graphs/notears_49node.csv",
                       threshold=0.3):
    """
    Visualizes the 49-Node Causal Structure discovered by NOTEARS.
    
    Args:
        csv_path: Path to adjacency matrix CSV
        threshold: Minimum edge weight to display (default 0.3)
    
    Returns:
        HTML string for rendering
    """
    try:
        # Load the Adjacency Matrix
        df = pd.read_csv(csv_path, index_col=0)
        
        # Initialize Graph with dark theme
        net = Network(
            height="800px",
            width="100%",
            bgcolor="#1a1a1a",
            font_color="white",
            directed=True
        )
        
        # Physics layout for better auto-arrangement
        net.force_atlas_2based(
            gravity=-50,
            central_gravity=0.01,
            spring_length=100,
            spring_strength=0.08
        )
        
        # Color schemes for economic categories
        node_colors = {
            'CPI': '#ff6b6b',      # Inflation - Red
            'PCE': '#ff6b6b',
            'Wages': '#ff6b6b',
            'PPI': '#ff6b6b',
            'Oil': '#ffa500',      # Energy - Orange
            'Gas': '#ffa500',
            'Nat_Gas': '#ffa500',
            'Fed_Funds': '#4ecdc4', # Finance - Cyan
            'Yield': '#4ecdc4',
            'M2': '#4ecdc4',
            'DXY': '#4ecdc4',
            'Bitcoin': '#f1c40f',   # Crypto - Gold
            'VIX': '#e74c3c',       # Risk - Bright Red
            'Unemployment': '#95e1d3', # Labor - Mint
            'EUR': '#9b59b6',       # FX - Purple
            'Copper': '#d4af37',    # Commodities - Gold
        }
        
        def get_node_color(name):
            """Assign color based on node name."""
            for key, color in node_colors.items():
                if key in name:
                    return color
            return '#6c757d'  # Default gray
        
        # Track added nodes
        added_nodes = set()
        edge_count = 0
        
        # Add Nodes & Edges
        for source in df.index:
            for target in df.columns:
                weight = df.loc[source, target]
                
                if abs(weight) > threshold and source != target:
                    edge_count += 1
                    
                    # Edge color: Green = Positive, Red = Negative
                    edge_color = "#00ff00" if weight > 0 else "#ff0000"
                    
                    # Add Nodes (if not exists)
                    if source not in added_nodes:
                        net.add_node(
                            source,
                            label=source,
                            title=f"{source}\nOutgoing edges: {(abs(df.loc[source]) > threshold).sum()}",
                            color=get_node_color(source),
                            size=20
                        )
                        added_nodes.add(source)
                    
                    if target not in added_nodes:
                        net.add_node(
                            target,
                            label=target,
                            title=f"{target}\nIncoming edges: {(abs(df[target]) > threshold).sum()}",
                            color=get_node_color(target),
                            size=20
                        )
                        added_nodes.add(target)
                    
                    # Add Edge
                    net.add_edge(
                        source,
                        target,
                        value=float(abs(weight) * 2),  # Scale for visibility
                        color=edge_color,
                        title=f"{source} → {target}\nWeight: {weight:.3f}",
                        arrows='to'
                    )
        
        # Add legend info
        net.set_options("""
        {
          "nodes": {
            "font": {
              "size": 14,
              "color": "white"
            },
            "borderWidth": 2,
            "borderWidthSelected": 4
          },
          "edges": {
            "arrows": {
              "to": {
                "enabled": true,
                "scaleFactor": 0.5
              }
            },
            "smooth": {
              "type": "cubicBezier",
              "forceDirection": "horizontal"
            }
          },
          "physics": {
            "forceAtlas2Based": {
              "gravitationalConstant": -50,
              "centralGravity": 0.01,
              "springLength": 100,
              "springConstant": 0.08
            },
            "maxVelocity": 50,
            "solver": "forceAtlas2Based"
          }
        }
        """)
        
        # Save and Read
        output_path = "temp_causal_graph.html"
        net.save_graph(output_path)
        
        with open(output_path, 'r', encoding='utf-8') as f:
            html = f.read()
        
        # Clean up
        if os.path.exists(output_path):
            os.remove(output_path)
        
        return html, {
            'nodes': len(added_nodes),
            'edges': edge_count,
            'threshold': threshold
        }
            
    except Exception as e:
        return f"<div style='color:red'>Error loading graph: {str(e)}</div>", {}


def get_causal_stats(csv_path="data/processed/causal_graphs/notears_49node.csv"):
    """Get statistics about the causal graph."""
    try:
        df = pd.read_csv(csv_path, index_col=0)
        
        # Find strongest relationships
        threshold = 0.3
        edges = []
        
        for source in df.index:
            for target in df.columns:
                weight = df.loc[source, target]
                if abs(weight) > threshold and source != target:
                    edges.append({
                        'from': str(source),
                        'to': str(target),
                        'weight': float(weight),
                        'abs_weight': float(abs(weight))
                    })
        
        # Sort by absolute weight
        edges.sort(key=lambda x: x['abs_weight'], reverse=True)
        
        return {
            'total_edges': len(edges),
            'sparsity': 100 * (1 - len(edges) / (len(df) ** 2)),
            'top_edges': edges[:15]
        }
    except Exception as e:
        return {'error': str(e)}


# Streamlit component
def render_causal_dashboard():
    """Streamlit component for causal graph visualization."""
    st.title("🧠 MAH-NDSCM Causal Discovery")
    st.markdown("**49-Node Economic Causal Graph** (NOTEARS, Real Data 2020-2025)")
    
    # Get stats
    stats = get_causal_stats()
    
    if 'error' not in stats:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Edges", stats['total_edges'])
        with col2:
            st.metric("Sparsity", f"{stats['sparsity']:.1f}%")
        with col3:
            st.metric("Nodes", 49)
        
        # Top relationships
        st.markdown("### 🔝 Strongest Causal Relationships")
        for i, edge in enumerate(stats['top_edges'][:10], 1):
            direction = "+→" if edge['weight'] > 0 else "-→"
            st.text(f"{i:2d}. {edge['from']:20s} {direction} {edge['to']:20s} ({edge['weight']:+.3f})")
        
        # Visualization
        st.markdown("### 🌐 Interactive Network Graph")
        threshold = st.slider("Edge Weight Threshold", 0.0, 1.0, 0.3, 0.05)
        
        html, meta = render_causal_graph(threshold=threshold)
        st.components.v1.html(html, height=850, scrolling=True)
        
        st.caption(f"Showing {meta.get('edges', 0)} edges from {meta.get('nodes', 0)} nodes")
    else:
        st.error(f"Error loading causal graph: {stats['error']}")


if __name__ == "__main__":
    render_causal_dashboard()
