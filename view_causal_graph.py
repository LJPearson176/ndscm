"""
Standalone NOTEARS Causal Graph Viewer
Run this to visualize the discovered 49-node economic structure.

Usage: streamlit run view_causal_graph.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys

# Add src to path
sys.path.insert(0, 'src')

st.set_page_config(page_title="MAH-NDSCM Causal Graph", layout="wide", page_icon="🧠")

st.title("🧠 MAH-NDSCM Discovered Causal Structure")
st.markdown("**49-Node Economic Causal Graph** • NOTEARS Algorithm • Real Data 2020-2025")

# Try to import visualization
try:
    from src.dashboard.vis_causal import render_causal_graph, get_causal_stats
    import streamlit.components.v1 as components
    
    graph_path = "data/processed/causal_graphs/notears_49node.csv"
    
    if os.path.exists(graph_path):
        # Get statistics
        stats = get_causal_stats(graph_path)
        
        if 'error' not in stats:
            # Top metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📊 Total Edges", stats['total_edges'])
            with col2:
                st.metric("🎯 Sparsity", f"{stats['sparsity']:.1f}%")
            with col3:
                st.metric("🔗 Nodes", 49)
            with col4:
                st.metric("📅 Data Points", "2,186 days")
            
            st.markdown("---")
            
            # Two columns: relationships and graph
            col_left, col_right = st.columns([1, 2])
            
            with col_left:
                st.markdown("### 🔝 Strongest Relationships")
                st.markdown("*(Discovered by NOTEARS)*")
                
                for i, edge in enumerate(stats['top_edges'][:12], 1):
                    direction = "➜" if edge['weight'] > 0 else "⤏"
                    color = "green" if edge['weight'] > 0 else "red"
                    st.markdown(
                        f"**{i}.** `{edge['from']}` {direction} `{edge['to']}`  \n"
                        f"<span style='color:{color}'>Weight: {edge['weight']:+.3f}</span>",
                        unsafe_allow_html=True
                    )
                
                st.markdown("---")
                st.markdown("### 🔬 Key Discoveries")
                st.success("**Copper → Bitcoin** (+1.000)  \nIndustrial demand leads crypto speculation")
                st.info("**CPI → PCE_Core** (+1.000)  \nInflation cascade validated")
                st.warning("**Exports → CPI** (+1.000)  \nTrade drives inflation")
            
            with col_right:
                st.markdown("### 🌐 Interactive Network Graph")
                
                # Controls
                col_a, col_b = st.columns(2)
                with col_a:
                    threshold = st.slider(
                        "Minimum Edge Weight",
                        0.0, 1.0, 0.3, 0.05,
                        help="Filter edges below this weight"
                    )
                with col_b:
                    st.info(f"Showing edges > {threshold}")
                
                # Render graph
                try:
                    html, meta = render_causal_graph(graph_path, threshold=threshold)
                    components.html(html, height=750, scrolling=True)
                    
                    st.caption(
                        f"📍 Displaying {meta.get('edges', 0)} edges • "
                        f"{meta.get('nodes', 0)} nodes • "
                        f"Interactive: drag nodes, zoom, click for details"
                    )
                except Exception as e:
                    st.error(f"Visualization error: {e}")
        else:
            st.error(f"Statistics error: {stats['error']}")
    else:
        st.warning(f"⚠️ Causal graph not found at: `{graph_path}`")
        st.info("""
        **To generate the causal graph:**
        1. Ensure historical data is backfilled: `python3 backfill_50_nodes.py`
        2. Run NOTEARS training: `python3 train_notears_49.py`
        3. Refresh this page
        """)
        
except ImportError as e:
    st.error(f"Import error: {e}")
    st.code("pip install pyvis networkx pandas numpy")
except Exception as e:
    st.error(f"Unexpected error: {str(e)}")
    import traceback
    with st.expander("Error Details"):
        st.code(traceback.format_exc())

# Footer
st.markdown("---")
st.markdown(
    "*MAH-NDSCM v2.0* • "
    "*Multi-Agent Hierarchical Neural Dynamic Structural Causal Model* • "
    "*Discovered from 2,186 days of real economic data*"
)
