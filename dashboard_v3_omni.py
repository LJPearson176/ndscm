"""
dashboard_v3_omni.py (Final Release)
------------------------------------
The Cockpit of the Universal Intelligence (250-Node Edition).
Real-time Neural ODE simulation with Auto-Detected Geopolitical Controls.
Optimized for high-density graph visualization.
"""

import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go
from torchdiffeq import odeint
from pyvis.network import Network
import json
import streamlit.components.v1 as components
import os

# Import Physics Engine
from src.dynamics.brainiac_ode import BrainiacODE

# Configuration
PAGE_CONFIG = {"page_title": "BRAINIAC OMNI // CIVILIZATION SIMULATOR", "layout": "wide"}
OMNI_GRAPH_PATH = "data/processed/causal_graphs/brainiac_omni.npy"
OMNI_META_PATH = "data/processed/causal_graphs/brainiac_omni_meta.json"

st.set_page_config(**PAGE_CONFIG)

# --- 1. System Initialization ---
@st.cache_resource
def load_system():
    if not os.path.exists(OMNI_GRAPH_PATH):
        st.error(f"Graph not found at {OMNI_GRAPH_PATH}. Run Fusion first.")
        return None, [], [], None

    adj_matrix = np.load(OMNI_GRAPH_PATH)
    
    with open(OMNI_META_PATH, 'r') as f:
        node_names = json.load(f)
        # Ensure it's a list
        if isinstance(node_names, dict):
            node_names = node_names.get("nodes", [])

    # Auto-Detect Control Nodes (Geopolitics)
    control_indices = [i for i, name in enumerate(node_names) if "GEO_" in name]
    
    # Initialize Physics
    model = BrainiacODE(len(node_names), control_indices, adj_matrix)
    model.eval()
    
    return model, node_names, control_indices, adj_matrix

model, node_names, CONTROL_INDICES, ADJ_MATRIX = load_system()

if model is None:
    st.stop()

# --- 2. The Sidebar (The Nuclear Keys) ---
st.sidebar.title("🎛️ GEOPOLITICAL INTERVENTION")
st.sidebar.markdown("---")

user_controls = {}
st.sidebar.subheader("Risk Factors (Z-Score)")

if not CONTROL_INDICES:
    st.sidebar.warning("No Geopolitical Nodes found in graph.")

for idx in CONTROL_INDICES:
    name = node_names[idx].replace("GEO_", "").replace("_", " ")
    # Range: -3.0 (Peace) to +5.0 (Total War)
    val = st.sidebar.slider(f"{name}", -3.0, 5.0, -0.5, 0.1)
    user_controls[idx] = val

st.sidebar.markdown("---")
st.sidebar.info(f"**Omni-Brain Status:**\n{len(node_names)} Active Nodes\n{len(CONTROL_INDICES)} Control Surfaces")

# --- 3. The Simulation Engine ---
def run_simulation(controls_dict, days=30):
    torch.manual_seed(42) # Consistent seed for comparison
    z0 = torch.randn(1, len(node_names)) * 0.1 # Quiet start
    
    # Apply User Interventions
    for idx, val in controls_dict.items():
        z0[:, idx] = val
        
    z_ctrl_values = z0[:, CONTROL_INDICES] if CONTROL_INDICES else torch.zeros(1, 1)
    
    # Integrate
    t_span = torch.linspace(0, days/365, 50)
    with torch.no_grad():
        traj = odeint(model, z0, t_span)
        
    # Get Gate Status
    panic_level = model.gate(z_ctrl_values).item() if CONTROL_INDICES else 0.0
    
    return traj, panic_level, t_span

# Run Simulations
traj_sim, panic_current, t_steps = run_simulation(user_controls)
traj_base, panic_base, _ = run_simulation({idx: -1.0 for idx in CONTROL_INDICES})

# --- 4. The Cockpit Display ---

st.title("🧠 BRAINIAC OMNI // CIVILIZATION SIMULATOR")

# Row A: Regime & Impact
col1, col2 = st.columns([1, 3])

with col1:
    st.markdown("### 🛡️ REGIME GATE")
    gauge_color = "green"
    if panic_current > 0.4: gauge_color = "orange"
    if panic_current > 0.8: gauge_color = "red"

    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = panic_current * 100,
        title = {'text': "System Panic (%)"},
        gauge = {'axis': {'range': [0, 100]}, 'bar': {'color': gauge_color}}
    ))
    fig_gauge.update_layout(height=300, margin=dict(t=50, b=20, l=20, r=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

with col2:
    st.markdown("### 📈 IMPACT FORECAST")
    sorted_nodes = sorted(node_names)
    # Default to NVDA if present, else first node
    default_idx = sorted_nodes.index("NVDA") if "NVDA" in sorted_nodes else 0
    target_node = st.selectbox("Select Asset to Monitor:", sorted_nodes, index=default_idx)
    target_idx = node_names.index(target_node)
    
    # Plot Data (Specific Node) - Use distinct variable names
    plot_sim = traj_sim[:, 0, target_idx].numpy()
    plot_base = traj_base[:, 0, target_idx].numpy()
    x_days = np.arange(len(plot_sim))
    
    divergence = np.mean(np.abs(plot_sim - plot_base))
    
    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(x=x_days, y=plot_base, name="Peace Baseline", line=dict(color='blue', dash='dash')))
    fig_line.add_trace(go.Scatter(x=x_days, y=plot_sim, name="Intervention Scenario", line=dict(color='red', width=3)))
    
    fig_line.update_layout(
        title=f"{target_node} Response (Divergence: {divergence:.2f}σ)",
        xaxis_title="Days from Now", yaxis_title="Deviation (Z-Score)",
        height=300, margin=dict(t=40, b=20, l=20, r=20)
    )
    st.plotly_chart(fig_line, use_container_width=True)

# Row B: Connectome & Forensics
st.markdown("---")
col_graph, col_legend = st.columns([3, 1])

with col_graph:
    st.markdown(f"### 🕸️ OMNI-CONNECTOME ({len(node_names)} Nodes)")
    
    # Calculate Impact (Z-Score Deviation)
    full_sim = traj_sim.detach().numpy()[:, 0, :]
    full_base = traj_base.detach().numpy()[:, 0, :]
    impact_scores = np.mean(np.abs(full_sim - full_base), axis=0)
    max_impact = np.max(impact_scores) if np.max(impact_scores) > 0 else 1.0
    normalized_impact = impact_scores / max_impact
    
    net = Network(height="600px", width="100%", bgcolor="#0e1117", font_color="#fafafa")
    
    SECTOR_COLORS = {
        "GEO": "#ff4b4b", "GIT": "#00cc96", "CRYPTO": "#ffa500", 
        "CORP": "#636efa", "BIO": "#ffff00", "MACRO": "#AB63FA", "OTHER": "#aaaaaa"
    }

    def get_base_color(name):
        if "BTC" in name or "ETH" in name: return SECTOR_COLORS["CRYPTO"]
        if "NVDA" in name or "MSFT" in name: return SECTOR_COLORS["CORP"]
        if "CORN" in name or "FERTILIZER" in name: return SECTOR_COLORS["BIO"]
        if "YIELD" in name or "FED" in name: return SECTOR_COLORS["MACRO"]
        for prefix, color in SECTOR_COLORS.items():
            if f"{prefix}_" in name: return color
        return SECTOR_COLORS["OTHER"]

    for i, name in enumerate(node_names):
        imp = float(normalized_impact[i])
        base_color = get_base_color(name)
        base_size = 8
        
        if imp > 0.10: # Higher threshold for visual noise reduction
            node_color = "#FF0055"
            node_size = float(base_size + (imp * 40))
            label_text = f"{name}\n(Δ {imp:.2f})"
            border_width = 3
        else:
            node_color = base_color
            node_size = base_size
            label_text = name
            border_width = 1

        net.add_node(i, label=label_text, color=node_color, title=f"Impact: {imp:.4f}", size=node_size, borderWidth=border_width)

    rows, cols = np.where(ADJ_MATRIX > 0.20)
    for r, c in zip(rows, cols):
        weight = float(ADJ_MATRIX[r, c])
        if normalized_impact[r] > 0.10 and normalized_impact[c] > 0.10:
            edge_color, width = "#FF0055", 3
        else:
            edge_color, width = "rgba(100, 100, 100, 0.3)", 1
        
        net.add_edge(int(r), int(c), value=weight, arrows='to', color=edge_color, width=width)

    net.force_atlas_2based(gravity=-100, central_gravity=0.005, spring_length=100, spring_strength=0.08, damping=0.4, overlap=0)
    
    try:
        path = "brainiac_omni.html"
        net.save_graph(path)
        with open(path, 'r', encoding='utf-8') as f:
            html_string = f.read()
        components.html(html_string, height=600)
    except Exception as e:
        st.error(f"Graph error: {e}")

with col_legend:
    st.markdown("### 🗺️ MAP KEY")
    st.info("""
    **Node Colors (Sectors):**
    - 🔵 **Corp** (Tech/Industrial)
    - 🟢 **Code** (Github/Dev)
    - 🟠 **Crypto** (DeFi)
    - 🟡 **Bio** (Food/Ag)
    - 🟣 **Macro** (Rates/Econ)
    - 🔴 **Geopol** (Conflict)
    """)
    
    st.markdown("### 💥 BLAST RADIUS")
    st.caption("Top Economic Impacts (Excluding Geopolitics):")
    
    # Get Top Impacted Nodes (Filter out GEO to see "The Bleed")
    # sorted indices descending
    all_sorted_indices = np.argsort(impact_scores)[::-1]
    
    count = 0
    for idx in all_sorted_indices:
        name = node_names[idx]
        if name.startswith("GEO_"):
            continue # Skip the Echo Chamber
            
        score = impact_scores[idx]
        if score > 0.01: # Filter tiny noise
            st.markdown(f"**{name}**")
            st.progress(min(float(score)/float(max_impact), 1.0))
            count += 1
            
        if count >= 10:
            break

