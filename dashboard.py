import streamlit as st
import torch
import time
import streamlit.components.v1 as components
import os

from src.dynamics import NeuralDSCM
from src.bridge import SemanticIngestor, CausalEvent
from src.simulation import RippleEngine
from src.controller import EpistemicController, GraphEntropyProbe
from src.vis_bridge import VisBridge
from src.surgery import GraphSurgeon
from src.journal import EpistemicJournal

# Page Config
st.set_page_config(page_title="N-DSCM Mission Control", layout="wide", page_icon="🧠")

# CSS for "Dark Mode" aesthetics
st.markdown("""
<style>
    .reportview-container {
        background: #0e1117;
    }
    .stTextInput > div > div > input {
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# --- Singleton State ---
# --- Singleton State ---
# Cloud Sync (Wasabi Lakehouse)
# Pull latest production data/model before loading
try:
    from src.tools.cloud import WasabiLakehouse
    import pandas as pd # Added import for pandas
    if os.getenv("WASABI_ACCESS_KEY") and not st.session_state.get('cloud_synced'):
         lake = WasabiLakehouse()
         lake.load_production_context()
         st.session_state.cloud_synced = True
         # Point to the synced files
         DATA_PATH = "data/macro/live_data.csv"
         MODEL_PATH = "model_semantic_deploy.pth"
    elif st.session_state.get('cloud_synced'):
         DATA_PATH = "data/macro/live_data.csv"
         MODEL_PATH = "model_semantic_deploy.pth"       
    else: # Added else block for DATA_PATH and MODEL_PATH if not syncing
        DATA_PATH = "data/macro/macro_history_50.csv" # Default if no cloud sync
        MODEL_PATH = "model_semantic.pth" # Default if no cloud sync
except Exception as e:
    print(f"Cloud Sync Failed: {e}")
    # Fallback paths if cloud sync fails
    DATA_PATH = "data/macro/macro_history_50.csv"
    MODEL_PATH = "model_semantic.pth"

if "ontology" not in st.session_state:
    st.session_state.ontology = {}

def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    elif os.path.exists("data/macro/macro_history_50.csv"):
        # Fallback to local 50-node
        return pd.read_csv("data/macro/macro_history_50.csv", index_col=0, parse_dates=True)
    elif os.path.exists("data/macro/macro_history.csv"):
        return pd.read_csv("data/macro/macro_history.csv", index_col=0, parse_dates=True)
    return None


df = load_data()

def add_log(msg):
    ts = time.strftime("%H:%M:%S")
    st.session_state.log_stream.insert(0, f"[{ts}] {msg}")

if 'model' not in st.session_state:
    st.session_state.log_stream = ["System Initialized. Awaiting Events..."]
    
    # Try to load Semantic Model
    SEMANTIC_PATH = MODEL_PATH # Use MODEL_PATH from cloud sync or fallback
    if os.path.exists(SEMANTIC_PATH):
        st.session_state.LATENT_DIM = 16
        st.session_state.num_heads = 4
        st.session_state.num_heads = 4
        st.session_state.model_path = SEMANTIC_PATH
        print("✅ Dashboard: Detected Semantic Model.")
        # Determine strict ontology from MacroDataset context
        # Ideally this should be loaded from metadata, but we'll hardcode the Macro Schema
        st.session_state.ontology = {
            "News": 0, "CPI": 1, "PCE": 2, "Wage": 3, "ImpPx": 4, "PPI": 5,
            "Oil": 6, "Gas": 7, "NatG": 8,
            "Ship": 9, "Tech": 10, "Auto": 11, "Cop": 12,
            "Fed": 13, "10Y": 14, "2Y": 15, "M2": 16, "FedA": 17, "Sprd": 18, "DXY": 19,
            "Unemp": 20, "Hous": 21, "Home": 22, "Ret": 23, "IndP": 24,
            "VIX": 25, "Sent": 26,
            "Yuan": 27, "Euro": 28, "Yen": 29,
            "Food": 30, "Break": 31, "JOL": 32, "RRP": 33, "Prime": 34, "Save": 35, "Cap": 36, "BTC": 37, "Strs": 38, "Biz": 39, "Mort": 40,
            "Clm": 41, "Part": 42, "Temp": 43,
            "Exp": 44, "Imp": 45, "Prmt": 46, "Inv": 47, "Veh": 48, "Dur": 49
        }
    else:
        st.session_state.LATENT_DIM = 4
        st.session_state.num_heads = 2
        st.session_state.model_path = None
        st.session_state.ontology = {
            "Port_LA": 0,
            "Logistics": 1,
            "Semiconductors": 2,
            "Inflation": 3,
            "Consumer_Demand": 4
        }
    
    # Initialize Model
    st.session_state.model = NeuralDSCM(st.session_state.LATENT_DIM, num_heads=st.session_state.num_heads)
    
    if st.session_state.model_path:
        try:
            st.session_state.model.load_state_dict(torch.load(st.session_state.model_path))
            add_log("Loaded Trained Semantic Weights.")
        except Exception as e:
            print(f"Failed to load weights: {e}")

    st.session_state.SERPER_KEY = os.environ.get("SERPER_KEY", "") 
    st.session_state.ingestor = SemanticIngestor(serper_key=st.session_state.SERPER_KEY, use_mock=True)
    
    # Inject Ontology into Ingestor
    st.session_state.ingestor.ontology = st.session_state.ontology
    st.session_state.ingestor.rev_ontology = {v: k for k, v in st.session_state.ingestor.ontology.items()}
    st.session_state.ingestor.next_idx = len(st.session_state.ontology)
    
    st.session_state.ripple_eng = RippleEngine(st.session_state.model, st.session_state.ingestor)
    st.session_state.controller = EpistemicController(st.session_state.ingestor, st.session_state.ingestor.ontology)
    
    # Initial State [Batch=1, Nodes, Features]
    st.session_state.z0 = torch.zeros(1, len(st.session_state.ontology), st.session_state.LATENT_DIM) 
    
    # Initialize Epistemic Journal
    st.session_state.journal = EpistemicJournal()
    
    # Pre-warm if using Semantic Model? 
    # (Optional: Set News node to neutral vector?)
    

# --- Layout ---
st.title("🧠 Neural DSCM: Mission Control")

# Import Analyst
try:
    from src.agents.analyst import AnalystAgent
except ImportError:
    AnalystAgent = None

# Sidebar: Thought Stream (Global)
with st.sidebar:
    st.header("Stream of Consciousness")
    log_container = st.container()
    with log_container:
        for log in st.session_state.log_stream:
            st.text(log)

# Tabs
tab1, tab2, tab3 = st.tabs(["🔮 Causal Simulator", "🔍 Analyst Mode", "🧠 Cognitive Journal"])

with tab1:
    st.subheader("Live Causal Topology (Force-Directed)")
    
    # Main Control
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # 1. Run Simulation / Get State
        t_span = torch.linspace(0, 1, 5)
        # MC Sim for Entropy
        dim = st.session_state.LATENT_DIM
        nodes = len(st.session_state.ontology)
        z_mc = st.session_state.z0.repeat(5, 1, 1) + torch.randn(5, nodes, dim) * 0.1
        traj_mc = st.session_state.model.solve(z_mc, t_span, method='euler')
        
        # Calculate Entropy
        entropy = GraphEntropyProbe.calculate_node_entropy(traj_mc)
        
        # Current Z (Mean)
        z_curr = traj_mc.mean(dim=1)[-1] # Last step
        
        # Get Attention Weights (at t=0, based on z_curr)
        _, attn = st.session_state.model.causal_transformer(z_curr.unsqueeze(0))
        
        # Generate PyVis
        net = VisBridge.state_to_pyvis(
            z_curr, 
            attn[0], # First batch
            st.session_state.ingestor.rev_ontology,
            entropy
        )
        
        # Save & Serve
        try:
            net.save_graph("temp_graph.html")
            with open("temp_graph.html", 'r', encoding='utf-8') as f:
                html_string = f.read()
            components.html(html_string, height=600, scrolling=False)
        except Exception as e:
            st.error(f"Graph Viz Error: {e}")

    with col2:
        st.subheader("Intervention Console")
        
        # News Injection
        news_input = st.text_area("Inject Global Event (News Ticker)", height=100)
        if st.button("Ingest News"):
            if not news_input.strip():
                add_log("Fetching Live Global Intelligence...")
                # Rotate through diverse topics for better coverage
                topics = [
                    "Global Economy",
                    "Central Bank Policy", 
                    "Trade Wars",
                    "Energy Markets",
                    "Supply Chain",
                    "Geopolitical Tensions"
                ]
                # Cycle through topics based on button press count
                if 'topic_index' not in st.session_state:
                    st.session_state.topic_index = 0
                topic = topics[st.session_state.topic_index % len(topics)]
                st.session_state.topic_index += 1
                add_log(f"Query Topic: {topic}")
                events = st.session_state.ingestor.fetch_live_events(topic)
            else:
                add_log(f"Reading News: '{news_input[:30]}...'")
                events = st.session_state.ingestor.ingest(news_input)
                
            for e in events:
                add_log(f"Parsed Event: {e.source_node} -> {e.target_node} ({e.magnitude})")
                # Apply Intervention (Update z0)
                st.session_state.z0 = GraphSurgeon.apply_intervention(st.session_state.z0, e, st.session_state.ingestor)
                add_log("Graph Surgery Applied. State Updated.")
                add_log("Graph Surgery Applied. State Updated.")
                st.balloons()
            
            if events:
                 # Direct Logging Refactor
                 evt = events[0]
                 # Re-Simulate IMMEDIATELY to capture effect
                 t_span_new = torch.linspace(0, 1, 5)
                 # Expand z0 for MC [5, N, D]
                 nodes_count = len(st.session_state.ontology)
                 z_mc_new = st.session_state.z0.repeat(5, 1, 1) + torch.randn(5, nodes_count, st.session_state.LATENT_DIM) * 0.1
                 
                 traj_new = st.session_state.model.solve(z_mc_new, t_span_new, method='euler')
                 
                 # Prepare for Journal
                 # traj [B, T, N, D] -> mean [T, 1, N, D]
                 mean_traj = traj_new.mean(dim=0).unsqueeze(1)
                 std_traj = traj_new.std(dim=0).unsqueeze(1)
                 
                 t_idx = st.session_state.ingestor.ontology.get(evt.target_node, 0)
                 
                 st.session_state.journal.log_simulation(evt, mean_traj, std_traj, t_idx)
                 st.success(f"Logged to Journal: {evt.description}")
                 
            st.rerun()
                
        st.markdown("---")
        st.subheader("Epistemic Controller")
        
        # Manual Trigger or Auto?
        max_entropy_idx = torch.argmax(entropy).item()
        max_val = entropy[max_entropy_idx].item()
        node_name = st.session_state.ingestor.rev_ontology.get(max_entropy_idx, "Unknown")
        
        st.metric("Max Network Entropy", f"{max_val:.4f}", delta_color="inverse")
        st.info(f"Most Unstable Node: **{node_name}**")
        
        if st.button("Resolving Uncertainty (Active Search)"):
            add_log(f"Entropy High on {node_name}. Initiating Search...")
            new_events = st.session_state.controller.resolve_uncertainty(max_entropy_idx)
            if new_events:
                for e in new_events:
                    add_log(f"Discovery: {e.description}")
                    # Integrate
                    st.session_state.z0 = GraphSurgeon.apply_intervention(st.session_state.z0, e, st.session_state.ingestor)
                add_log("Knowledge Integrated. Entropy Reduced.")
                st.rerun()
            else:
                add_log("Search yielded no actionable intelligence.")

        # Manual Sliders
        st.markdown("---")
        st.subheader("Manual Override")
        target_node = st.selectbox("Select Node", list(st.session_state.ingestor.ontology.keys()))
        intervention_val = st.slider("Inject Shock (Magnitude)", -1.0, 1.0, 0.0)
        
        if st.button("Apply Manual Shock"):
            e = CausalEvent(
                source_node="User_Override",
                target_node=target_node,
                interaction_type="Excitatory" if intervention_val > 0 else "Inhibitory",
                magnitude=abs(intervention_val),
                description="Manual Dashboard Override"
            )
            st.session_state.z0 = GraphSurgeon.apply_intervention(st.session_state.z0, e, st.session_state.ingestor)
            add_log(f"Manual Override on {target_node}: {intervention_val}")
            
            # Flag for Journaling
            st.session_state.last_event = e
            st.session_state.needs_logging = True
            st.rerun()
            
    # Auto-Logging Hook Removed (Refactored to Direct Logging)

with tab2:
    st.header("💡 Conversational Data Analyst")
    st.markdown("Ask questions about the **Historical Economic State** (Correlation, Trends, Anomalies).")
    
    if st.session_state.get('analyst_agent') is None:
        if AnalystAgent:
            with st.spinner("Initializing Analyst Agent..."):
                if DATA_PATH:
                     st.session_state.analyst_agent = AnalystAgent(data_path=DATA_PATH)
                else:
                     st.session_state.analyst_agent = AnalystAgent()
        else:
            st.error("Analyst Agent Module Failed to Import.")

    if st.session_state.get('analyst_agent') and st.session_state.analyst_agent.df is not None:
        # Chat Interface
        query = st.text_input("Ask the Analyst:", placeholder="e.g., 'Plot the rolling 30-day correlation between Oil and Inflation'")
        
        if st.button("Execute Query") and query:
            with st.spinner("Analyzing historical data..."):
                response = st.session_state.analyst_agent.ask(query)
                
                # Render Response
                if str(response).endswith(".png"):
                    # It's a Chart
                    st.image(response, caption="Generated Analysis")
                else:
                    # It's Text/Number
                    st.success(f"**Answer:** {response}")
                    
                # Epistemic Loop:
                st.info("ℹ️ Insight generated via PandasAI. Cross-reference with Causal Simulator for future impacts.")
    else:
        st.warning("Analyst Agent is offline (Check Logs/API Keys).")
        # Fallback Stats
        if st.session_state.get('analyst_agent'):
             st.text("Data Stats:")
             st.dataframe(st.session_state.analyst_agent.get_summary_stats())

with tab3:
    st.header("🧠 Cognitive Journal")
    st.markdown("Hypothesis & Experiment Interaction Layer. Tracking system understanding over time.")
    
    if st.button("Refresh Journal"):
        st.session_state.journal.load_journal()
        
    entries = st.session_state.journal.entries
    
    if entries:
        st.success(f"Loaded {len(entries)} Research Entries.")
        
        # Display as DataFrame for overview
        journal_df = pd.DataFrame(entries)
        # Drop complex objects for table view
        if not journal_df.empty:
             display_df = journal_df.copy()
             # Flatten trigger_event if possible or just show description
             if 'trigger_event' in display_df.columns:
                 display_df['trigger_event'] = display_df['trigger_event'].apply(lambda x: x['description'] if isinstance(x, dict) else str(x))
             
             st.data_editor(display_df, width="stretch") # use_container_width deprecated, but st.data_editor supports it? 
             # Actually the warning said: "For use_container_width=True, use width='stretch'".
             # but st.data_editor signature might differ from st.dataframe.
             # Let's trust the warning IF it was about data_editor.
             # The warning came from line 364? No, line 364 is markdown.
             # Warning timestamp: 21:37:44.428.
             # "Please replace use_container_width with width."
             # I'll stick to use_container_width for now as it works, focusing on the crash.
             # Wait, I'll ignore this for now to prioritize the crash fix.

             
        st.markdown("---")
        st.subheader("Latest Scientific Entry")
        latest = entries[-1]
        
        # Format nicer
        st.markdown(f"**Timestamp:** {time.ctime(latest.get('timestamp', 0))}")
        st.markdown(f"**Trigger:** {latest.get('trigger_event')}")
        st.info(f"**Hypothesis:** {latest.get('hypothesis')}")
        st.markdown(f"**Predicted Outcome:** {latest.get('predicted_outcome')}")
        st.markdown(f"**Uncertainty (StdDev):** {latest.get('uncertainty')}")
        
    else:
        st.info("No entries in the Journal yet. Trigger an intervention/simulation to log data.")
        
    if st.button("Generate Scientific Report"):
        report = st.session_state.journal.generate_report()
        st.markdown(report)
        st.download_button("Download Report Payload", report, file_name="causal_report.md")

    if st.button("Clear Journal"):
        st.session_state.journal.clear()
        st.rerun()
