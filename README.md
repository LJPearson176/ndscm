# MAH-NDSCM v3.0: Brainiac Omni-System
## 🧠 The 100-Node Digital Civilization (Omni-Scale)

> **Status:** ✅ PHASE 7 COMPLETE (December 2025)  
> **Discovery:** 225-Node Causal Graph (Omni-Fusion V2)  
> **Physics:** Regime-Switching Neural ODE (Peace/War Dynamics)  
> **Data:** 1,281 Days of Aligned History (Omni-Lake)

**Brainiac (v3.0)** is a high-fidelity **Civilisation Simulator** designed to model the interaction between Macros, Markets, and Geopolitics. Brainiac scales to **225 active nodes** across 10 sectors, powered by a **Regime-Switching Physics Engine** that alters market dynamics based on geopolitical risk.

---

## 🏆 The Breakthrough: Omni-Fusion

We have successfully fused disjoint datasets (Finance, GitHub Code, GDELT Geopolitics, FRED Macro) into a single rigorous causal graph.

**Key Features:**
*   **Omni-Scale:** 101 Nodes representing the global economy (Mag 7, Oil, Crypto, Shipping, Food Security, War Risks).
*   **Regime Switching:** The Physics Engine (`BrainiacODE`) dynamically switches between **Static** (Peace) and **Volatile** (Crisis) modes based on GDELT signals.
*   **Cross-Pollination:** Discovered hidden links between sectors:
    *   `WHEAT_PRICE` $\to$ `GEO_UKR_RUS` (Food Security $\to$ Conflict)
    *   `SOL_PRICE` $\to$ `CRYPTO_BETA` (Altcoin Liquidity Cycles)
    *   `CORN_PRICE` $\to$ `FED_FUNDS` (Ag-Inflation Feedback)

---

## 🌎 The 10 Dimensions (Omni-Schema)

The Brainiac Simulation models the world as a complex system of 10 interacting dimensions. Each dimension maps an abstract concept to concrete, high-fidelity data proxies.

| Dimension          | Concept            | Role in Simulation                                                        | Key Proxies                                                                         | Data Source |
| :----------------- | :----------------- | :------------------------------------------------------------------------ | :---------------------------------------------------------------------------------- | :---------- |
| **1. MACRO**       | The Bass Line      | Fundamental economic gravity. All asset classes orbit these variables.    | GDP, CPI Core, Fed Funds, M2 Money Supply, Unemployment.                            | **FRED**    |
| **2. CORP**        | The Engines        | Productivity & Capital Accumulation. The primary drivers of equity value. | **Mag 7** (NVDA, MSFT), **Defense** (LMT, RTX), **Banks** (JPM).                    | **Yahoo**   |
| **3. ENERGY**      | Thermodynamics     | The physical cost of doing business. Input cost for Corp/Supply.          | Crude Oil (CL=F), Uranium (URA), Solar (TAN), Clean Energy (ICLN).                  | **Yahoo**   |
| **4. SUPPLY**      | The Arteries       | Global velocity of atoms. Leading indicator for Macro.                    | **Baltic Dry Index** (BDRY) for shipping rates, **FedEx** (FDX) for logistics.      | **Yahoo**   |
| **5. BIO**         | Survival Layer     | Basic calorie availability. Drivers of civil unrest/inflation.            | Wheat (WEAT), Corn (CORN), Water Resources (PHO).                                   | **Yahoo**   |
| **6. CODE**        | Nervous System     | Rate of Digital Innovation. Leading indicator for Tech productivity.      | Commit Velocity for **PyTorch**, **React**, **Kubernetes**.                         | **GitHub**  |
| **7. GEOPOL**      | Risk Surface       | Exogenous shock generator. "The Control Variable" for Regime Switching.   | Conflict Intensity in **Taiwan**, **Ukraine**, **Middle East**, **US-China Trade**. | **GDELT**   |
| **8. SOCIAL**      | Narrative Velocity | Sentiment & Volatility amplification.                                     | **Reddit**, **Truth Social** (Political Volatility), **Snap**.                      | **Yahoo**   |
| **9. CRYPTO**      | Shadow Liquidity   | Risk-on/off super-gauge. Leading indicator for liquidity injections.      | **Bitcoin** (BTC), **Ethereum** (ETH), **Solana** (SOL).                            | **Yahoo**   |
| **10. INNOVATION** | Future CapEx       | Speculative bets on the next 10 years. High beta.                         | **Robotics** (BOTZ), **Space** (SPCE), **Semiconductors** (SMH).                    | **Yahoo**   |

---

## � Data Engineering Pipeline

Brainiac V3 employs a "Vacuum" architecture (`train_brainiac_fusion_v2.py`) that recursively ingests varying data formats into a unified Causal Tensor.

```mermaid
graph LR
    subgraph Sources [Phase 1: Raw Sources]
        FRED[FRED API]
        YF[Yahoo Finance]
        GH[GitHub API]
        GDELT[GDELT GKG]
    end

    subgraph Ingestion [Phase 2: Omni-Ingestors]
        Macro[ingest_macro.py]
        Omni[ingest_omni.py]
        Code[ingest_codeverse.py]
        Geopol[ingest_geopol.py]
    end

    subgraph Lake [Phase 3: Data Lake]
        P1[MACRO_GDP.parquet]
        P2[CORP_NVDA.parquet]
        P3[CODE_TORCH.parquet]
        P4[GEO_TAIWAN.parquet]
    end

    subgraph Fusion [Phase 4: Fusion Engine]
        Vacuum[Recursive Loader] --> |Finds 120+ Files| Align[Smart Aligner]
        Align --> |Interpolates & Drops Sparse| Clean[Aligned DataFrame]
        Clean --> |StandardScaler| Tensor[Normalized Tensor X]
    end

    FRED --> Macro --> P1
    YF --> Omni --> P2
    GH --> Code --> P3
    GDELT --> Geopol --> P4
    
    P1 --> Vacuum
    P2 --> Vacuum
    P3 --> Vacuum
    P4 --> Vacuum
```

---

## 🏗️ System Architecture (v3.0)

### High-Level Blueprint

```mermaid
graph TD
    subgraph Brain [Phase 5: Causal Discovery]
        Tensor[Aligned Tensor X] --> |NOTEARS Optimization| Adj[Adjacency Matrix A]
        Adj --> |84+ Edges Identified| Physics
    end

    subgraph Heart [Phase 6: Physics Engine]
        Physics[Brainiac ODE] --> |f_static| Peace[Peace Dynamics]
        Physics --> |Regime Gate| Gate{Geopol Risk > Threshold?}
        Gate --> |Yes| War[Volatile Dynamics]
        Gate --> |No| Peace
        Peace --> State[Future State Z_t+1]
        War --> State
    end

    subgraph Face [Phase 7: Interface]
        State --> Dashboard[Civilisation Simulator V3]
        Dashboard --> |User Intervention| Physics
    end
```

---

## 🚀 Quick Start

### 1. View the Brain (Causal Graph)
Visualize the 101-node structure discovered by NOTEARS.

```bash
# Install dependencies
pip install -r requirements.txt

# Launch interactive viewer
streamlit run view_causal_graph.py
```

### 2. Run the Ingestion (Omni-Ingestor)
Hydrate the data lake with a single command (fetches Yahoo, FRED, GDELT, GitHub).

```bash
# Run the Master Ingestor
python3 src/tools/ingest_omni.py

# Ingest Specialized Sectors
python3 src/tools/ingest_brainiac_macro.py
python3 src/tools/ingest_brainiac_geopol.py
```

### 3. Run the "Crisis Simulation"
Validate the Regime Switching Physics (Peace vs War scenarios).

```bash
python3 simulate_crisis.py
```
*Output: Confirm that a +3.0 Geopol Shock triggers a volatility spike.*

### 4. Launch the Civilisation Simulator
Interact with the 225-node Causal Graph via the Streamlit Dashboard ("Omni-Cockpit").

```bash
# Run the Dashboard
streamlit run dashboard_v3_omni.py
```
*Features: Geopolitical Slider Controls, Impact Heatmap, Blast Radius Table.*

---

## 📁 Directory Structure

```
ndscm/
├── src/
│   ├── model/
│   │   └── brainiac_schema_full.py  # The DNA (10 Sectors)
│   ├── tools/
│   │   ├── ingest_omni.py           # Master Ingestor
│   │   ├── ingest_brainiac_macro.py # FRED Connector
│   │   ├── ingest_brainiac_geopol.py# GDELT Semantic Connector
│   │   └── ingest_brainiac_codeverse.py # GitHub Connector
│   ├── dynamics/
│   │   └── brainiac_ode.py          # Regime-Switching Physics
│   └── discovery/
│       └── notears_engine.py        # Causal Discovery
├── train_brainiac_fusion_v2.py      # The Fusion Engine (Vacuum Mode)
├── simulate_crisis.py               # Crisis Validator
└── data/processed/causal_graphs/
    └── brainiac_omni.npy            # The 101-Node Brain
```

---

## License
MIT License. Built for the **Universal Intelligence** Roadmap.
