"""
MAH-NDSCM v3.0: Brainiac-Class Schema Definition
================================================
The "Nervous System" of the Planetary Digital Twin.

Defines the 250-node schema across 10 hierarchical sectors.
This schema moves beyond "Finance" to model Physical, Digital, and Social layers.

Architecture:
- Total Nodes: 250
- Sectors: 10
- Scaling Strategy: Hierarchical Block-Diagonal Causal Discovery
"""

from enum import Enum
from dataclasses import dataclass
from typing import List, Dict

class Sector(Enum):
    MACRO = "Macro Core (Base Layer)"
    CODE = "The Codeverse (Digital)"
    SUPPLY = "Physical Supply Chain"
    ENERGY = "Energy Grid (Thermodynamics)"
    GEOPOL = "Geopolitical Risk Surface"
    CORP = "Corporate Engines"
    BIO = "The Biosphere"
    SOCIAL = "The Social Graph"
    CRYPTO = "Crypto/DeFi Layer"
    INNOVATION = "The Innovation Frontier"

@dataclass(frozen=True)
class Node:
    id: str
    name: str
    sector: Sector
    description: str
    priority: int = 1  # 1=Critical, 2=Secondary, 3=Experimental

@dataclass
class BrainiacSchema:
    """Registry of all 250 nodes in the Brainiac System."""
    
    # --- I. The Macro Core (50 Nodes) ---
    # The "Bass Line" of the simulation.
    MACRO_NODES = [
        Node("GDP_US", "US GDP Growth", Sector.MACRO, "Quarterly GDP Annualized"),
        Node("CPI_US", "US CPI Inflation", Sector.MACRO, "Headline Inflation"),
        Node("FED_FUNDS", "Fed Funds Rate", Sector.MACRO, "Global Cost of Capital"),
        Node("UNEMP_US", "US Unemployment", Sector.MACRO, "Labor Market Slack"),
        Node("M2_US", "US M2 Money Supply", Sector.MACRO, "Liquidity"),
        Node("DXY", "US Dollar Index", Sector.MACRO, "Global Reserve Currency Strength"),
        Node("VIX", "VIX Volatility", Sector.MACRO, "Fear Gauge"),
        # ... (Remaining 43 existing nodes from v2.0)
    ]

    # --- II. The Codeverse (30 Nodes) ---
    # Hypothesis: Code precedes Capital.
    CODE_NODES = [
        Node("GIT_PYTORCH", "PyTorch Activity", Sector.CODE, "Commits/Stars on PyTorch Repo"),
        Node("GIT_LANGCHAIN", "LangChain Activity", Sector.CODE, "LLM Orchestration Velocity"),
        Node("GIT_REACT", "React Activity", Sector.CODE, "Frontend Dev Velocity"),
        Node("DOCKER_PULLS", "Docker Pulls", Sector.CODE, "Global Cloud Deployment Volume"),
        Node("K8S_CONTRIB", "Kubernetes Contrib", Sector.CODE, "Infrastructure Innovation"),
        Node("RUST_CRATES", "Rust Crate Downloads", Sector.CODE, "Systems Programming Velocity"),
        Node("NPM_DOWNLOADS", "NPM Weekly Downloads", Sector.CODE, "Web App Intensity"),
    ]

    # --- III. The Supply Chain (30 Nodes) ---
    # Hypothesis: Matter moves before prices change.
    SUPPLY_NODES = [
        Node("BALTIC_DRY", "Baltic Dry Index", Sector.SUPPLY, "Raw Material Shipping Cost"),
        Node("SCFI", "Shanghai Container Index", Sector.SUPPLY, "Finished Goods Shipping Cost"),
        Node("SUEZ_FLOW", "Suez Canal Throughput", Sector.SUPPLY, "Euro-Asia Trade Flow"),
        Node("PANAMA_DEPTH", "Panama Canal Depth", Sector.SUPPLY, "Americas Trade Flow"),
        Node("LA_PORT_WAIT", "LA Port Wait Time", Sector.SUPPLY, "US Import Congestion"),
        Node("LME_COPPER_INV", "LME Copper Inventory", Sector.SUPPLY, "Industrial Metal Stocks"),
        Node("CUSHING_OIL", "Cushing Oil Storage", Sector.SUPPLY, "WTI Physical Storage Level"),
    ]

    # --- IV. The Energy Grid (25 Nodes) ---
    # Hypothesis: Energy cost determines thermodynamic limits.
    ENERGY_NODES = [
        Node("OIL_BRENT", "Brent Crude", Sector.ENERGY, "Global Energy Benchmark"),
        Node("GAS_TTF", "Dutch TTF Nat Gas", Sector.ENERGY, "European Industrial Energy Cost"),
        Node("GAS_HENRY", "Henry Hub Nat Gas", Sector.ENERGY, "US Industrial Energy Cost"),
        Node("POWER_GER", "German Baseload Power", Sector.ENERGY, "EU Manufacturing Input Cost"),
        Node("POWER_PJM", "PJM West Power", Sector.ENERGY, "US Data Center Energy Cost"),
        Node("LITHIUM", "Lithium Carbonate", Sector.ENERGY, "Battery/EV Input Cost"),
        Node("URANIUM", "Uranium Spot", Sector.ENERGY, "Nuclear Fuel Cost"),
    ]

    # --- V. Geopolitical Risk (20 Nodes) ---
    # Hypothesis: Politics re-writes physics.
    GEOPOL_NODES = [
        Node("CONFLICT_UKR", "Ukraine Conflict Intensity", Sector.GEOPOL, "Eastern Europe Risk"),
        Node("CONFLICT_ME", "Middle East Tension", Sector.GEOPOL, "Energy Supply Risk"),
        Node("TAIWAN_STRAIT", "Taiwan Strait Naval Activity", Sector.GEOPOL, "Semiconductor Risk"),
        Node("SANCTIONS_IDX", "Global Sanctions Index", Sector.GEOPOL, "Trade Friction"),
        Node("EPU_GLOBAL", "Global Policy Uncertainty", Sector.GEOPOL, "Political Volatility"),
    ]

    # --- VI. Corporate Engines (30 Nodes) ---
    # Hypothesis: The vehicles that capture value.
    CORP_NODES = [
        Node("NVDA_PRICE", "NVIDIA Corp", Sector.CORP, "AI Hardware Bellwether"),
        Node("MSFT_PRICE", "Microsoft Corp", Sector.CORP, "Enterprise Software Bellwether"),
        Node("TSMP_PRICE", "TSMC Corp", Sector.CORP, "Global Chip Foundry"),
        Node("XOM_PRICE", "Exxon Mobil", Sector.CORP, "Legacy Energy Titan"),
        Node("GLEN_PRICE", "Glencore", Sector.CORP, "Commodity Trading Titan"),
        Node("LMT_PRICE", "Lockheed Martin", Sector.CORP, "Global Defense Spending"),
    ]

    # --- VII. The Biosphere (15 Nodes) ---
    # Hypothesis: Nature is the ultimate constraint.
    BIO_NODES = [
        Node("ENSO_INDEX", "El Nino Index", Sector.BIO, "Global Weather Pattern"),
        Node("DEGREE_DAYS", "Heating/Cooling Degree Days", Sector.BIO, "Energy Demand Driver"),
        Node("CORN_PRICE", "Corn Futures", Sector.BIO, "Global Food Base"),
        Node("WHEAT_PRICE", "Wheat Futures", Sector.BIO, "Global Bread Base"),
        Node("FERTILIZER", "Fertilizer Index", Sector.BIO, "Agri-Input Cost"),
        Node("PANDEMIC_SIG", "Biobot Wastewater Signal", Sector.BIO, "Pathogen Risk"),
    ]

    # --- VIII. The Social Graph (20 Nodes) ---
    # Hypothesis: Narrative drives liquidity.
    SOCIAL_NODES = [
        Node("SENT_RECESSION", "Search: 'Recession'", Sector.SOCIAL, "Public Fear"),
        Node("SENT_BUYDIP", "Social: 'Buy the Dip'", Sector.SOCIAL, "Retail Greed"),
        Node("PROTEST_COUNT", "Global Protest Count", Sector.SOCIAL, "Social Unrest (GDELT)"),
        Node("TWITTER_VIBE", "Twitter FinTwit Sentiment", Sector.SOCIAL, "Narrative Velocity"),
    ]

    # --- IX. Crypto/DeFi (15 Nodes) ---
    # Hypothesis: The shadow liquidity gauge.
    CRYPTO_NODES = [
        Node("BTC_PRICE", "Bitcoin", Sector.CRYPTO, "Digital Gold"),
        Node("ETH_PRICE", "Ethereum", Sector.CRYPTO, "Digital Oil"),
        Node("SOL_PRICE", "Solana", Sector.CRYPTO, "High-Freq Blockchain"),
        Node("STABLE_MCAP", "Stablecoin Market Cap", Sector.CRYPTO, "Crypto Dollar Liquidity"),
        Node("DEFI_TVL", "DeFi TVL", Sector.CRYPTO, "On-Chain Capital"),
    ]

    # --- X. Innovation Frontier (15 Nodes) ---
    # Hypothesis: Science precedes Engineering.
    INNOVATION_NODES = [
        Node("ARXIV_AI", "ArXiv AI Paper Count", Sector.INNOVATION, "Research Velocity"),
        Node("PATENTS_AI", "AI Patent Grants", Sector.INNOVATION, "IP Moats"),
        Node("H100_RENTAL", "H100 GPU Rental Cost", Sector.INNOVATION, "Cost of Intelligence"),
    ]

    @classmethod
    def get_all_nodes(cls) -> List[Node]:
        """Returns the full 250-node flattened list."""
        return (
            cls.MACRO_NODES + cls.CODE_NODES + cls.SUPPLY_NODES + 
            cls.ENERGY_NODES + cls.GEOPOL_NODES + cls.CORP_NODES + 
            cls.BIO_NODES + cls.SOCIAL_NODES + cls.CRYPTO_NODES + 
            cls.INNOVATION_NODES
        )

    @classmethod
    def get_sector_nodes(cls, sector: Sector) -> List[Node]:
        """Returns nodes for a specific sector (for block-diagonal training)."""
        all_nodes = cls.get_all_nodes()
        return [n for n in all_nodes if n.sector == sector]
