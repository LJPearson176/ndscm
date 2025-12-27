"""
brainiac_schema_full.py
-----------------------
The Universal Schema for the 250-Node Civilization Simulator (Brainiac V3).
Maps abstract concepts to concrete data sources (Yahoo, FRED, GitHub, GDELT).

Updated: 250-Node Expansion
"""

SCHEMA = {
    # --- DIMENSION 1: MACRO CORE (50) ---
    "MACRO": {
        "source": "FRED",
        "nodes": {
            # Growth & Activity
            "GDP_REAL": "GDPC1",
            "IND_PROD": "INDPRO",
            "RETAIL_SALES": "RSAFS",
            "HOUSING_STARTS": "HOUST",
            "CAPACITY_UTIL": "TCU",
            "IP_MATERIALS": "IPMAT",
            "IP_FINAL_PROD": "IPFINAL",
            "BUS_INVENTORIES": "BUSINV",
            
            # Inflation & Prices
            "CPI_CORE": "CPILFESL",
            "CPI_ALL": "CPIAUCSL",
            "CPI_MED": "CPIMEDSL", # Medical Care
            "CPI_RENT": "CUSR0000SEHA", # Rent of Primary Residence
            "PPI_ALL": "PPIACO",
            "PCE_CORE": "PCEPILFE",
            
            # Money & Liquidity (The Plumbing)
            "M2_SUPPLY": "M2SL",
            "FED_FUNDS": "FEDFUNDS",
            "FED_ASSETS": "WALCL", # Fed Balance Sheet
            "TREASURY_GEN_ACCT": "WTREGEN", # TGA Liquidity
            "VELOCITY_M2": "M2V",
            
            # Yield Curve (The Signal)
            "YIELD_10Y": "DGS10",
            "YIELD_2Y": "DGS2",
            "YIELD_30Y": "DGS30",
            "YIELD_1Y": "DGS1",
            "SPREAD_10Y2Y": "T10Y2Y",
            
            # Credit & Debt
            "MORTGAGE_30Y": "MORTGAGE30US",
            "CORP_SPREAD_BBB": "BAMLC0A4CBBB",
            "HIGH_YIELD_SPREAD": "BAMLH0A0HYM2",
            "PUBLIC_DEBT": "GFDEBTN",
            "FED_DEFICIT": "FYFSD",
            "DELINQUENCY_RATE": "DRSPXM", # Single Family Mortgages
            
            # Labor
            "UNRATE": "UNRATE",
            "JOB_OPENINGS": "JTSJOL",
            "CIV_PARTICIPATION": "CIVPART",
            "NONFARM_PAYROLLS": "PAYEMS",
            
            # Sentinel
            "SENTIMENT_MICH": "UMCSENT",
            "CASE_SHILLER": "CSUSHPINSA",
            "VIX_DAILY": "VIXCLS" 
        }
    },

    # --- DIMENSION 2: CORPORATE ENGINES (40) ---
    "CORP": {
        "source": "YAHOO",
        "nodes": [
            # Mag 7 (The Generals)
            "NVDA", "MSFT", "AAPL", "GOOGL", "AMZN", "META", "TSLA",
            
            # Semis & Hardware
            "TSM", "ASML", "AMD", "INTC", "QCOM", "TXN",
            
            # Old Economy / Industrial
            "CAT", "DE", "HON", "GE", "MMM", "UPS", "LMT", "RTX", "NOC", "GD",
            
            # Energy Majors
            "XOM", "CVX", "SHEL", "BP", "COP",
            
            # Pharma / Bio
            "LLY", "JNJ", "PFE", "MRK", "ABBV",
            
            # Consumption / Finance
            "JPM", "GS", "BLK", "V", "MA", "WMT", "COST", "MCD", "KO", "PEP",
            
            # Media / Telco
            "DIS", "NFLX", "T", "VZ", "CMCSA"
        ]
    },

    # --- DIMENSION 3: ENERGY GRID (25) ---
    "ENERGY": {
        "source": "YAHOO",
        "nodes": [
            # Fossil
            "CL=F", # WTI Crude
            "BZ=F", # Brent
            "NG=F", # Nat Gas
            "RB=F", # Gasoline RBOB
            "HO=F", # Heating Oil
            
            # Nuclear & Strategic
            "URA",  # Uranium ETF
            "CCJ",  # Cameco
            "NXE",  # NexGen Energy
            "PALL", # Palladium
            
            # Renewables / Grid
            "TAN",  # Solar
            "ICLN", # Clean Energy
            "FSLR", # First Solar
            "ENPH", # Enphase
            "VWDRY", # Vestas Wind
            "NEE",  # NextEra Energy (Utility/Renewable)
            "DUK",  # Duke Energy
            "SO",   # Southern Co
            "PCG",  # PG&E (Grid Risk)
            
            # Battery Materials
            "LIT",  # Lithium ETF
            "ALB",  # Albemarle
            "LAC",  # Lithium Americas
            "COPX", # Copper Miners
            "SLV"   # Silver
        ]
    },

    # --- DIMENSION 4: THE CODEVERSE (30) ---
    "CODE": {
        "source": "GITHUB",
        "nodes": {
            # AI / ML
            "GIT_PYTORCH": "pytorch/pytorch",
            "GIT_TENSORFLOW": "tensorflow/tensorflow",
            "GIT_LANGCHAIN": "langchain-ai/langchain",
            "GIT_HUGGINGFACE": "huggingface/transformers",
            "GIT_KERAS": "keras-team/keras",
            "GIT_WHISPER": "openai/whisper",
            
            # Web & Frontend
            "GIT_REACT": "facebook/react",
            "GIT_VUE": "vuejs/core",
            "GIT_ANGULAR": "angular/angular",
            "GIT_NEXTJS": "vercel/next.js",
            "GIT_TYPESCRIPT": "microsoft/TypeScript",
            
            # Infrastructure & Cloud
            "GIT_KUBERNETES": "kubernetes/kubernetes",
            "GIT_DOCKER": "moby/moby",
            "GIT_TERRAFORM": "hashicorp/terraform",
            "GIT_PROMETHEUS": "prometheus/prometheus",
            "GIT_GRAFANA": "grafana/grafana",
            "GIT_ANSIBLE": "ansible/ansible",
            
            # Languages / Core
            "GIT_RUST": "rust-lang/rust",
            "GIT_GOLANG": "golang/go",
            "GIT_SWIFT": "apple/swift",
            "GIT_PYTHON": "python/cpython",
            
            # Web3 / Crypto
            "GIT_SOLANA": "solana-labs/solana",
            "GIT_ETHEREUM": "ethereum/go-ethereum",
            "GIT_BITCOIN": "bitcoin/bitcoin",
            "GIT_CHAINLINK": "smartcontractkit/chainlink",
            "GIT_UNISWAP": "Uniswap/v3-core",
            "GIT_AAVE": "aave/aave-v3-core",
            
            # Databases
            "GIT_REDIS": "redis/redis",
            "GIT_POSTGRES": "postgres/postgres",
            "GIT_ELASTIC": "elastic/elasticsearch"
        }
    },

    # --- DIMENSION 5: GEOPOLITICS (20) ---
    "GEOPOL": {
        "source": "GDELT",
        "queries": {
            # Key Hotspots
            "GEO_TAIWAN_RISK": "Taiwan military blockade", 
            "GEO_USCN_TRADE": "China US tariff sanction",
            "GEO_UKR_RUS": "Ukraine Russia war",
            "GEO_MID_EAST": "Israel Iran Gaza conflict",
            "GEO_SOUTH_CHINA": "South China Sea military",
            "GEO_NORTH_KOREA": "North Korea missile nuclear",
            
            # Thematic Risks
            "GEO_AI_REG": "Artificial Intelligence regulation",
            "GEO_CHIP_WAR": "Semiconductor export control",
            "GEO_NUCLEAR": "Nuclear proliferation treaty",
            "GEO_CLIMATE_PROTEST": "Climate change protest riot",
            "GEO_DOLLAR_DOM": "US Dollar reserve currency BRICS",
            
            # Regional Focus
            "GEO_INDIA_RISE": "India infrastructure investment",
            "GEO_ARCTIC_COMP": "Arctic military resource",
            "GEO_AFRICA_COUP": "Africa military coup",
            
            # Leadership Tone (Sentiment)
            "GEO_LEADER_PUTIN": "Vladimir Putin",
            "GEO_LEADER_XI": "Xi Jinping",
            "GEO_LEADER_MODI": "Narendra Modi",
            "GEO_LEADER_MBS": "Mohammed bin Salman"
        }
    },

    # --- DIMENSION 6: SUPPLY CHAIN (30) ---
    "SUPPLY": {
        "source": "YAHOO",
        "nodes": [
            # Shipping & Maritime
            "BDRY", # Baltic Dry
            "ZIM",  # Integrated Shipping
            "GSL",  # Global Ship Lease
            "EURN", # Euronav (Tankers)
            "FRO",  # Frontline (Tankers)
            "TRTN", # Triton (Containers)
            
            # Logistics & Air
            "FDX", "UPS", "EXPD",
            "DAL", "UAL", "AAL", "LUV", # Air Capacity
            
            # Rail
            "UNP", "CSX", "NSC", "CP", "CNI",
            
            # Trucking
            "ODFL", "JBHT", "KNX", "ARCB",
            
            # Warehousing / Infra
            "PLD",  # Prologis
            "PSA",  # Public Storage
            "AMT",  # American Tower (Digi Infra)
            
            # Packaging
            "PKG", "IP",
            
            # Indices
            "IYT"   # Transport ETF
        ]
    },

    # --- DIMENSION 7: BIOSPHERE (15) ---
    "BIO": {
        "source": "YAHOO",
        "nodes": [
            # Grains
            "CORN", "WEAT", "SOYB",
            
            # Inputs
            "NTR",  # Nutrien (Fertilizer)
            "MOS",  # Mosaic
            "CF",   # CF Industries
            
            # Protein
            "TSN",  # Tyson
            "HRL",  # Hormel
            
            # AgTech / Resources
            "MOO",  # Agribusiness ETF
            "PHO",  # Water Resources
            "CTVA", # Corteva
            "BG",   # Bunge
            
            # Forestry
            "WOOD", # Timber ETF
            "WY",   # Weyerhaeuser
            "RYN"   # Rayonier
        ]
    },

    # --- DIMENSION 8: SOCIAL GRAPH (20) ---
    "SOCIAL": {
        "source": "YAHOO",
        "nodes": [
            # Platforms
            "META", "SNAP", "PINS", # Social
            "RDDT", "MTCH", "BMBL", # Community / Dating
            
            # Media / Streaming (Culture)
            "SPOT", "NFLX", "DIS", "ROKU",
            
            # Gaming (Metaverse)
            "RBLX", "U", "EA", "TTWO",
            
            # Gig Economy / Movement
            "UBER", "LYFT", "DASH", "ABNB",
            
            # Commerce Sentiment
            "ETSY", "EBAY",
            
            # Political (Volatile)
            "DJT"
        ]
    },

    # --- DIMENSION 9: CRYPTO / DEFI (20) ---
    "CRYPTO": {
        "source": "YAHOO",
        "nodes": [
            # L1s
            "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD",
            "ADA-USD", "XRP-USD", "AVAX-USD", "DOT-USD",
            "TRX-USD", "MATIC-USD", "LTC-USD", "BCH-USD",
            
            # Meme / Speculation
            "DOGE-USD", "SHIB-USD",
            
            # DeFi / Infrastructure
            "UNI7083-USD", # Uniswap
            "AAVE-USD",
            "LINK-USD",    # Chainlink
            "MKR-USD",     # Maker
            "CRV-USD",     # Curve
            
            # Stable Proxy
            "USDT-USD"     # Peg Variance
        ]
    },

    # --- DIMENSION 10: INNOVATION FRONTIER (15) ---
    "INNOVATION": {
        "source": "YAHOO",
        "nodes": [
            # Themes
            "ARKK", # Disruptive Innovation
            "BOTZ", # Robotics & AI
            "ROBO", # Robotics
            "SMH",  # Semiconductors
            "PPA",  # Aerospace
            
            # Space
            "SPCE", "RKLB", # Rocket Lab
            
            # Genomics / Biotech
            "CRSP", # CRISPR
            "EDIT", # Editas
            "NTLA", # Intellia
            
            # 3D Printing / Manufacturing
            "DDD",  # 3D Systems
            "SSYS", # Stratasys
            
            # Quantum / Future Compute
            "IONQ",
            "RGTI", # Rigetti
            
            # Cybersecurity
            "PANW", "CRWD", "FTNT" # Fortinet
        ]
    }
}
