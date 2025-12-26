# Data Infrastructure Setup Guide

## API Keys Required

### 1. FRED (Federal Reserve Economic Data)
**Cost:** Free  
**Sign up:** https://fred.stlouisfed.org/docs/api/api_key.html  
**Limits:** 120 requests/minute

**Setup:**
```bash
# Add to .env file
echo "FRED_API_KEY=your_key_here" >> .env
```

**Test:**
```bash
python3 -c "from src.data.sources.fred_client import FREDClient; c = FREDClient(); print(c.fetch_series('CPIAUCSL', start_date='2024-01-01').tail())"
```

### 2. Alpha Vantage
**Cost:** Free (25 req/day) or $50/month (75 req/day)  
**Sign up:** https://www.alphavantage.co/support/#api-key  

**Setup:**
```bash
echo "ALPHA_VANTAGE_API_KEY=your_key_here" >> .env
```

**Test:**
```bash
python3 -c "from src.data.sources.alpha_vantage_client import AlphaVantageClient; c = AlphaVantageClient(); print(c.fetch_daily_prices('SPY', outputsize='compact').tail())"
```

### 3. World Bank (Optional)
**Cost:** Free, no API key required

---

## Directory Structure Created

```
data/
├── historical/
│   ├── fred/          # FRED time series
│   ├── alpha_vantage/ # Market data  
│   └── world_bank/    # Global indicators
├── daily/
│   └── YYYY-MM-DD/    # Daily snapshots
└── processed/
    └── training_sets/ # NOTEARS input
```

---

## Available Data Sources

### FRED (15 series)
- **Inflation:** CPI, Core CPI, PCE
- **Employment:** Unemployment, Payrolls, Jobless Claims
- **Rates:** Fed Funds, 10Y/2Y Treasuries
- **Growth:** GDP, Industrial Production, Retail Sales
- **Sentiment:** Consumer Sentiment

### Alpha Vantage (7 symbols)
- **Equities:** SPY, QQQ
- **Volatility:** VXX
- **Commodities:** GLD, USO, UNG
- **Forex:** USD/EUR, etc.

---

## Quick Start

1. **Get API keys** (see above)

2. **Test FRED client:**
```python
from src.data.sources.fred_client import FREDClient, FRED_MACRO_SERIES

client = FREDClient()

# Fetch single series
cpi = client.fetch_series('CPIAUCSL', start_date='2023-01-01')
print(cpi.tail())

# Fetch multiple
series_ids = list(FRED_MACRO_SERIES.keys())[:5]
merged = client.fetch_multiple(series_ids, start_date='2023-01-01')
print(merged.shape)
```

3. **Test storage:**
```python
from src.data.storage import DataStorage

storage = DataStorage()
storage.save_historical(cpi, 'fred', 'CPIAUCSL')
loaded = storage.load_historical('fred', 'CPIAUCSL')
```

---

## Next: Week 2 - Historical Backfill

With API keys configured, proceed to:
- `src/data/backfill_historical.py` - Fetch 5 years of data
- Target: 20-30 indicators, 2019-present
- Expected runtime: 2-3 hours (with rate limiting)
