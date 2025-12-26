# Free Data Sources Comparison

## Market Data Options

| Source            | Cost      | Rate Limit    | Coverage                             | API Key? |
| ----------------- | --------- | ------------- | ------------------------------------ | -------- |
| **Yahoo Finance** | **FREE**  | **Unlimited** | Stocks, ETFs, Indices, Forex, Crypto | ❌ No     |
| Alpha Vantage     | $0-50/mo  | 25-75/day     | Stocks, Forex                        | ✅ Yes    |
| Twelve Data       | Free tier | 800/day       | Stocks, Forex, Crypto                | ✅ Yes    |
| Polygon.io        | Free tier | 5/min         | US Stocks                            | ✅ Yes    |

## Recommendation: Yahoo Finance (yfinance)

**Why it's better:**
- ✅ **100% Free** - No paid tier needed
- ✅ **No API Key** - Works immediately
- ✅ **Unlimited Requests** - No daily limits
- ✅ **More Data** - Includes indices (^VIX, ^GSPC), futures, crypto
- ✅ **Historical Data** - Decades of history
- ✅ **Active Maintenance** - Popular library (30k+ GitHub stars)

**Installation:**
```bash
pip install yfinance
```

**Quick Test:**
```python
from src.data.sources.yahoo_finance_client import YahooFinanceClient

client = YahooFinanceClient()
spy = client.fetch_daily_prices('SPY', start_date='2024-01-01')
print(spy.tail())
```

## Updated Data Sources for MAH-NDSCM

### Macro Economic (FRED) - Free
- CPI, GDP, Unemployment, Interest Rates
- 120 requests/minute
- ✅ Already implemented

### Market Data (Yahoo Finance) - Free  
- **Equities:** SPY, QQQ, ^GSPC, ^DJI
- **Volatility:** ^VIX
- **Commodities:** GLD, GC=F (Gold), CL=F (Oil)
- **Forex:** EURUSD=X, GBPUSD=X
- **Treasuries:** ^TNX (10Y yield)

### News & Sentiment - Free/Existing
- GDELT, Arxiv, Semantic Scholar
- Already integrated

## Total Monthly Cost: $0

By using FRED + Yahoo Finance, your entire data infrastructure is **completely free**!

## Migration from Alpha Vantage

If you already have `alpha_vantage_client.py` code:

```python
# OLD (Alpha Vantage - $50/month)
from src.data.sources.alpha_vantage_client import AlphaVantageClient
client = AlphaVantageClient()

# NEW (Yahoo Finance - FREE)  
from src.data.sources.yahoo_finance_client import YahooFinanceClient
client = YahooFinanceClient()

# Same API! Just replace the import
spy = client.fetch_daily_prices('SPY', start_date='2023-01-01')
```

## Next Steps

1. ✅ Install yfinance: `pip install yfinance`
2. ✅ Use `yahoo_finance_client.py` instead of `alpha_vantage_client.py`
3. ✅ Update backfill script to use Yahoo Finance
4. 💰 Save $50/month!
