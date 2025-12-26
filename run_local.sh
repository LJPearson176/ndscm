#!/bin/bash
# Source environment variables
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

echo "🚀 Launching N-DSCM Local Mission Control..."
echo "📊 Dashboard Port: 8501"

# Run Streamlit
./venv/bin/streamlit run dashboard.py
