#!/bin/bash
set -e

echo "============================================"
echo "  Aether AI — Starting up"
echo "============================================"

echo "[1/3] Waiting for Ollama to be ready..."
until curl -sf http://ollama:11434/api/tags > /dev/null 2>&1; do
    echo "  Ollama not ready yet, retrying in 3s..."
    sleep 3
done
echo "  ✓ Ollama is up."

echo "[2/3] Checking / pulling Ollama models..."

pull_if_missing() {
    MODEL=$1
    if curl -sf http://ollama:11434/api/tags | grep -q "\"$MODEL\""; then
        echo "  ✓ $MODEL already present."
    else
        echo "  Pulling $MODEL — this may take a while on first run..."
        curl -s -X POST http://ollama:11434/api/pull \
            -H "Content-Type: application/json" \
            -d "{\"name\": \"$MODEL\", \"stream\": false}" \
            | tail -c 100
        echo ""
        echo "  ✓ $MODEL pulled."
    fi
}

pull_if_missing "nomic-embed-text"
pull_if_missing "llava:13b"

echo "[3/3] Starting Aether AI Streamlit app..."
exec streamlit run core.py \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false