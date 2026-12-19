#!/usr/bin/env bash
# lesion-lens launcher - starts full stack on one URL

set -e

cd "$(dirname "$0")"

echo "🚀 Starting Lesion Lens full stack..."

# Check if model exists, run smoke if not
if [ ! -f "backend/checkpoints/best.pt" ] && [ ! -f "backend/checkpoints/smoke.pt" ]; then
    echo "📦 No checkpoint found — running smoke test (2-epoch synthetic)..."
    make smoke
fi

# Start backend in background
echo "🔧 Starting API on :8000..."
make serve > /tmp/lesion-lens-api.log 2>&1 &
API_PID=$!

# Wait for API to be ready
for i in {1..15}; do
    if curl -s http://localhost:8000/health | grep -q '"status"'; then
        echo "✅ API ready"
        break
    fi
    sleep 1
done

# Start frontend (blocks, proxies /api to :8000)
echo "🌐 Starting Frontend on :5173 (proxies /api → :8000)..."
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🎯 MASTER URL: http://localhost:5173"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Trap cleanup
trap "kill $API_PID 2>/dev/null; echo 'Stopped.'" EXIT

make web