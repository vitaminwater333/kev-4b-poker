#!/bin/bash
# On the pod: serve the trained checkpoint as a System One endpoint on 127.0.0.1:8009 (reached from the VPS via an SSH tunnel).
cd /workspace/poker/kev; export PATH=$HOME/.local/bin:$PATH
uv sync --extra serve 2>&1 | tail -1
RUN=${1:-/workspace/poker/runs/kev4b-half}
setsid nohup uv run --extra serve python -m kev.serve --run $RUN --port 8009 > /workspace/poker/results/serve.log 2>&1 < /dev/null &
for i in $(seq 1 60); do curl -s -m 3 http://127.0.0.1:8009/v1/models >/dev/null && { echo "model server up"; exit 0; }; sleep 5; done; echo "model server did not come up"; tail -5 /workspace/poker/results/serve.log
