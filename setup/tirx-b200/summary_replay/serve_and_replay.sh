#!/bin/bash
# Inside the container: start SGLang, wait for it, run replay.py, stop it.
# usage: serve_and_replay.sh <out dir> <model> <replay.py args...>
set -uo pipefail
out=$1 model=$2; shift 2
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
port=30000
python -m sglang.launch_server --model-path "$model" --tp-size 8 --mem-fraction-static 0.8 \
  --max-prefill-tokens 16384 --host 127.0.0.1 --port $port --weight-version default \
  > "$out/sglang.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null' EXIT
ready() { python -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=30)" \
  "http://127.0.0.1:$port/health_generate" >/dev/null 2>&1; }
for i in $(seq 1 180); do
  if ready; then break; fi
  if ! kill -0 $server 2>/dev/null; then echo "SGLang exited"; tail -n 40 "$out/sglang.log"; exit 1; fi
  sleep 10
done
ready || { echo "SGLang not ready"; tail -n 40 "$out/sglang.log"; exit 1; }
echo "SGLang ready $(date -u +%FT%TZ)"
# A failed replay keeps the server up for up to 40 minutes: touching $out/RETRY (after fixing the
# client on Weka) reruns it; finished rows are skipped.
for attempt in 1 2 3 4; do
  python "$here/replay.py" --url "http://127.0.0.1:$port" --out "$out" "$@"
  status=$?
  echo "replay exit $status $(date -u +%FT%TZ)"
  (( status == 0 )) && break
  for i in $(seq 1 80); do [[ -e $out/RETRY ]] && break; sleep 30; done
  [[ -e $out/RETRY ]] || break
  rm -f "$out/RETRY"
done
exit $status
