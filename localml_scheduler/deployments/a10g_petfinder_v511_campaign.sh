#!/usr/bin/env bash
# Resume the fixed-code A10G timing comparison only after exact serial completion.
set -euo pipefail

base=/mnt/swiftmle/.cache
image=downeyflyfan/downeyflyfan-default-docker:latest
serial_name=swiftmle-v511-a10g-petfinder-serial-20261120_052425
serial_root=$base/runs/petfinder_a10g_serial_20261120_052425
runner=$base/source/localml_scheduler/deployments/run_petfinder_a10g_v511_replay.py
manifest=$base/petfinder_a10g_v511_replay_20261119/manifest.json

gate_sources() {
  test "$(sha256sum "$runner" | cut -d' ' -f1)" = 1d76e65a80b6e655b9a0ef622bc15bf21c4662bade984290dd67905a14fbb18d
  test "$(sha256sum "$manifest" | cut -d' ' -f1)" = fbcdc8e1209337318cfe9cf162697fa468e22202333f8144e581c6f5b27cf143
  test "$(sudo docker image inspect -f '{{.Id}}' "$image")" = sha256:b41594bf7f7a4c5e6eec896728e2353efaced9d8f831b018294e0dfaff146f51
}

verify_result() {
  local arm=$1 root=$2 container=$3
  test "$(sudo docker inspect -f '{{.State.Status}}' "$container")" = exited
  test "$(sudo docker inspect -f '{{.State.ExitCode}}' "$container")" = 0
  test "$(sudo docker inspect -f '{{.State.OOMKilled}}' "$container")" = false
  python3 - "$root" "$arm" <<'PY'
import json, pathlib, sys
root, arm = pathlib.Path(sys.argv[1]), sys.argv[2]
result = json.loads((root / 'result.json').read_text())
events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
starts = [e['node_id'] for e in events if e['kind'] == 'candidate_started']
ends = [e['node_id'] for e in events if e['kind'] == 'candidate_finished']
assert result['arm'] == arm
assert len(starts) == len(ends) == len(result['candidates']) == 50
assert len(set(starts)) == 50 and set(starts) == set(ends)
assert set(starts) == {row['node_id'] for row in result['candidates']}
assert [row['step'] for row in result['candidates']] == list(range(1, 51))
assert result['makespan_seconds'] > 0
print(json.dumps({'verified_arm': arm, 'makespan_seconds': result['makespan_seconds'],
                  'terminals': len(ends)}, sort_keys=True), flush=True)
PY
}

idle_gate() {
  test "$(sudo docker ps -q | wc -l)" -eq 0
  test "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0
  test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc '0-9')" -lt 512
  awk '/MemAvailable:/ { if ($2 < 12000000) exit 1 }' /proc/meminfo
  test "$(df -BG --output=avail "$base" | tail -1 | tr -dc '0-9')" -gt 100
}

launch_arm() {
  local arm=$1 cache=$2 stamp name out id
  gate_sources
  idle_gate
  stamp=$(date -u +%Y%m%d_%H%M%S)
  name=swiftmle-v511-a10g-petfinder-$arm-$stamp
  out=/work/runs/petfinder_a10g_${arm}_$stamp
  test ! -e "$base/runs/petfinder_a10g_${arm}_$stamp"
  id=$(sudo docker run -d --name "$name" --label owner=yufanwang \
    --label campaign=v511-a10g-petfinder-replay --pull never \
    --gpus all --network host --cpus 4 --memory 13g --pids-limit 1024 \
    --shm-size 1g --ulimit core=0:0 --read-only \
    --tmpfs /tmp:rw,nosuid,nodev,mode=1777,size=1g \
    -v "$base/source:/work/source:ro" \
    -v "$base/petfinder_a10g_v511_replay_20261119:/work/replay:ro" \
    -v "$base/data/petfinder/public:/work/data/petfinder/public:ro" \
    -v "$cache:/work/cache:rw" -v "$base/runs:/work/runs:rw" \
    -w /work/runs -e PYTHONPATH=/work/source -e PYTHONDONTWRITEBYTECODE=1 \
    -e HOME=/work/cache/home -e XDG_CACHE_HOME=/work/cache/xdg \
    -e HF_HOME=/work/cache/huggingface -e TORCH_HOME=/work/cache/torch \
    "$image" /work/source/.venv/bin/python -u \
    -m localml_scheduler.deployments.run_petfinder_a10g_v511_replay \
    --manifest /work/replay/manifest.json --agent mlmaster --arm "$arm" \
    --public-data /work/data/petfinder/public --shared-cache /work/cache \
    --output "$out" --python /work/source/.venv/bin/python \
    --serial-result /work/runs/petfinder_a10g_serial_20261120_052425/result.json)
  printf 'ARM_STARTED arm=%s name=%s id=%s output=%s at=%s\n' "$arm" "$name" "$id" "$out" "$(date -u +%FT%TZ)"
  sudo docker wait "$name" >/dev/null
  verify_result "$arm" "$base/runs/petfinder_a10g_${arm}_$stamp" "$name"
}

printf 'WAIT_SERIAL at=%s\n' "$(date -u +%FT%TZ)"
gate_sources
sudo docker wait "$serial_name" >/dev/null
verify_result serial "$serial_root" "$serial_name"
idle_gate

# Both timed arms begin from the same post-calibration public model cache.
for arm in baseline v511; do
  target=$base/model_cache_$arm
  test ! -e "$target"
  mkdir -p "$target"
  rsync -a "$base/model_cache/" "$target/"
  test -d "$target/torch" && test -d "$target/huggingface"
done
printf 'MATCHED_MODEL_CACHES_READY at=%s\n' "$(date -u +%FT%TZ)"
launch_arm baseline "$base/model_cache_baseline"
launch_arm v511 "$base/model_cache_v511"
printf 'ALL_ARMS_COMPLETE at=%s\n' "$(date -u +%FT%TZ)"
