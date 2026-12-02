#!/usr/bin/env bash
# Run one distinct source-bound calibration arm after the three original arms.
set -euo pipefail

mode=${1:---check}
test "$#" -le 1
case "$mode" in
  --check|--launch) ;;
  *) printf 'usage: %s [--check|--launch]\n' "$0" >&2; exit 2 ;;
esac

base=/mnt/swiftmle/.cache
image=downeyflyfan/downeyflyfan-default-docker:latest
runner=$base/source/localml_scheduler/deployments/run_petfinder_a10g_v511_replay.py
manifest=$base/petfinder_a10g_v511_replay_20261119/manifest.json
expected_runner=fbe333f7832302df847427741c7cef745f0ccc8be852b4289b1f41397c8fdcf6
expected_image=sha256:b41594bf7f7a4c5e6eec896728e2353efaced9d8f831b018294e0dfaff146f51
expected_manifest=fbcdc8e1209337318cfe9cf162697fa468e22202333f8144e581c6f5b27cf143

test "$(sha256sum "$runner" | cut -d' ' -f1)" = "$expected_runner"
test "$(sha256sum "$manifest" | cut -d' ' -f1)" = "$expected_manifest"
test "$(sudo docker image inspect -f '{{.Id}}' "$image")" = "$expected_image"
# The virtual environment is created inside the pinned image. Its Python link
# targets the image's interpreter and is intentionally unresolved on the host.
test -L "$base/source/.venv/bin/python"
test "$(readlink "$base/source/.venv/bin/python")" = /usr/bin/python3.14
test -f "$base/data/petfinder/public/train.csv"
test -d "$base/data/petfinder/public/train"
test -d "$base/model_cache/torch"
test -d "$base/model_cache/huggingface"
test "$(sudo docker ps -q | wc -l)" -eq 0
test "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc '0-9')" -lt 512
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')" = GPU-09652478-103e-8be6-2b52-7943f78ba7a3
awk '/MemAvailable:/ { if ($2 < 12000000) exit 1 }' /proc/meminfo
test "$(df -BG --output=avail "$base" | tail -1 | tr -dc '0-9')" -gt 100

python3 - "$base" "$expected_image" "$expected_manifest" <<'PY'
import json, pathlib, subprocess, sys
base, image, manifest = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
for arm, stamp, runner in (
    ('serial', '20261120_052425', '1d76e65a80b6e655b9a0ef622bc15bf21c4662bade984290dd67905a14fbb18d'),
    ('baseline', '20261120_072559', 'fb399e614c0e9a16188dfc2fec6a3c38edb1d7dddb35d0a53a0c03fe2c976482'),
    ('v511', '20261120_091215', 'fb399e614c0e9a16188dfc2fec6a3c38edb1d7dddb35d0a53a0c03fe2c976482'),
):
    root = base / 'runs' / f'petfinder_a10g_{arm}_{stamp}'
    result = json.loads((root / 'result.json').read_text())
    events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
    starts = [row['node_id'] for row in events if row['kind'] == 'candidate_started']
    ends = [row['node_id'] for row in events if row['kind'] == 'candidate_finished']
    if (result['arm'] != arm or result['runner_sha256'] != runner
            or result['manifest_sha256'] != manifest
            or not (len(starts) == len(ends) == 50) or len(set(starts)) != 50
            or set(starts) != set(ends)):
        raise RuntimeError(f'{arm}: completed 50-node predecessor gate failed')
    name = f'swiftmle-v511-a10g-petfinder-{arm}-{stamp}'
    state = subprocess.run(['sudo', 'docker', 'inspect', name,
                            '--format', '{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}} {{.Image}}'],
                           check=True, capture_output=True, text=True).stdout.strip()
    if state != f'exited 0 false {image}':
        raise RuntimeError(f'{arm}: predecessor Docker state changed: {state}')
print('PREDECESSOR_THREE_ARM_GATE_OK', flush=True)
PY

printf 'CALIBRATED_PREFLIGHT_OK at=%s\n' "$(date -u +%FT%TZ)"
if [[ "$mode" == --check ]]; then
  exit 0
fi

stamp=$(date -u +%Y%m%d_%H%M%S)
name=swiftmle-v511-a10g-petfinder-v511_calibrated-$stamp
out=/work/runs/petfinder_a10g_v511_calibrated_$stamp
cache=$base/model_cache_v511_calibrated_$stamp
test ! -e "$base/runs/petfinder_a10g_v511_calibrated_$stamp"
test ! -e "$cache"
mkdir -p "$cache"
rsync -a "$base/model_cache/" "$cache/"
test -d "$cache/torch" && test -d "$cache/huggingface"
test "$(sudo docker ps -q | wc -l)" -eq 0
test "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0

id=$(sudo docker run -d --name "$name" --label owner=yufanwang \
    --label campaign=v511-a10g-petfinder-calibrated --pull never \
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
    --manifest /work/replay/manifest.json --agent mlmaster --arm v511_calibrated \
    --public-data /work/data/petfinder/public --shared-cache /work/cache \
    --output "$out" --python /work/source/.venv/bin/python \
    --serial-result /work/runs/petfinder_a10g_serial_20261120_052425/result.json)
printf 'CALIBRATED_ARM_STARTED name=%s id=%s output=%s at=%s\n' "$name" "$id" "$out" "$(date -u +%FT%TZ)"
sudo docker wait "$name" >/dev/null
test "$(sudo docker inspect -f '{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}' "$name")" = 'exited 0 false'
python3 - "$base/runs/petfinder_a10g_v511_calibrated_$stamp" <<'PY'
import collections, json, pathlib, sys
root = pathlib.Path(sys.argv[1]); result = json.loads((root / 'result.json').read_text())
events = [json.loads(line) for line in (root / 'events.jsonl').read_text().splitlines()]
starts = [row['node_id'] for row in events if row['kind'] == 'candidate_started']
ends = [row['node_id'] for row in events if row['kind'] == 'candidate_finished']
decisions = collections.Counter(row['decision']['reason'] for row in events
                                if row['kind'] == 'v511_admission')
policy = json.loads((root / 'v511_policy.json').read_text())
assert result['arm'] == 'v511_calibrated'
assert len(starts) == len(ends) == len(result['candidates']) == 50
assert len(set(starts)) == 50 and set(starts) == set(ends)
assert policy['trusted_reservations_supplied'] is True
assert decisions['source_bound_fit'] > 0
print(json.dumps({'verified_arm': 'v511_calibrated',
                  'makespan_seconds': result['makespan_seconds'],
                  'decisions': dict(decisions)}, sort_keys=True), flush=True)
PY
printf 'CALIBRATED_ARM_COMPLETE at=%s\n' "$(date -u +%FT%TZ)"
