#!/usr/bin/env bash
# Set up a fresh GPU machine under ~/work and start its queue. Safe to rerun.
# Runs the Qwen group: experiments that need the external baseline chosen by `baselines`, and the
# checks. The other group (second model, basis fits, sweep, frames) has no link to these.
set -euo pipefail
trap 'echo "SETUP EXIT $? $(date -u)"' EXIT
if [ -e ~/static_direction_kv/runs/confirm ]; then echo "The confirmation machine. Stopping."; exit 1; fi
if pgrep -f "[g]pu/runner.py" > /dev/null; then echo "A queue is already running here."; exit 1; fi
CAP_HOURS=${CAP_HOURS:-15}
mkdir -p ~/work && cd ~/work
date -u; nvidia-smi -L; df -h ~ | tail -1
[ -d sdkv ] || git clone -q https://github.com/samkas125/static_direction_kv sdkv
[ -d RULER ] || git clone -q https://github.com/NVIDIA/RULER
[ -d LongBench ] || git clone -q https://github.com/THUDM/LongBench
git -C RULER checkout -q db43f92ff634bbce1c33d1fb15858aec4bba509a
git -C LongBench checkout -q 2e00731f8d0bff23dc4325161044d0ed8af94c1e
[ -d venv ] || python3 -m venv venv
. venv/bin/activate
pip install -q --upgrade pip
for i in 1 2 3 4 5; do
    pip install -q --timeout 180 --retries 10 torch==2.14.1+cu132 \
        --index-url https://download.pytorch.org/whl/cu132 && break
    echo "torch install attempt $i failed"; sleep 10
done
cd sdkv
git log -1 --format='code %H'
pip install -q -e ".[dev,experiments]" transformers==5.27.1
python -c 'import torch; assert torch.__version__ == "2.14.1+cu132", torch.__version__; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python scripts/fetch_inputs.py --language
python -m pytest -q
Q=~/work/queue; mkdir -p $Q/pending $Q/done
job() {
    [ -e "$Q/done/$1.sh" ] && return
    printf 'set -euo pipefail\nexport PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True\n. ~/work/venv/bin/activate; cd ~/work/sdkv; date -u; git rev-parse HEAD\n%s\n' "$2" > "$Q/pending/$1.sh"
}
wait_data='for i in $(seq 180); do grep -q "BENCH DATA DONE" ~/work/bench_data.log && break; sleep 10; done'
job 010_correctness 'python experiments/correctness/run.py || { touch ~/work/queue/PAUSE; exit 1; }'
job 020_precision 'python experiments/precision/run.py'
job 030_baselines 'python experiments/baselines/run.py'
job 040_ruler "$wait_data
python experiments/ruler/run.py"
job 050_language 'python experiments/language/run.py'
job 060_longbench "$wait_data
python experiments/longbench/run.py"
nohup setsid nice -n 15 bash -c 'python scripts/prepare_benchmarks.py longbench; python scripts/prepare_benchmarks.py ruler; echo "BENCH DATA DONE"' > ~/work/bench_data.log 2>&1 < /dev/null &
nohup setsid python scripts/gpu/runner.py $Q --cap-hours "$CAP_HOURS" > $Q/runner.log 2>&1 < /dev/null &
sleep 5; cat $Q/runner.log
echo "SETUP DONE"
