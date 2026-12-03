Install the Root server in a separate Python environment.

```sh
python -m pip install "sglang==0.5.22"
```

```sh
python -m sglang.launch_server \
  --model-path "$PMM_MODEL_DIR" \
  --served-model-name Qwen/Qwen3.5-9B \
  --tensor-parallel-size 1 \
  --context-length 65538 \
  --max-running-requests 16 \
  --mem-fraction-static 0.7 \
  --port 30000
```

For PMM-4B, use the local PMM-4B directory for `PMM_MODEL_DIR` and PMM's `--root-model` option, and set `--served-model-name Qwen/Qwen3.5-4B` to label the service.

```sh
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.8 \
  --port 8000
```

```sh
vllm serve Qwen/Qwen3.8-27B --port 8001
```
