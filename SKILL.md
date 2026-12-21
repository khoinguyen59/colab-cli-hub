---
name: colab-cli-hub
description: Run remote GPU/TPU workloads on Google Colab via the `colab` CLI (official `google-colab-cli` syntax) or `colab-mcp` using a Broker API Key. Use whenever a task requires remote GPU training, notebook execution, evaluation, or inference.
---

# Colab CLI Hub - AI Agent Operating Skill

Use the `colab` CLI (matching official `google-colab-cli` syntax) or `colab-mcp` tools to run remote GPU/TPU jobs cleanly and safely.

## Prerequisites Check
Always start by checking quota, allowed GPUs/TPUs, and existing active sessions:
```bash
colab status --json
```
Or check Compute Units details:
```bash
colab usage --json
```
If not logged in, ask the user to run `colab login` in their local terminal and enter their API Key (never ask the user to paste the API key in chat; primary Broker URL `https://nguyentrongkhoi.cv` is preconfigured with automatic failover from v1.4.0+). If an older CLI install hits a TLS/network timeout, upgrade with `pip install --upgrade git+https://github.com/khoinguyen59/colab-cli-hub.git` or set `COLAB_HUB_URL="https://nguyentrongkhoi.cv"`. When probing broker health manually, use `GET /api/health` (not `/health`).

## Standard GPU Lifecycle
When only a single session is active, `-s <session>` can be omitted.

### 1. Choose Hardware and Allocate GPU/TPU (`--high-mem` is Optional)
- **Optional `--high-mem`:** Omitting `--high-mem` launches **Standard RAM** (saves 35-50% CU on `CPU`/`T4`). Add `--high-mem` (supported on `colab new`, `colab run`, `colab submit`) ONLY when the workload needs extra system RAM (CPU OOM / large in-memory datasets). `L4`, `v5e1`, and `v6e1` always come with High-RAM by default.
- **Hardware Specs & Measured CU/hr Rates:**
  - `CPU`: Standard `~12.7 GB` RAM / 2 vCPU (`~0.08 CU/hr`) | `--high-mem` `~51 GB` RAM / 8 vCPU (`~0.14-0.16 CU/hr`) -> dataset download/unzip, FFmpeg, Pandas/Polars preprocessing.
  - `T4` (`sm_75`, `15 GB` VRAM, FP16 only, no BF16/FA2): Standard `~12.7 GB` RAM (`~1.15-1.32 CU/hr`) | `--high-mem` `~51 GB` RAM (`~1.87-1.94 CU/hr`) -> quick debugging, syntax/pipeline smoke tests, small inference.
  - `L4` (`sm_89`, `22.5-24 GB` VRAM, BF16/FP8/FA2): `~53 GB` RAM always High-RAM (`~2.33-2.73 CU/hr`) -> **best value for 80% of tasks** (YOLO/ViT/UNet, 7B-8B QLoRA, fast evaluation, SDXL).
  - `A100` (`sm_80`, `40 GB` or `80 GB` HBM2e, BF16/TF32/FA2): Standard `~83.5 GB` RAM (`~8.88-10.05 CU/hr`) | `--high-mem` `~167 GB` RAM (`~11.2-13.0 CU/hr`) -> **best compatibility & stability** for research repos, custom CUDA extensions (`mmcv`, `mmdetection`, `xformers`, `DeepSpeed`), 7B-14B training, 3D medical segmentation.
  - `G4` (`sm_120`, RTX PRO 6000 Blackwell, **`96 GB` GDDR7 VRAM** + 188 RT Cores): `~96-170+ GB` RAM (`~6.73-11.20 CU/hr`) -> **largest VRAM** for 32B-70B QLoRA/inference, long context (`32k-128k`), heavy video/image generation (Flux, Wan, CogVideoX, ComfyUI), Blender Cycles 3D rendering. Avoid legacy `cu118/cu121` wheels.
  - `H100` (`sm_90`, `80 GB` HBM3 `3.35 TB/s`, BF16/FP8/FA3): `~167+ GB` RAM (`~11.20-12.35 CU/hr`, peak `15-18 CU/hr`) -> **fastest raw training throughput** (`2x-3x` A100) for long full fine-tuning / pre-training of large LLMs, VLAs, Diffusion with large batches. Avoid if CPU-bound or small batch.
  - `TPU v5e1` (`16 GB` HBM, `~47 GB` RAM, `~2.00-2.92 CU/hr`) / `TPU v6e1` (`32 GB` HBM, `~173 GB` RAM, `~4.08-4.50 CU/hr`) -> **ONLY for JAX/Flax, TensorFlow TPU, or PyTorch XLA** (never standard `torch.cuda`).
- **Auto-queue wait (`--wait`):** `A100`, `H100`, `G4` automatically race multiple accounts continuously for **10 minutes (`600s`)** by default (`125s` for others). Override with `--wait fast|normal|long|persist` or `--wait 5m|15m|30m`.
```bash
colab new -s <project-job> --gpu L4 --json
```
With optional High-RAM when dataset/dataloader needs extra system RAM:
```bash
colab new -s <project-job> --gpu A100 --high-mem --json
```
If `A100`/`H100` still returns `503` after waiting, increase `--wait 20m` or fall back to `G4` or `L4`.

### 2. Live Colab Environment Versions & Package Installation
Current Colab GPU runtime ships with:
- `Ubuntu 24.04.4 LTS` (`gcc 13.3.0`, `/content` disk `~235 GB`), `Python 3.13.16`, `uv 0.13.4`, `pip 26.2.2`
- `NVIDIA Driver 580.82.07`, `CUDA 13.0` (`nvcc V13.0.88`), `cuDNN 9.28`
- `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `torchaudio 2.11.0+cu130`, `triton 3.8.0`
- `tensorflow 2.21.0`, `jax 0.11.1`, `transformers 5.24.0`, `numpy 2.4.6`, `scipy 1.16.3`, `pandas 2.2.3`, `scikit-learn 1.6.1`, `opencv-python 4.14.0`

**Compatibility Rules:**
- Keep Colab's preinstalled PyTorch (`torch 2.14.1+cu130`) whenever possible; NEVER downgrade to `cu118`/`cu121` on `G4` (Blackwell `sm_120`).
- If a legacy repo requires Python 3.10/3.11 or NumPy 1.x, create an isolated `uv` venv in `/content/venv` (`uv venv --python 3.11 /content/venv`).

Install Python dependencies:
```bash
colab install -s <project-job> -r ./requirements.txt
```
Upload local code/config (`<= 50 MB`):
```bash
colab upload -s <project-job> ./train.py /content/train.py
```
*Rule:* NEVER use `colab upload` for datasets `> 50 MB`. Download directly inside Colab:
- Google Drive public link:
```bash
colab exec -s <project-job> --shell "pip install -q gdown && gdown --fuzzy '<URL>' -O /content/data.zip"
```
- HuggingFace Hub:
```bash
colab exec -s <project-job> --shell "pip install -q huggingface_hub && HF_TOKEN=... hf download ..."
```

### 3. Run short commands and scripts (`< 10 min`)
*Important:* Synchronous `colab exec` connections can be dropped by the HTTP proxy after `20 min (1200s)`. For any job longer than `10-15 min`, ALWAYS use `colab submit` (Section 5) or `nohup` (Section 6).
Check GPU with bash shell:
```bash
colab exec -s <project-job> --shell "nvidia-smi"
```
Run a local Python script:
```bash
colab exec -s <project-job> -f ./quick_eval.py --timeout 300
```
Or run one-shot (auto-provision -> run -> auto-stop):
```bash
colab run --gpu T4 ./quick_eval.py --batch-size 32
```

### 4. Run `.ipynb` notebooks and download executed notebook
Execute all cells in-kernel and automatically download the executed `.ipynb` with full outputs:
```bash
colab exec -s <project-job> -f ./notebook.ipynb --output ./notebook_executed.ipynb --timeout 900
```
Or run one-shot with automatic GPU cleanup:
```bash
colab run --gpu T4 --output ./notebook_executed.ipynb ./notebook.ipynb
```

### 5. Run overnight / long jobs (`> 15 min`, auto-keepalive -> auto-save to 60 TB Google Drive)
Submit a `.py` script or `.ipynb` notebook to run unattended (user can close laptop) with automatic Google Drive link archival and optional `--auto-stop`:
```bash
colab submit --gpu L4 -s <project-job> -f ./train.py --save /content/checkpoints /content/metrics.json --sync-every 30 --auto-stop
```
Check overnight job status, recent logs, and Google Drive download links:
```bash
colab jobs
```
Inspect a specific job and its saved Google Drive file links:
```bash
colab jobs <job_id>
```
Or immediately push any output file/directory (checkpoints, `.ipynb`, data) from an active session straight to the 60 TB Google Drive vault and get a public download link:
```bash
colab save -s <project-job> /content/checkpoints/best.pt /content/result.ipynb --label run-v1
```
List all previously saved Google Drive links:
```bash
colab artifacts
```

### 6. Run long training scripts manually in background (`nohup`)
Start background job:
```bash
colab exec -s <project-job> --shell "nohup python3 /content/train.py > /content/train.log 2>&1 < /dev/null & echo PID=\$!"
```
Check training log:
```bash
colab exec -s <project-job> --shell "tail -n 30 /content/train.log"
```
List files on Colab:
```bash
colab ls -s <project-job> /content
```
Keep session alive periodically:
```bash
colab keepalive -s <project-job>
```

### 7. Retrieve results BEFORE stopping (Colab `/content` is ephemeral!)
Download small artifacts (`<= 50 MB`: logs, `metrics.json`, plots, `.ipynb`):
```bash
colab download -s <project-job> /content/metrics.json ./metrics.json
```
Download heavy checkpoints/weights (`> 50 MB`, e.g. 1-7 GB) directly from Colab:
```bash
colab download -s <project-job> /content/best.pt ./best.pt --direct
```

### 8. MANDATORY Cleanup - always stop the session after saving artifacts
```bash
colab stop -s <project-job>
```
Verify no lingering sessions remain:
```bash
colab sessions
```
