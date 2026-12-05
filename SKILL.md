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
If not logged in, ask the user to run `colab login` in their local terminal and enter their API Key (never ask the user to paste the API key in chat; no Broker URL is needed because it is preconfigured).

## Standard GPU Lifecycle
When only a single session is active, `-s <session>` can be omitted.

### 1. Allocate GPU/TPU (Standard RAM vs High-RAM)
- `CPU`, `T4`, or `L4` for light/medium jobs (default wait 125s).
- `G4` (~96 GB VRAM), `A100`, or `H100` for heavy training (default auto-queue wait is **10 minutes / `600s`**, customizable with `--wait fast|normal|long|persist` or `--wait 5m|15m|30m`).
- **Standard RAM vs High-RAM (`--high-mem`):**
  - By default (omitting `--high-mem`), `CPU`, `T4`, `A100`, `G4`, and `H100` launch with **Standard RAM** (lower CU burn).
  - Add `--high-mem` (supported on `colab new`, `colab run`, and `colab submit`) whenever the workload needs extra system RAM (`CPU`, `T4`, `A100`, `G4`, `H100`).
  - `L4`, `v5e1`, and `v6e1` only have a single High-RAM shape on Colab by default.
```bash
colab new -s <project-job> --gpu T4 --json
```
With High-RAM when needed:
```bash
colab new -s <project-job> --gpu A100 --high-mem --json
```
If `A100`/`H100` still returns `503` after waiting, increase `--wait 20m` or fall back to `G4` or `L4`.

### 2. Install packages and upload code (`<= 50 MB`)
Install Python dependencies:
```bash
colab install -s <project-job> -r ./requirements.txt
```
Upload local code/config:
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

### 3. Run short commands and scripts (`< 5 min`)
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
colab exec -s <project-job> -f ./notebook.ipynb --output ./notebook_executed.ipynb --timeout 1800
```
Or run one-shot with automatic GPU cleanup:
```bash
colab run --gpu T4 --output ./notebook_executed.ipynb ./notebook.ipynb
```

### 5. Run overnight unattended jobs (user can shut down PC -> auto-keepalive -> auto-save to 30 TB Google Drive)
Submit a `.py` script or `.ipynb` notebook to run overnight with automatic Google Drive link archival and optional `--auto-stop`:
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
Or immediately push any output file/directory (checkpoints, `.ipynb`, data) from an active session straight to the 30 TB Google Drive vault and get a public download link:
```bash
colab save -s <project-job> /content/checkpoints/best.pt /content/result.ipynb --label run-v1
```
List all previously saved Google Drive links:
```bash
colab artifacts
```

### 6. Run long training scripts (`> 5 min`) manually in background (`nohup`)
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

### 6. Retrieve results BEFORE stopping (Colab `/content` is ephemeral!)
Download small artifacts (`<= 50 MB`: logs, `metrics.json`, plots, `.ipynb`):
```bash
colab download -s <project-job> /content/metrics.json ./metrics.json
```
Download heavy checkpoints/weights (`> 50 MB`, e.g. 1-7 GB) directly from Colab:
```bash
colab download -s <project-job> /content/best.pt ./best.pt --direct
```

### 7. MANDATORY Cleanup - always stop the session after saving artifacts
```bash
colab stop -s <project-job>
```
Verify no lingering sessions remain:
```bash
colab sessions
```
