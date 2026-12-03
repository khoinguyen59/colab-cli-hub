---
name: colab-cli-hub
description: Run remote GPU/TPU workloads on Google Colab via `colab` CLI or `colab-mcp` using a Broker API Key (no local OAuth JSON or browser needed). Use whenever a task requires remote GPU training, evaluation, inference, or heavy compute.
---

# Colab CLI Hub — AI Agent Operating Skill

Use the `colab` CLI (or `colab-mcp` tools) to run remote GPU/TPU jobs cleanly and safely.

## Prerequisites Check
1. Always start by checking quota, allowed GPUs, and any existing active sessions:
   ```bash
   colab status --json
   ```
   If not logged in, ask the user to run `colab login` in their local terminal and enter their API Key (never ask the user to paste the API key in chat; no Broker URL is needed — it is preconfigured).

## Standard GPU Lifecycle
1. **Allocate GPU** (prefer `L4` or `T4` for medium jobs; `G4` (~96 GB VRAM) or `A100` for heavy training):
   ```bash
   colab new -s <project-job> -g L4 --json
   ```
   *Note:* Paid GPUs (`L4`, `G4`, `A100`) may take 60–120 seconds to warm up; do not abort prematurely. If `A100`/`H100` returns `503` (Google capacity shortage), fall back to `G4` or `L4`.

2. **Upload code/configs (`<= 50 MB`):**
   ```bash
   colab push -s <project-job> ./train.py /content/train.py
   ```
   *Rule:* NEVER use `colab push` for datasets `> 50 MB`. Instead download directly inside Colab:
   - Google Drive public link: `colab run -s <project-job> "pip install -q gdown && gdown --fuzzy '<URL>' -O /content/data.zip"`
   - HuggingFace Hub: `colab run -s <project-job> "pip install -q huggingface_hub && HF_TOKEN=... hf download ..."`

3. **Run short commands (`< 5 min`) directly:**
   ```bash
   colab run -s <project-job> "nvidia-smi"
   colab exec -s <project-job> -f ./quick_eval.py --timeout 300
   ```

4. **Run `.ipynb` notebooks and save executed output notebook:**
   ```bash
   colab push -s <project-job> ./notebook.ipynb /content/notebook.ipynb
   colab run -s <project-job> "nohup jupyter nbconvert --to notebook --execute /content/notebook.ipynb --output /content/notebook_executed.ipynb --ExecutePreprocessor.timeout=-1 > /content/nb.log 2>&1 < /dev/null & echo PID=\$!"
   # When done, pull executed notebook back (add --direct if > 50 MB):
   colab pull -s <project-job> /content/notebook_executed.ipynb ./notebook_executed.ipynb
   ```

5. **Run long training scripts (`> 5 min`) in background (`nohup`):**
   ```bash
   colab run -s <project-job> "nohup python /content/train.py > /content/train.log 2>&1 < /dev/null & echo PID=\$!"
   ```
   Then monitor periodically with:
   ```bash
   colab run -s <project-job> "tail -n 30 /content/train.log"
   colab keepalive -s <project-job>
   ```

6. **Retrieve results BEFORE stopping (Colab `/content` is ephemeral!):**
   - Small files (`<= 50 MB`: logs, `metrics.json`, plots, `.ipynb`):
     ```bash
     colab pull -s <project-job> /content/metrics.json ./metrics.json
     ```
   - Heavy checkpoints/weights (`> 50 MB`, e.g., `1–7 GB`):
     ```bash
     colab pull -s <project-job> /content/best.pt ./best.pt --direct
     ```
     (Or upload checkpoints per epoch directly from Colab to the user's HuggingFace Private repo.)

7. **MANDATORY Cleanup — always stop the session after saving artifacts:**
   ```bash
   colab stop -s <project-job>
   ```
   Verify `colab list` shows no lingering sessions you created so no Compute Units are wasted.
