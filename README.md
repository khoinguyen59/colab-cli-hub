# Colab CLI Hub

Điều khiển **Google Colab GPU/TPU (`T4`, `L4`, `G4`, `A100`, `H100`, `v5e1`, `v6e1`, `CPU`)** trực tiếp từ terminal hoặc từ các **AI Coding Agents** (Antigravity, Claude Code, Cursor, Codex, Windsurf...) theo đúng bộ lệnh chuẩn của **`google-colab-cli`** - chỉ cần **1 API Key**, **không cần mở trình duyệt, không cần cấu hình Google OAuth JSON**.

- **Không phụ thuộc thư viện ngoài** (chỉ dùng Python chuẩn `>= 3.10`).
- **Giữ nguyên cú pháp `google-colab-cli`:** `new`, `sessions`, `status`, `usage`, `exec`, `run`, `repl`, `install`, `ls`, `upload`, `download`, `rm`, `edit`, `stop`, `version` *(khi chỉ có 1 phiên đang chạy có thể bỏ `-s`)*.
- **Đua song song liên tục cho GPU khan hiếm:** với `A100`, `H100`, `G4`, hệ thống tự động xếp hàng liên tục trên nhiều tài khoản cùng lúc tối đa **10 phút (`10m`)**, giữ cố định mã xếp hàng (`nbh`), tài khoản nào có máy trước sẽ lấy ngay và dừng các tài khoản còn lại (có thể tùy chỉnh thời gian bằng `--wait`).
- **Tích hợp sẵn cho AI Agent:** kèm `SKILL.md`, `AGENTS.md` và **MCP Server (`colab-mcp`)**.
- **Hỗ trợ file nặng hàng GB:** tải checkpoint/notebook kết quả `> 50 MB` trực tiếp từ Colab về máy (`colab download --direct`) không đi qua máy chủ trung gian.

---

## 1. Cài đặt và Đăng nhập

### Yêu cầu
- Python `>= 3.10` (Windows, macOS hoặc Linux).
- Một **API Key (`ck_live_...`)** do quản trị viên cấp.

### Cài đặt trực tiếp từ GitHub
```bash
pip install git+https://github.com/khoinguyen59/colab-cli-hub.git
```

### Cập nhật lên phiên bản mới nhất
```bash
pip install --upgrade git+https://github.com/khoinguyen59/colab-cli-hub.git
```

### Đăng nhập 1 lần (chỉ cần nhập API Key)
Gõ lệnh `colab login` rồi nhấn **Enter**, hệ thống sẽ tự xuống dòng hỏi riêng `Nhập API Key:` *(ẩn ký tự)* - dán key vào và nhấn **Enter** là dùng ngay:
```bash
colab login
```

Kết quả mẫu sau khi nhập Key:
```text
Nhập API Key: ********
Đăng nhập thành công! Đã lưu cấu hình tại: ~/.colab-hub/config.json
  Key:                nhom-vla (k_nhom_vla_xxxxxx)
  CU đã dùng:         0.00 / 100.00 CU
  GPU/TPU cho phép:   T4, L4, G4
  Giới hạn song song: 2 phiên
```

### Đăng xuất hoặc đổi API Key
```bash
colab logout
```

*(Trong CI/CD tự động, có thể đặt biến môi trường `COLAB_HUB_KEY="ck_live_..."` thay cho `colab login`.)*

---

## 2. Quản lý phiên và Hạn mức (`usage`, `status`, `new`, `sessions`, `keepalive`, `stop`)

Mọi lệnh đều hỗ trợ cờ `--json` để xuất JSON chuẩn cho script hoặc AI Agent. Khi chỉ có **1 phiên đang hoạt động**, bạn có thể **bỏ qua `-s <tên_phiên>`**.

### Xem hạn mức Compute Units (CU)
```bash
colab usage
```

### Xem tổng quan tài khoản và phiên đang chạy
```bash
colab status
```

### Xem chi tiết 1 phiên cụ thể
```bash
colab status -s train1
```

### Bật CPU thường (Standard RAM - mặc định khi không truyền `--gpu`)
```bash
colab new -s cpu1
```

### Bật CPU High-RAM (`--high-mem`)
```bash
colab new -s cpu1 --high-mem
```

### Bật GPU T4 Standard RAM (tiết kiệm CU nhất)
```bash
colab new -s train1 --gpu T4
```

### Bật GPU T4 High-RAM (`--high-mem`)
```bash
colab new -s train1 --gpu T4 --high-mem
```

### Bật GPU L4 (24 GB VRAM - mặc định sẵn High-RAM)
```bash
colab new -s train1 --gpu L4
```

### Bật GPU G4 (RTX PRO 6000 Blackwell ~96 GB VRAM - mặc định treo chờ 10 phút)
```bash
colab new -s train1 --gpu G4
```

### Bật GPU A100 Standard RAM (mặc định treo chờ 10 phút)
```bash
colab new -s train1 --gpu A100
```

### Bật GPU A100 High-RAM (`--high-mem`)
```bash
colab new -s train1 --gpu A100 --high-mem
```

### Bật GPU H100 Standard RAM (mặc định treo chờ 10 phút)
```bash
colab new -s train1 --gpu H100
```

### Bật GPU H100 High-RAM (`--high-mem`)
```bash
colab new -s train1 --gpu H100 --high-mem
```

### Bật TPU v5e1 (mặc định sẵn High-RAM)
```bash
colab new -s tpu1 --tpu v5e1
```

### Tùy chọn RAM thường và High-RAM (`--high-mem`)
Cờ `--high-mem` là **tùy chọn không bắt buộc** (bật hoặc tắt tùy nhu cầu, dùng được trên cả `colab new`, `colab run` và `colab submit`):
- **Không truyền `--high-mem` (mặc định):** chạy chế độ **Standard RAM** để tiết kiệm Compute Units.
- **Thêm `--high-mem`:** yêu cầu máy **High-RAM** (tăng mạnh RAM hệ thống cho `CPU`, `T4`, `A100`, `G4`, `H100`).
- **Riêng `L4`, `v5e1`, `v6e1`:** Google Colab chỉ có 1 cấu hình High-RAM mặc định nên không cần truyền thêm `--high-mem`.

*(Xem bảng chi tiết mức RAM trước và sau khi bật `--high-mem`, chi phí CU/giờ và cách chọn GPU ở **Mục 3** bên dưới.)*

### Tùy chỉnh thời gian treo chờ cấp GPU (`--wait`)
Mặc định `A100`, `H100`, `G4` tự treo chờ và thử lại tối đa **10 phút (`600s`)**, các loại khác (`CPU`, `T4`, `L4`, `TPU`) chờ mặc định **125 giây**. Bạn có thể chọn bất kỳ thời gian hoặc chế độ nào bằng cờ `--wait`:

- Chế độ có sẵn: `fast` (`60s`), `normal` (`125s`), `long` (`10m`), `persist` (`30m`).
- Thời gian tự nhập: số giây (`90`, `300`) hoặc kèm đơn vị (`90s`, `3m`, `15m`, `1h`).

Ví dụ chỉ thử nhanh 1 phút cho A100:
```bash
colab new -s train1 --gpu A100 --wait fast
```

Ví dụ treo chờ 20 phút cho H100:
```bash
colab new -s train1 --gpu H100 --wait 20m
```

Ví dụ treo chờ 5 phút cho L4:
```bash
colab new -s train1 --gpu L4 --wait 5m
```

### Liệt kê các phiên đang hoạt động
```bash
colab sessions
```

### Liệt kê cả các phiên đã dừng
```bash
colab sessions --all
```

### Giữ sống phiên khi chạy lâu
```bash
colab keepalive -s train1
```

### Tắt và giải phóng GPU (BẮT BUỘC khi xong việc)
```bash
colab stop -s train1
```

---

## 3. Thông số phần cứng, Tùy chọn High-RAM (`--high-mem`), Chi phí CU/giờ, Phiên bản môi trường và Hướng dẫn chọn máy

### A. Bảng thông số từng loại GPU / TPU / CPU (Trước và Sau khi bật `--high-mem`)

> **Lưu ý về `--high-mem`:** Đây là **tùy chọn hoàn toàn không bắt buộc**. Mặc định nếu không ghi `--high-mem`, hệ thống sẽ chạy **Standard RAM** để tối ưu CU. Chỉ cần thêm `--high-mem` khi bạn nạp dataset lớn vào RAM hệ thống hoặc gặp lỗi tràn RAM (CPU OOM).
>
> **Lưu ý về đơn giá CU/giờ:** Google Colab tính Compute Units theo thời gian thực và có thể dao động nhẹ theo khu vực/thời điểm. Các con số dưới đây được tổng hợp từ **số liệu đo thực tế trên hệ thống** kèm cấu hình chuẩn của Google Colab.

| Loại máy | Cờ CLI | Kiến trúc & VRAM | RAM mặc định (chưa bật `--high-mem`) | RAM khi bật `--high-mem` | vCPU (Thường / High-RAM) | Ổ đĩa `/content` | Chi phí ước tính (Thường / High-RAM) | Ước tính 100 CU chạy được |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CPU** | *(mặc định)* | Không GPU | `~12.7 GB` | `~51.0 GB` | `2` / `8` vCPU | `~107 GB` / `~225 GB` | `~0.08` / `~0.14-0.16 CU/giờ` | `~625-1,250 giờ` |
| **T4** | `--gpu T4` | Turing (`sm_75`), `15 GB` GDDR6 | `~12.7 GB` | `~51.0 GB` | `2` / `8` vCPU | `~112-235 GB` | `~1.15-1.32` / `~1.87-1.94 CU/giờ` | `~51-85 giờ` |
| **L4** | `--gpu L4` | Ada Lovelace (`sm_89`), `22.5-24 GB` GDDR6 | `~53.0 GB` *(luôn sẵn High-RAM)* | `~53.0 GB` *(không đổi)* | `12` vCPU | `~235 GB` | `~2.33-2.73 CU/giờ` | `~36-43 giờ` |
| **A100** | `--gpu A100` | Ampere (`sm_80`), `40 GB` hoặc `80 GB` HBM2e | `~83.5 GB` | `~167.0 GB` *(khi SKU hỗ trợ)* | `12` / `12-24` vCPU | `~235 GB` | `~8.88-10.05` / `~11.2-13.0 CU/giờ` | `~8-11 giờ` |
| **G4** | `--gpu G4` | Blackwell (`sm_120`, RTX PRO 6000), `96 GB` GDDR7 | `~96-170 GB` *(tùy cụm VM)* | `~170-200+ GB` *(tùy cụm VM)* | `12-24` vCPU | `~235 GB` | `~6.73-11.20 CU/giờ` | `~9-14 giờ` |
| **H100** | `--gpu H100` | Hopper (`sm_90`), `80 GB` HBM3 | `~167.0 GB` | `~167-200+ GB` *(tùy cụm VM)* | `26` vCPU | `~235 GB` | `~11.20-12.35 CU/giờ` *(cao điểm có thể `15-18 CU/giờ`)* | `~6-9 giờ` |
| **TPU v5e1** | `--tpu v5e1` | TPU v5e (1 chip), `16 GB` HBM | `~47.0 GB` *(luôn sẵn High-RAM)* | `~47.0 GB` *(không đổi)* | `24` vCPU | `~225 GB` | `~2.00-2.92 CU/giờ` | `~34-50 giờ` |
| **TPU v6e1** | `--tpu v6e1` | TPU v6e Trillium (1 chip), `32 GB` HBM | `~173.0 GB` *(luôn sẵn High-RAM)* | `~173.0 GB` *(không đổi)* | `44` vCPU | `~225 GB` | `~4.08-4.50 CU/giờ` | `~22-24 giờ` |

---

### B. Phiên bản hệ điều hành, CUDA và thư viện cài sẵn trên Google Colab

Google Colab cập nhật ảnh môi trường định kỳ. Dưới đây là **thông số phiên bản đo trực tiếp trên runtime GPU hiện tại** để bạn căn chỉnh `requirements.txt` cho tương thích:

| Thành phần | Phiên bản cài sẵn trên Colab | Ghi chú tương thích |
| :--- | :--- | :--- |
| **Hệ điều hành (OS)** | `Ubuntu 24.04.4 LTS` (`x86_64`, Kernel `6.6+`) | Đã có sẵn `gcc 13.3.0`, `git`, `zip`, `ffmpeg` |
| **Python** | `Python 3.13.16` | Lưu ý 1 số gói cũ chưa có wheel 3.13 (xem mẹo `uv venv` bên dưới) |
| **NVIDIA Driver & CUDA** | Driver `580.82.07` | `CUDA Toolkit 13.0` (`nvcc V13.0.88`), `cuDNN 9.28` |
| **PyTorch Stack** | `torch 2.14.1+cu130` | `torchvision 0.29.1+cu130`, `torchaudio 2.11.0+cu130`, `triton 3.8.0` |
| **TensorFlow & JAX** | `tensorflow 2.21.0` | `jax 0.11.1` |
| **AI / Khoa học dữ liệu** | `transformers 5.24.0`, `numpy 2.4.6`, `scipy 1.16.3` | `pandas 2.2.3`, `scikit-learn 1.6.1`, `opencv-python 4.14.0` |
| **Trình cài gói** | `uv 0.13.4`, `pip 26.2.2` | `colab install` tự ưu tiên `uv` (nhanh hơn `pip` 5-10 lần) |

#### Lưu ý quan trọng để cài thư viện không bị lỗi xung đột
1. **Giữ nguyên PyTorch cài sẵn của Colab:** PyTorch mặc định (`torch 2.14.1+cu130`) đã biên dịch sẵn cho CUDA `13.0`, tương thích mượt với mọi GPU từ `T4` đến `G4` (Blackwell `sm_120`). Chỉ cài các gói còn thiếu (`colab install timm albumentations ...`), **tránh** để `requirements.txt` ép hạ cấp `torch==2.1+cu118` (đặc biệt trên `G4` Blackwell sẽ báo lỗi `no kernel image is available`).
2. **Nếu dự án cũ bắt buộc Python 3.10 / 3.11 hoặc NumPy 1.x:** Colab đã có sẵn `uv` - bạn có thể tạo 1 môi trường ảo Python 3.11 riêng trong `/content/venv` chỉ mất 10 giây mà không ảnh hưởng hệ thống:
```bash
colab exec -s train1 --shell "uv venv --python 3.11 /content/venv && uv pip install --python /content/venv/bin/python -r /content/requirements.txt"
```
3. **Kiểm tra nhanh phiên bản thực tế ngay trên phiên của bạn:**
```bash
colab exec -s train1 "import sys, torch, numpy; print('Python:', sys.version.split()[0], '| Torch:', torch.__version__, '| CUDA:', torch.version.cuda, '| NumPy:', numpy.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```
4. **Tương thích kiến trúc GPU (Compute Capability):**
   - **`T4` (`sm_75`):** Chỉ hỗ trợ `FP16`, **không** hỗ trợ native `BF16`, **không** chạy được `FlashAttention-2`.
   - **`A100` (`sm_80`):** Hỗ trợ đầy đủ `BF16`, `TF32`, `FlashAttention-2` - độ tương thích tốt nhất với hầu hết các repo/wheel CUDA từ 2022 đến nay.
   - **`L4` (`sm_89`):** Hỗ trợ `BF16`, `FP8`, `FlashAttention-2`.
   - **`H100` (`sm_90`):** Hỗ trợ `BF16`, `FP8` (Transformer Engine), `FlashAttention-3`.
   - **`G4` (`sm_120` Blackwell):** Cần CUDA `12.8+`/`13.0` và PyTorch mới (chạy tốt ngay với PyTorch cài sẵn của Colab; tránh cài wheel CUDA cũ).

---

### C. Gợi ý chọn GPU / TPU / CPU phù hợp cho từng bài toán

#### 1. So sánh chi tiết bộ 3 GPU mạnh nhất: Khi nào dùng `G4`, `A100`, hay `H100`?

Cả 3 đều rất mạnh nhưng **mỗi loại mạnh ở một điểm hoàn toàn khác nhau**:

| Tiêu chí | `G4` (RTX PRO 6000 Blackwell) | `A100` (40 GB / 80 GB) | `H100` (80 GB HBM3) |
| :--- | :--- | :--- | :--- |
| **Điểm mạnh nhất** | **VRAM khổng lồ (`96 GB` - lớn nhất hệ thống)** + có 188 RT Cores | **Tương thích và ổn định nhất** với mọi thư viện/code cũ lẫn mới | **Tốc độ tính toán & băng thông nhanh nhất** (`~3.35 TB/s` HBM3 + `FP8`) |
| **Chi phí CU/giờ** | Trung bình - Cao (`~6.7-11.2 CU/giờ`) | Cao (`~8.9-10.1 CU/giờ`) | Cao nhất (`~11.2-18.0 CU/giờ`) |
| **Nên dùng khi nào?** | - Cần **nhồi model cực lớn vào VRAM** (LLM `32B-70B` 4-bit/8-bit, context dài `32k-128k`, QLoRA/LoRA mô hình lớn).<br>- Sinh ảnh / **Video AI nặng** (Flux, Wan, CogVideoX, HunyuanVideo, ComfyUI độ phân giải cao).<br>- **Render 3D / Blender Cycles / Ray Tracing**.<br>- Cần batch size thật lớn vượt `40-80 GB VRAM` với giá mềm hơn H100. | - **Train / Fine-tune chuẩn (`BF16`/`TF32`)** cho Vision nặng (ViT-L/H, Swin, YOLO lớn, Segmentation 3D y khoa), Speech/Audio, LLM `7B-14B`.<br>- Chạy lại **code nghiên cứu / paper cũ** có nhiều thư viện C++/CUDA custom (`mmdetection`, `mmcv`, `xformers`, `FlashAttention-2`, `DeepSpeed`, `vLLM`) muốn chạy ổn định ngay không kén kiến trúc Blackwell. | - **Pre-train hoặc Full Fine-tuning nặng kéo dài nhiều giờ** (LLM `7B-32B`, VLA / Robotics / Multimodal Transformer, Diffusion training lớn).<br>- Code đã tối ưu **`bf16` / `fp8` + `FlashAttention` + batch lớn** (nhanh gấp `2x-3x` A100 -> tổng CU cho cả job nhiều khi **rẻ hơn cả A100** dù giá/giờ đắt hơn). |
| **Khi nào KHÔNG nên dùng?** | Tránh nếu dự án phụ thuộc thư viện CUDA biên dịch cũ (`cu118`/`cu121`) chưa hỗ trợ `sm_120`. | Tránh nếu model vượt quá `40 GB VRAM` (nếu trúng bản A100 40 GB sẽ OOM -> nên chuyển `G4` 96 GB). | Tránh nếu batch nhỏ, code nghẽn cổ chai CPU/đọc đĩa (GPU load `< 50%`), hoặc chỉ suy luận nhẹ -> rất lãng phí CU và hay phải chờ slot lâu. |

#### 2. Khi nào nên dùng các lựa chọn tiết kiệm CU (`L4`, `T4`, `TPU`, `CPU`)?

- **`L4` (`24 GB VRAM`, sẵn `~53 GB RAM`, `~2.3-2.7 CU/giờ`) - Lựa chọn "ngon-bổ-rẻ" cho 80% tác vụ:**
  - Dùng cho: Train Vision 2D (YOLO, ResNet, ConvNeXt, ViT-Base/Large, UNet), fine-tune LLM `7B-8B` (QLoRA 4-bit), suy luận (inference) tốc độ cao, chạy benchmark/evaluation, SDXL/ComfyUI mức vừa, render Blender nhẹ.
  - Ưu điểm: Hỗ trợ `BF16` và `FlashAttention-2`, sẵn `53 GB` RAM mà giá chỉ bằng ~1/4 `A100`.
- **`T4` (`15 GB VRAM`, `~1.2-1.3 CU/giờ`, thêm `--high-mem` lên `51 GB RAM` là `~1.9 CU/giờ`) - Dùng để debug & test nhanh:**
  - Dùng cho: Kiểm tra lỗi code/pipeline trước khi chạy thật, chạy inference nhỏ, train mô hình vừa/nhỏ (`FP16`), học tập/làm bài tập nhỏ.
  - Ưu điểm: Rẻ nhất trong các GPU và gần như luôn cấp máy ngay trong `3-10 giây`.
- **`TPU v5e1` (`16 GB HBM`) / `TPU v6e1` (`32 GB HBM`) - Chỉ dành riêng cho code TPU:**
  - Dùng cho: Dự án viết bằng **JAX / Flax**, **TensorFlow TPU**, hoặc **PyTorch XLA** cần tốc độ `BF16` cực cao (`v6e1` đạt tới 918 TFLOPs chỉ ~4.1 CU/giờ).
  - **Cảnh báo:** Code PyTorch CUDA thông thường (`torch.cuda`) sẽ **không** chạy trên TPU.
- **`CPU` (`~0.08 CU/giờ`, thêm `--high-mem` lên `51 GB RAM` chỉ `~0.15 CU/giờ`) - Tiền xử lý dữ liệu siêu tiết kiệm:**
  - Dùng cho: Tải và giải nén dataset nặng (`7-50 GB`), chuyển đổi định dạng ảnh/video (FFmpeg/OpenCV), làm sạch bảng dữ liệu lớn bằng Pandas/Polars, đóng gói file rồi đẩy lên Google Drive/HuggingFace trước khi bật GPU đắt tiền.

#### 3. Công thức thực chiến tiết kiệm 50-70% CU
1. **Chuẩn bị & Debug trên `CPU` hoặc `T4`:** Tải dữ liệu, cài gói, chạy thử 1-2 batch để chắc chắn code không lỗi cú pháp/OOM.
2. **Train chính trên máy vừa đúng tầm VRAM:** `< 20 GB VRAM` -> chọn **`L4`**; `24-40 GB` hoặc code cần ổn định cao -> chọn **`A100`**; cần `> 40 GB` đến `96 GB VRAM` / video / LLM lớn -> chọn **`G4`**; train Transformer quy mô rất lớn cần tốc độ tối đa -> chọn **`H100`**.
3. **Không bật `--high-mem` bừa bãi:** Chỉ bật khi dataset/dataloader ngốn nhiều RAM hệ thống; nếu RAM chỉ dùng `< 10 GB` trên T4/CPU thì giữ Standard RAM để tiết kiệm 35-50% CU.
4. **Dùng `colab submit ... --auto-stop` khi chạy đêm:** Tự lưu toàn bộ kết quả lên Google Drive 60 TB và tự ngắt GPU ngay giây job vừa xong.

---

## 4. Thực thi code, Notebook và Cài thư viện (`exec`, `run`, `repl`, `install`)

### Chạy đoạn mã Python trực tiếp
```bash
colab exec -s train1 "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Chạy một file script Python (`.py`) cục bộ
```bash
colab exec -s train1 -f ./train.py --timeout 1800
```

### Chạy lệnh bash shell trên máy ảo Colab (`--shell`)
```bash
colab exec -s train1 --shell "nvidia-smi"
```

### Pipe mã Python từ stdin
```bash
echo "print(2 ** 10)" | colab exec -s train1
```

### Chạy 1 lần rồi tự động tắt GPU (`colab run`)
Tự tạo phiên mới -> chạy script `.py` kèm tham số -> tự động tắt giải phóng GPU ngay khi xong (thêm `--keep` nếu muốn giữ lại phiên):
```bash
colab run --gpu T4 ./eval.py --batch-size 32
```

### Chạy file Notebook (`.ipynb`) và tự tải file Notebook kết quả về máy
Tự động tải lên Colab, chạy toàn bộ các cell trực tiếp trên GPU và lưu lại file `.ipynb` chứa đầy đủ output (text, bảng, biểu đồ) về máy cục bộ:
```bash
colab exec -s train1 -f ./bai_tap.ipynb --output ./bai_tap_ket_qua.ipynb --timeout 1800
```

### Chạy file Notebook (`.ipynb`) và trích thêm ảnh biểu đồ PNG
```bash
colab exec -s train1 -f ./bai_tap.ipynb --output ./bai_tap_ket_qua.ipynb --output-image ./bieu_do.png
```

### Chạy file Notebook 1 lần trọn gói (tự bật GPU -> chạy -> tải kết quả -> tự tắt GPU)
```bash
colab run --gpu T4 --output ./bai_tap_ket_qua.ipynb ./bai_tap.ipynb
```

### Cài thư viện Python theo tên gói
```bash
colab install -s train1 torch torchvision timm
```

### Cài thư viện Python từ file `requirements.txt`
```bash
colab install -s train1 -r ./requirements.txt
```

### Mở Python REPL tương tác trên kernel Colab
```bash
colab repl -s train1
```

---

## 5. Quản lý file trên Colab (`ls`, `upload`, `download`, `rm`, `edit`)

> **Cảnh báo quan trọng:** Ổ đĩa `/content` trên Google Colab là **tạm thời** - toàn bộ dữ liệu trên `/content` sẽ bị xóa ngay khi gọi `colab stop` hoặc khi Google hết thời lượng phiên. Luôn tải kết quả về trước khi tắt GPU.

### Liệt kê file và thư mục trên Colab
```bash
colab ls -s train1 /content
```

### Tải file nhỏ (`<= 50 MB`) từ máy lên Colab
```bash
colab upload -s train1 ./train.py /content/train.py
```

### Tải file kết quả nhẹ (`<= 50 MB`) từ Colab về máy
```bash
colab download -s train1 /content/metrics.json ./metrics.json
```

### Tải file checkpoint / model nặng (`> 50 MB`) trực tiếp từ Colab
```bash
colab download -s train1 /content/checkpoints/best_model.pt ./best_model.pt --direct
```

### Mở chỉnh sửa file trên Colab bằng trình soạn thảo cục bộ (`$EDITOR`)
```bash
colab edit -s train1 /content/config.yaml
```

### Xóa 1 file trên Colab
```bash
colab rm -s train1 /content/tmp.log
```

### Xóa cả thư mục trên Colab (`-r`)
```bash
colab rm -s train1 -r /content/old_outputs
```

### Xem phiên bản CLI hiện tại
```bash
colab version
```

*(Lưu ý bảo mật: các lệnh `colab drivemount`, `colab auth`, `colab url` của bản gốc cố tình không được hỗ trợ để bảo vệ hoàn toàn tài khoản Google và Google Drive của máy chủ.)*

---

## 6. Chạy treo xuyên đêm (tắt máy đi ngủ) và Lưu kết quả lên Google Drive 60 TB (`submit`, `jobs`, `save`, `artifacts`)

Khi cần chạy huấn luyện hoặc chạy file notebook kéo dài nhiều giờ và muốn **tắt máy tính đi ngủ**, VPS Broker sẽ tự giữ phiên Colab (`keepalive` định kỳ mỗi 15 phút), theo dõi tiến trình, tự đẩy toàn bộ notebook kết quả (`.ipynb`), log, data và checkpoint nặng trực tiếp từ Colab lên **kho Google Drive 60 TB** (không tốn đĩa VPS), lưu sẵn **link Google Drive công khai** để sáng hôm sau bạn mở máy tính là vào tải về ngay.

### Gửi script Python chạy xuyên đêm (tự lưu checkpoint lên Drive và tự tắt GPU khi xong)
```bash
colab submit --gpu L4 -s train-dem -f ./train.py --save /content/checkpoints /content/metrics.json --sync-every 30 --auto-stop
```

### Gửi file Notebook (`.ipynb`) chạy xuyên đêm (tự lưu file `.ipynb` kết quả + checkpoint lên Drive)
```bash
colab submit --gpu L4 -s nb-dem -f ./train_model.ipynb --save /content/checkpoints --auto-stop
```

### Gửi job chạy xuyên đêm trên phiên Colab đã mở sẵn
```bash
colab submit -s train1 -f ./train.py --save /content/outputs --auto-stop
```

### Xem danh sách tất cả job chạy xuyên đêm và link Google Drive
```bash
colab jobs
```

### Xem chi tiết log mới nhất và link tải từng file của 1 job
```bash
colab jobs bg_xxxxxxxx
```

### Hủy 1 job đang chạy nền
```bash
colab jobs bg_xxxxxxxx --cancel
```

### Đẩy ngay file/thư mục bất kỳ từ Colab lên Google Drive 60 TB để lấy link tải công khai
```bash
colab save -s train1 /content/checkpoints/best_model.pt /content/bai_tap_ket_qua.ipynb --label ket-qua-v1
```

### Xem lại toàn bộ link Google Drive kết quả đã lưu của bạn
```bash
colab artifacts
```

---

## 7. Quy trình chuẩn khi Train Dataset nặng (ví dụ `.zip` 7 GB) và Lưu Checkpoint

**Không dùng** `colab upload` cho dataset `> 50 MB` (giới hạn `50 MB` qua proxy). Hãy tải trực tiếp bằng mạng tốc độ cao của Google Colab (`200-500 MB/s`).

### Bước A - Tải dataset nặng trực tiếp vào Colab

#### Cách 1: Tải từ Google Drive (link chia sẻ Public - "Bất kỳ ai có đường liên kết")
```bash
colab exec -s train1 --shell "pip install -q gdown && gdown --fuzzy 'https://drive.google.com/file/d/<FILE_ID>/view?usp=sharing' -O /content/dataset.zip && unzip -q /content/dataset.zip -d /content/data"
```
> *Lưu ý:* Nếu link Drive bị tải lặp quá nhiều lần trong ngày, Google có thể tạm giới hạn lượt tải. Nếu train nhiều lần, hãy dùng Cách 2.

#### Cách 2: Tải từ HuggingFace Datasets (khuyên dùng cho dataset > 5 GB)
```bash
colab exec -s train1 --shell "pip install -q huggingface_hub && HF_TOKEN=<YOUR_HF_TOKEN> hf download <user/dataset-repo> dataset.zip --repo-type dataset --local-dir /content"
```

---

### Bước B - Chạy Train hoặc Notebook dài nhiều giờ dưới nền (`nohup`)

#### 1. Khởi chạy script Python dưới nền
```bash
colab exec -s train1 --shell "nohup python3 /content/train.py > /content/train.log 2>&1 < /dev/null & echo PID=\$!"
```

#### 2. Theo dõi log huấn luyện
```bash
colab exec -s train1 --shell "tail -n 30 /content/train.log"
```

#### 3. Kiểm tra tiến trình còn sống và mức dùng GPU
```bash
colab exec -s train1 --shell "ps aux | grep train.py | grep -v grep; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv"
```

#### 4. Giữ sống phiên định kỳ (mỗi 30-45 phút)
```bash
colab keepalive -s train1
```

---

### Bước C - Tải Checkpoint và File Notebook kết quả về máy

#### 1. Tải file checkpoint / model nặng (`> 50 MB`) trực tiếp từ Colab
```bash
colab download -s train1 /content/checkpoints/best_model.pt ./best_model.pt --direct
```

#### 2. Tải file notebook kết quả (`.ipynb`) về máy
```bash
colab download -s train1 /content/train_ket_qua.ipynb ./train_ket_qua.ipynb
```

#### 3. Nén cả thư mục kết quả trên Colab thành file `.zip`
```bash
colab exec -s train1 --shell "zip -r /content/results.zip /content/outputs"
```

#### 4. Tải file `.zip` kết quả đã nén về máy
```bash
colab download -s train1 /content/results.zip ./results.zip --direct
```

#### 5. Đẩy checkpoint từng epoch lên HuggingFace Private Repo (khuyên dùng khi train dài)
```bash
colab exec -s train1 --shell "HF_TOKEN=<YOUR_HF_TOKEN> python3 -c \"from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='/content/checkpoints/best.pt', path_in_repo='best.pt', repo_id='<user/my-checkpoints>', repo_type='model')\""
```

---

### Bước D - Tắt GPU sau khi lấy xong kết quả
```bash
colab stop -s train1
```

---

## 8. Tích hợp cho AI Coding Agents (Antigravity, Claude Code, Cursor, Codex...)

### Cách 1: Dùng `SKILL.md` và `AGENTS.md` (khuyên dùng nhất)
1. Cài đặt CLI:
```bash
pip install git+https://github.com/khoinguyen59/colab-cli-hub.git
```
2. Đăng nhập 1 lần ngoài terminal (nhấn Enter -> dán API Key -> nhấn Enter):
```bash
colab login
```
3. Đưa file [`SKILL.md`](./SKILL.md) vào thư mục skills của Agent (hoặc nhắc Agent đọc `SKILL.md`).

### Cách 2: Gắn MCP Server (`colab-mcp`)
Nếu đã chạy `colab login` trước đó, chỉ cần cấu hình đúng 1 dòng lệnh:
```json
{
  "mcpServers": {
    "colab-hub": {
      "command": "colab-mcp"
    }
  }
}
```
*(Hoặc truyền `COLAB_HUB_KEY` qua `env` nếu chưa chạy `colab login`.)*

Danh sách MCP tools:
`colab_status`, `colab_usage`, `colab_sessions`, `colab_new`, `colab_exec`, `colab_install`, `colab_ls`, `colab_upload`, `colab_download`, `colab_rm`, `colab_keepalive`, `colab_stop`, `colab_save`, `colab_artifacts`, `colab_submit`, `colab_jobs`.

---

## 9. Xử lý lỗi thường gặp (Troubleshooting)

| Lỗi | Nguyên nhân và Cách xử lý |
| :--- | :--- |
| `HTTP 401: API Key không hợp lệ` | Chạy lại `colab login` và dán đúng API Key. |
| `HTTP 403: API Key đã dùng hết hạn mức CU` | Key đã đạt trần CU (`colab usage`). Liên hệ quản trị viên để nâng hạn mức. |
| `HTTP 403: không được phép dùng '<GPU>'` | Chạy `colab usage` để xem danh sách GPU/TPU được cấp phép cho key. |
| `HTTP 429: Đã đạt giới hạn phiên đồng thời` | Chạy `colab sessions` và tắt bớt phiên cũ bằng `colab stop -s <tên>`. |
| `HTTP 503: Không cấp được '<GPU>' lúc này` | Google Colab đang tạm hết slot GPU đó (`A100`/`H100`/`G4`). Thử tăng `--wait 20m` hoặc chuyển sang `L4` / `T4`. |
| `HTTP 413: File quá lớn (> 50 MB)` | Không tải lên qua `colab upload`; dùng `gdown`/`huggingface_hub` để tải vào Colab, và dùng `colab download --direct` để kéo về. |
| `http.client.RemoteDisconnected` sau ~20 phút trên `colab exec` | Proxy HTTP đồng bộ ngắt kết nối chờ sau mốc 20 phút (`1200s`). Với tác vụ chạy dài `> 15 phút`, hãy dùng `colab submit` (Mục 6) hoặc chạy nền bằng `nohup` (Mục 7B). |

---

## 10. Bảo mật
- **Không bao giờ** commit `~/.colab-hub/config.json` hay chia sẻ `ck_live_...` lên GitHub.
- Mỗi API Key bị cách ly hoàn toàn: chỉ nhìn thấy và điều khiển được các phiên do chính Key đó tạo ra.
- Repo này chỉ chứa mã nguồn Client và MCP thuần túy - không chứa khóa truy cập, IP máy chủ, SSH key hay tài khoản Google nào.
