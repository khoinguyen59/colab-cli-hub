# Thông số Phần cứng, High-RAM (`--high-mem`), Chi phí CU, Phiên bản Môi trường và Hướng dẫn chọn GPU

[<- Quay lại README.md](../README.md)

Tài liệu này tổng hợp đầy đủ thông số phần cứng trước và sau khi bật `--high-mem`, đơn giá Compute Units (CU/giờ) đo thực tế, phiên bản thư viện cài sẵn trên Google Colab và hướng dẫn chọn đúng loại máy (`G4`, `A100`, `H100`, `L4`, `T4`, `TPU`, `CPU`) cho từng bài toán.

---

## 1. Bảng thông số từng loại GPU / TPU / CPU (Trước và Sau khi bật `--high-mem`)

> **Lưu ý về `--high-mem`:** Đây là **tùy chọn hoàn toàn không bắt buộc**. Mặc định nếu không ghi `--high-mem`, hệ thống sẽ chạy **Standard RAM** để tối ưu CU. Chỉ cần thêm `--high-mem` (dùng được trên `colab new`, `colab run`, `colab submit`) khi bạn nạp dataset lớn vào RAM hệ thống hoặc gặp lỗi tràn RAM (CPU OOM).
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

## 2. Lệnh mẫu khởi tạo từng loại máy và tùy chọn `--high-mem` / `--wait`

- **Không truyền `--high-mem` (mặc định):** chạy **Standard RAM** để tiết kiệm CU.
- **Thêm `--high-mem`:** yêu cầu **High-RAM** (hiệu lực trên `CPU`, `T4`, `A100`, `G4`, `H100`; riêng `L4`, `v5e1`, `v6e1` mặc định đã là High-RAM sẵn).
- **Tùy chỉnh thời gian treo chờ `--wait`:** Mặc định `A100`, `H100`, `G4` tự treo chờ đua song song tối đa **10 phút (`600s`)**, các máy khác **125 giây**. Hỗ trợ chế độ `fast` (`60s`), `normal` (`125s`), `long` (`10m`), `persist` (`30m`) hoặc nhập trực tiếp (`90s`, `3m`, `15m`, `1h`).

### CPU thường (Standard RAM)
```bash
colab new -s cpu1
```

### CPU High-RAM (`~51 GB RAM`)
```bash
colab new -s cpu1 --high-mem
```

### GPU T4 Standard RAM (`~12.7 GB RAM`)
```bash
colab new -s train1 --gpu T4
```

### GPU T4 High-RAM (`~51 GB RAM`)
```bash
colab new -s train1 --gpu T4 --high-mem
```

### GPU L4 (`24 GB VRAM`, sẵn `~53 GB RAM`)
```bash
colab new -s train1 --gpu L4
```

### GPU G4 (`96 GB VRAM` Blackwell, mặc định chờ 10 phút)
```bash
colab new -s train1 --gpu G4
```

### GPU A100 Standard RAM (mặc định chờ 10 phút)
```bash
colab new -s train1 --gpu A100
```

### GPU A100 High-RAM (`--high-mem`)
```bash
colab new -s train1 --gpu A100 --high-mem
```

### GPU H100 Standard RAM (mặc định chờ 10 phút)
```bash
colab new -s train1 --gpu H100
```

### GPU H100 High-RAM (`--high-mem`)
```bash
colab new -s train1 --gpu H100 --high-mem
```

### TPU v5e1 / v6e1 (mặc định sẵn High-RAM)
```bash
colab new -s tpu1 --tpu v5e1
```

### Ví dụ tùy chỉnh thời gian treo chờ (`--wait`)
Thử nhanh 1 phút cho A100:
```bash
colab new -s train1 --gpu A100 --wait fast
```

Treo chờ 20 phút cho H100:
```bash
colab new -s train1 --gpu H100 --wait 20m
```

---

## 3. Phiên bản hệ điều hành, CUDA và thư viện cài sẵn trên Google Colab

Google Colab cập nhật ảnh môi trường định kỳ. Dưới đây là **thông số phiên bản đo trực tiếp trên runtime GPU hiện tại** để bạn căn chỉnh `requirements.txt` cho tương thích:

| Thành phần | Phiên bản cài sẵn trên Colab | Ghi chú tương thích |
| :--- | :--- | :--- |
| **Hệ điều hành (OS)** | `Ubuntu 24.04.4 LTS` (`x86_64`, Kernel `6.6+`) | Đã có sẵn `gcc 13.3.0`, `git`, `zip`, `ffmpeg` |
| **Python** | `Python 3.13.16` | Một số gói cũ chưa có wheel 3.13 (xem mẹo `uv venv` bên dưới) |
| **NVIDIA Driver & CUDA** | Driver `580.82.07` | `CUDA Toolkit 13.0` (`nvcc V13.0.88`), `cuDNN 9.28` |
| **PyTorch Stack** | `torch 2.14.1+cu130` | `torchvision 0.29.1+cu130`, `torchaudio 2.11.0+cu130`, `triton 3.8.0` |
| **TensorFlow & JAX** | `tensorflow 2.21.0` | `jax 0.11.1` |
| **AI / Khoa học dữ liệu** | `transformers 5.24.0`, `numpy 2.4.6`, `scipy 1.16.3` | `pandas 2.2.3`, `scikit-learn 1.6.1`, `opencv-python 4.14.0` |
| **Trình cài gói** | `uv 0.13.4`, `pip 26.2.2` | `colab install` tự ưu tiên `uv` (nhanh hơn `pip` 5-10 lần) |

### Lưu ý quan trọng để cài thư viện không bị lỗi xung đột
1. **Giữ nguyên PyTorch cài sẵn của Colab:** PyTorch mặc định (`torch 2.14.1+cu130`) đã biên dịch sẵn cho CUDA `13.0`, tương thích mượt với mọi GPU từ `T4` đến `G4` (Blackwell `sm_120`). Chỉ cài các gói còn thiếu (`colab install timm albumentations ...`), **tránh** để `requirements.txt` ép hạ cấp `torch==2.1+cu118` (đặc biệt trên `G4` Blackwell sẽ báo lỗi `no kernel image is available`).
2. **Nếu dự án cũ bắt buộc Python 3.10 / 3.11 hoặc NumPy 1.x:** Tạo 1 môi trường ảo Python 3.11 riêng trong `/content/venv` bằng `uv` chỉ mất 10 giây mà không ảnh hưởng hệ thống:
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

## 4. Gợi ý chọn GPU / TPU / CPU phù hợp cho từng bài toán

### A. So sánh chi tiết bộ 3 GPU mạnh nhất: Khi nào dùng `G4`, `A100`, hay `H100`?

Cả 3 đều rất mạnh nhưng **mỗi loại mạnh ở một điểm hoàn toàn khác nhau**:

| Tiêu chí | `G4` (RTX PRO 6000 Blackwell) | `A100` (40 GB / 80 GB) | `H100` (80 GB HBM3) |
| :--- | :--- | :--- | :--- |
| **Điểm mạnh nhất** | **VRAM khổng lồ (`96 GB` - lớn nhất hệ thống)** + có 188 RT Cores | **Tương thích và ổn định nhất** với mọi thư viện/code cũ lẫn mới | **Tốc độ tính toán & băng thông nhanh nhất** (`~3.35 TB/s` HBM3 + `FP8`) |
| **Chi phí CU/giờ** | Trung bình - Cao (`~6.7-11.2 CU/giờ`) | Cao (`~8.9-10.1 CU/giờ`) | Cao nhất (`~11.2-18.0 CU/giờ`) |
| **Nên dùng khi nào?** | - Cần **nhồi model cực lớn vào VRAM** (LLM `32B-70B` 4-bit/8-bit, context dài `32k-128k`, QLoRA/LoRA mô hình lớn).<br>- Sinh ảnh / **Video AI nặng** (Flux, Wan, CogVideoX, HunyuanVideo, ComfyUI độ phân giải cao).<br>- **Render 3D / Blender Cycles / Ray Tracing**.<br>- Cần batch size thật lớn vượt `40-80 GB VRAM` với giá mềm hơn H100. | - **Train / Fine-tune chuẩn (`BF16`/`TF32`)** cho Vision nặng (ViT-L/H, Swin, YOLO lớn, Segmentation 3D y khoa), Speech/Audio, LLM `7B-14B`.<br>- Chạy lại **code nghiên cứu / paper cũ** có nhiều thư viện C++/CUDA custom (`mmdetection`, `mmcv`, `xformers`, `FlashAttention-2`, `DeepSpeed`, `vLLM`) muốn chạy ổn định ngay không kén kiến trúc Blackwell. | - **Pre-train hoặc Full Fine-tuning nặng kéo dài nhiều giờ** (LLM `7B-32B`, VLA / Robotics / Multimodal Transformer, Diffusion training lớn).<br>- Code đã tối ưu **`bf16` / `fp8` + `FlashAttention` + batch lớn** (nhanh gấp `2x-3x` A100 -> tổng CU cho cả job nhiều khi **rẻ hơn cả A100** dù giá/giờ đắt hơn). |
| **Khi nào KHÔNG nên dùng?** | Tránh nếu dự án phụ thuộc thư viện CUDA biên dịch cũ (`cu118`/`cu121`) chưa hỗ trợ `sm_120`. | Tránh nếu model vượt quá `40 GB VRAM` (nếu trúng bản A100 40 GB sẽ OOM -> nên chuyển `G4` 96 GB). | Tránh nếu batch nhỏ, code nghẽn cổ chai CPU/đọc đĩa (GPU load `< 50%`), hoặc chỉ suy luận nhẹ -> rất lãng phí CU và hay phải chờ slot lâu. |

### B. Khi nào nên dùng các lựa chọn tiết kiệm CU (`L4`, `T4`, `TPU`, `CPU`)?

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

### C. Công thức thực chiến tiết kiệm 50-70% CU
1. **Chuẩn bị & Debug trên `CPU` hoặc `T4`:** Tải dữ liệu, cài gói, chạy thử 1-2 batch để chắc chắn code không lỗi cú pháp/OOM.
2. **Train chính trên máy vừa đúng tầm VRAM:** `< 20 GB VRAM` -> chọn **`L4`**; `24-40 GB` hoặc code cần ổn định cao -> chọn **`A100`**; cần `> 40 GB` đến `96 GB VRAM` / video / LLM lớn -> chọn **`G4`**; train Transformer quy mô rất lớn cần tốc độ tối đa -> chọn **`H100`**.
3. **Không bật `--high-mem` bừa bãi:** Chỉ bật khi dataset/dataloader ngốn nhiều RAM hệ thống; nếu RAM chỉ dùng `< 10 GB` trên T4/CPU thì giữ Standard RAM để tiết kiệm 35-50% CU.
4. **Dùng `colab submit ... --auto-stop` khi chạy đêm:** Tự lưu toàn bộ kết quả lên Google Drive 60 TB và tự ngắt GPU ngay giây job vừa xong.
