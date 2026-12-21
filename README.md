# Colab CLI Hub

Điều khiển **Google Colab GPU/TPU (`T4`, `L4`, `G4`, `A100`, `H100`, `v5e1`, `v6e1`, `CPU`)** trực tiếp từ terminal hoặc **AI Coding Agents** (Antigravity, Claude Code, Cursor, Codex, Windsurf...) theo đúng cú pháp **`google-colab-cli`** - chỉ cần **1 API Key**, không cần trình duyệt hay OAuth JSON.

- **Không phụ thuộc thư viện ngoài** (chỉ cần Python `>= 3.10`).
- **Tự đua song song nhiều tài khoản cho GPU khan hiếm:** `A100`, `H100`, `G4` mặc định tự treo chờ tối đa **10 phút** (tùy chỉnh bằng `--wait`).
- **Chạy treo xuyên đêm (tắt máy đi ngủ):** VPS tự giữ phiên và đẩy toàn bộ `.ipynb`, log, checkpoint nặng trực tiếp lên kho **Google Drive 60 TB** kèm link tải công khai.
- **Tích hợp sẵn cho AI Agent:** kèm [`SKILL.md`](./SKILL.md), [`AGENTS.md`](./AGENTS.md) và **MCP Server (`colab-mcp`)**.

### Tài liệu bổ trợ chi tiết
- **[Thông số GPU / High-RAM (`--high-mem`), Chi phí CU/giờ, Phiên bản môi trường và Hướng dẫn chọn máy (`G4` vs `A100` vs `H100`)](./docs/HARDWARE.md)**
- **[Quy trình Train Dataset nặng (> 50 MB), chạy nền `nohup` và đồng bộ Checkpoint](./docs/WORKFLOWS.md)**
- **[Hướng dẫn vận hành cho AI Agent (`SKILL.md`)](./SKILL.md)**

---

## 1. Cài đặt và Đăng nhập

### Cài đặt trực tiếp từ GitHub
```bash
pip install git+https://github.com/khoinguyen59/colab-cli-hub.git
```

### Cập nhật lên phiên bản mới nhất
```bash
pip install --upgrade git+https://github.com/khoinguyen59/colab-cli-hub.git
```

### Đăng nhập 1 lần (chỉ cần nhập API Key)
Gõ lệnh rồi nhấn **Enter**, dán API Key (`ck_live_...`, ẩn ký tự) vào dòng `Nhập API Key:` và nhấn **Enter** (CLI từ bản `1.4.0` mặc định kết nối qua tên miền chính `https://nguyentrongkhoi.cv` và tự dự phòng sang link dự phòng khi cần):
```bash
colab login
```

*(Nếu đang dùng bản cũ hoặc muốn chỉ định rõ máy chủ: `colab login --url https://nguyentrongkhoi.cv`.)*

### Đăng xuất hoặc đổi API Key
```bash
colab logout
```

*(Trong CI/CD tự động, có thể đặt biến môi trường `COLAB_HUB_KEY="ck_live_..."` và tùy chọn `COLAB_HUB_URL="https://nguyentrongkhoi.cv"` thay cho `colab login`.)*

---

## 2. Quản lý phiên và Hạn mức (`usage`, `status`, `new`, `sessions`, `keepalive`, `stop`)

Mọi lệnh đều hỗ trợ `--json`. Khi chỉ có **1 phiên đang hoạt động**, có thể **bỏ qua `-s <tên_phiên>`**.

### Xem hạn mức Compute Units (CU) và GPU được phép dùng
```bash
colab usage
```

### Xem tổng quan tài khoản và phiên đang chạy
```bash
colab status
```

### Khởi tạo phiên mới (CPU / GPU / TPU)
- Mặc định không truyền `--gpu`/`--tpu` là **CPU**; không truyền `--high-mem` là **Standard RAM** để tiết kiệm CU.
- Cờ `--high-mem` là **tùy chọn không bắt buộc** (bật khi cần thêm RAM hệ thống cho `CPU`, `T4`, `A100`, `G4`, `H100`; riêng `L4`, `v5e1`, `v6e1` mặc định đã có High-RAM).
- Cờ `--wait` tùy chỉnh thời gian treo chờ (`fast`/`normal`/`long`/`persist` hoặc `90s`/`5m`/`20m`/`1h`).
- Xem bảng chi tiết RAM trước/sau `--high-mem`, chi phí CU/giờ, phiên bản CUDA/PyTorch và cách chọn máy tại **[docs/HARDWARE.md](./docs/HARDWARE.md)**.

Ví dụ bật GPU Standard RAM (`L4`, `T4`, `G4`, `A100`, `H100`):
```bash
colab new -s train1 --gpu L4
```

Ví dụ bật kèm tùy chọn High-RAM (`--high-mem`):
```bash
colab new -s train1 --gpu A100 --high-mem
```

Ví dụ bật GPU khan hiếm có tùy chỉnh thời gian treo chờ (`--wait`):
```bash
colab new -s train1 --gpu H100 --wait 20m
```

### Liệt kê các phiên đang hoạt động
```bash
colab sessions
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

## 3. Thực thi code, Notebook và Cài thư viện (`exec`, `run`, `repl`, `install`)

### Chạy đoạn mã Python trực tiếp
```bash
colab exec -s train1 "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Chạy một file script Python (`.py`) cục bộ
```bash
colab exec -s train1 -f ./train.py --timeout 900
```

### Chạy lệnh bash shell trên Colab (`--shell`)
```bash
colab exec -s train1 --shell "nvidia-smi"
```

### Chạy file Notebook (`.ipynb`) và tự tải file Notebook kết quả về máy
```bash
colab exec -s train1 -f ./bai_tap.ipynb --output ./bai_tap_ket_qua.ipynb --timeout 900
```

### Chạy 1 lần trọn gói rồi tự tắt GPU (`colab run`)
Hỗ trợ cả `.py` lẫn `.ipynb` (thêm `--keep` nếu muốn giữ phiên, thêm `--high-mem` nếu cần High-RAM):
```bash
colab run --gpu T4 ./eval.py --batch-size 32
```

### Cài thư viện Python (tự ưu tiên `uv` cực nhanh)
```bash
colab install -s train1 -r ./requirements.txt
```

### Mở Python REPL tương tác trên kernel Colab
```bash
colab repl -s train1
```

---

## 4. Quản lý file trên Colab (`ls`, `upload`, `download`, `rm`, `edit`)

> **Cảnh báo:** Ổ đĩa `/content` trên Colab là **tạm thời** - toàn bộ dữ liệu bị xóa ngay khi gọi `colab stop`. Luôn lưu/tải kết quả trước khi tắt GPU. Với dataset `> 50 MB`, xem cách tải trực tiếp vào Colab tại **[docs/WORKFLOWS.md](./docs/WORKFLOWS.md)**.

### Liệt kê file trên Colab
```bash
colab ls -s train1 /content
```

### Tải file nhẹ (`<= 50 MB`) từ máy lên Colab
```bash
colab upload -s train1 ./train.py /content/train.py
```

### Tải file nhẹ (`<= 50 MB`) từ Colab về máy
```bash
colab download -s train1 /content/metrics.json ./metrics.json
```

### Tải file checkpoint / model nặng (`> 50 MB`) trực tiếp từ Colab
```bash
colab download -s train1 /content/checkpoints/best_model.pt ./best_model.pt --direct
```

### Chỉnh sửa file trên Colab bằng trình soạn thảo cục bộ (`$EDITOR`)
```bash
colab edit -s train1 /content/config.yaml
```

### Xóa file hoặc thư mục (`-r`) trên Colab
```bash
colab rm -s train1 -r /content/old_outputs
```

*(Lưu ý bảo mật: `colab drivemount`, `colab auth`, `colab url` cố tình không được hỗ trợ để bảo vệ tài khoản máy chủ.)*

---

## 5. Chạy treo xuyên đêm và Lưu kết quả lên Google Drive 60 TB (`submit`, `jobs`, `save`, `artifacts`)

Dùng cho mọi tác vụ chạy dài **`> 15 phút`** hoặc khi muốn **tắt máy tính đi ngủ**. VPS tự giữ phiên (`keepalive` mỗi 15 phút), đẩy trực tiếp `.ipynb`, log và checkpoint nặng từ Colab lên **Google Drive 60 TB** kèm link tải công khai.

### Gửi script `.py` hoặc Notebook `.ipynb` chạy xuyên đêm (tự lưu Drive và tự tắt GPU khi xong)
```bash
colab submit --gpu L4 -s train-dem -f ./train.py --save /content/checkpoints /content/metrics.json --sync-every 30 --auto-stop
```

### Xem danh sách job chạy xuyên đêm và link Google Drive
```bash
colab jobs
```

### Xem chi tiết log mới nhất và link từng file của 1 job (thêm `--cancel` để hủy)
```bash
colab jobs bg_xxxxxxxx
```

### Đẩy ngay file/thư mục bất kỳ từ Colab lên Google Drive 60 TB lấy link tải
```bash
colab save -s train1 /content/checkpoints/best_model.pt /content/bai_tap_ket_qua.ipynb --label ket-qua-v1
```

### Xem lại toàn bộ link Google Drive kết quả đã lưu
```bash
colab artifacts
```

---

## 6. Tích hợp cho AI Coding Agents (`SKILL.md` và `colab-mcp`)

- **Dùng CLI + Skill (khuyên dùng):** Cài gói + chạy `colab login` ngoài terminal, sau đó đưa [`SKILL.md`](./SKILL.md) cho Agent.
- **Hoặc gắn MCP Server (`colab-mcp`):**
```json
{
  "mcpServers": {
    "colab-hub": {
      "command": "colab-mcp"
    }
  }
}
```
*(16 MCP tools: `colab_status`, `colab_usage`, `colab_sessions`, `colab_new`, `colab_exec`, `colab_install`, `colab_ls`, `colab_upload`, `colab_download`, `colab_rm`, `colab_keepalive`, `colab_stop`, `colab_save`, `colab_artifacts`, `colab_submit`, `colab_jobs`.)*

---

## 7. Xử lý lỗi thường gặp và Bảo mật

| Lỗi | Nguyên nhân và Cách xử lý |
| :--- | :--- |
| `HTTP 401: API Key không hợp lệ` | Chạy lại `colab login` và dán đúng API Key. |
| `HTTP 403: hết hạn mức CU` / `không được phép dùng GPU` | Kiểm tra bằng `colab usage`; liên hệ quản trị viên nếu cần mở rộng. |
| `HTTP 429: Đã đạt giới hạn phiên đồng thời` | Chạy `colab sessions` và tắt bớt phiên cũ bằng `colab stop -s <tên>`. |
| `HTTP 503: Không cấp được '<GPU>' lúc này` | Hết slot tạm thời; tăng `--wait 20m` hoặc chuyển sang `L4` / `G4` / `T4`. |
| `HTTP 413: File quá lớn (> 50 MB)` | Tải trực tiếp vào Colab bằng `gdown`/`hf` ([docs/WORKFLOWS.md](./docs/WORKFLOWS.md)); kéo về dùng `--direct` hoặc `colab save`. |
| `RemoteDisconnected` sau ~20 phút trên `colab exec` | Proxy đồng bộ ngắt sau mốc 20 phút (`1200s`). Tác vụ `> 15 phút` hãy dùng `colab submit` (Mục 5) hoặc `nohup` ([docs/WORKFLOWS.md](./docs/WORKFLOWS.md)). |
| `Timeout TLS` / `Không kết nối được tới Broker` | Chạy `pip install --upgrade git+https://github.com/khoinguyen59/colab-cli-hub.git` và `colab login --url https://nguyentrongkhoi.cv` (hoặc đặt `COLAB_HUB_URL="https://nguyentrongkhoi.cv"`). Endpoint kiểm tra trạng thái dịch vụ là `GET /api/health`. |

**Bảo mật:** Không bao giờ commit `~/.colab-hub/config.json` hoặc chia sẻ `ck_live_...`. Mỗi API Key được cách ly hoàn toàn phiên chạy và thư mục kết quả.
