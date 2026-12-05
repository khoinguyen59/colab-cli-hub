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
- **Mặc định (không truyền `--high-mem`):** chạy ở chế độ **Standard RAM** (tiết kiệm Compute Units hơn).
- **Thêm cờ `--high-mem`** (hỗ trợ trên cả `colab new`, `colab run`, `colab submit`): yêu cầu máy **High-RAM** cho `CPU`, `T4`, `A100`, `G4`, `H100` (phù hợp khi load dataset lớn vào RAM hoặc tránh lỗi OOM RAM hệ thống).
- **Lưu ý:** Riêng `L4`, `v5e1`, `v6e1` trên Google Colab chỉ có sẵn 1 cấu hình High-RAM mặc định (có truyền `--high-mem` hay không đều giống nhau).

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

## 3. Thực thi code, Notebook và Cài thư viện (`exec`, `run`, `repl`, `install`)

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

## 4. Quản lý file trên Colab (`ls`, `upload`, `download`, `rm`, `edit`)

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

## 5. Chạy treo xuyên đêm (tắt máy đi ngủ) và Lưu kết quả lên Google Drive 30 TB (`submit`, `jobs`, `save`, `artifacts`)

Khi cần chạy huấn luyện hoặc chạy file notebook kéo dài nhiều giờ và muốn **tắt máy tính đi ngủ**, VPS Broker sẽ tự giữ phiên Colab (`keepalive` định kỳ mỗi 15 phút), theo dõi tiến trình, tự đẩy toàn bộ notebook kết quả (`.ipynb`), log, data và checkpoint nặng trực tiếp từ Colab lên **kho Google Drive 30 TB** (không tốn đĩa VPS), lưu sẵn **link Google Drive công khai** để sáng hôm sau bạn mở máy tính là vào tải về ngay.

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

### Đẩy ngay file/thư mục bất kỳ từ Colab lên Google Drive 30 TB để lấy link tải công khai
```bash
colab save -s train1 /content/checkpoints/best_model.pt /content/bai_tap_ket_qua.ipynb --label ket-qua-v1
```

### Xem lại toàn bộ link Google Drive kết quả đã lưu của bạn
```bash
colab artifacts
```

---

## 6. Quy trình chuẩn khi Train Dataset nặng (ví dụ `.zip` 7 GB) và Lưu Checkpoint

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

## 7. Tích hợp cho AI Coding Agents (Antigravity, Claude Code, Cursor, Codex...)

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

## 8. Xử lý lỗi thường gặp (Troubleshooting)

| Lỗi | Nguyên nhân và Cách xử lý |
| :--- | :--- |
| `HTTP 401: API Key không hợp lệ` | Chạy lại `colab login` và dán đúng API Key. |
| `HTTP 403: API Key đã dùng hết hạn mức CU` | Key đã đạt trần CU (`colab usage`). Liên hệ quản trị viên để nâng hạn mức. |
| `HTTP 403: không được phép dùng '<GPU>'` | Chạy `colab usage` để xem danh sách GPU/TPU được cấp phép cho key. |
| `HTTP 429: Đã đạt giới hạn phiên đồng thời` | Chạy `colab sessions` và tắt bớt phiên cũ bằng `colab stop -s <tên>`. |
| `HTTP 503: Không cấp được '<GPU>' lúc này` | Google Colab đang tạm hết slot GPU đó (`A100`/`H100`/`G4`). Thử tăng `--wait 20m` hoặc chuyển sang `L4` / `T4`. |
| `HTTP 413: File quá lớn (> 50 MB)` | Không tải lên qua `colab upload`; dùng `gdown`/`huggingface_hub` để tải vào Colab, và dùng `colab download --direct` để kéo về. |

---

## 9. Bảo mật
- **Không bao giờ** commit `~/.colab-hub/config.json` hay chia sẻ `ck_live_...` lên GitHub.
- Mỗi API Key bị cách ly hoàn toàn: chỉ nhìn thấy và điều khiển được các phiên do chính Key đó tạo ra.
- Repo này chỉ chứa mã nguồn Client và MCP thuần túy - không chứa khóa truy cập, IP máy chủ, SSH key hay tài khoản Google nào.
