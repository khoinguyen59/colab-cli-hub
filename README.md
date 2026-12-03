# Colab CLI Hub

Điều khiển **Google Colab GPU (`T4`, `L4`, `G4`, `A100`, `H100`, `TPU`, `CPU`)** trực tiếp từ terminal hoặc từ các **AI Coding Agents** (Antigravity, Claude Code, Cursor, Codex, Windsurf...) chỉ bằng **1 API Key** — **không cần mở trình duyệt, không cần cài `google-colab-cli`, không cần cấu hình Google OAuth JSON**.

- **Không phụ thuộc thư viện ngoài** (chỉ dùng Python chuẩn `>= 3.10`).
- Tương thích hoàn toàn cho cả **người dùng gõ lệnh (`colab ...`)** lẫn **AI Agent tự chạy** (qua `SKILL.md` / `AGENTS.md` hoặc **MCP Server `colab-mcp`**).
- Hỗ trợ đẩy/kéo file nhỏ (`<= 50 MB`) trực tiếp và **tải checkpoint nặng hàng GB trực tiếp từ Colab (`colab pull --direct`)** không qua máy chủ trung gian.

---

## 1. Cài đặt & Đăng nhập (2 dòng)

### Yêu cầu
- Python `>= 3.10` (Windows, macOS hoặc Linux).
- Một **API Key (`ck_live_...`)** do quản trị viên cấp.

### Cài đặt trực tiếp từ GitHub
```bash
pip install git+https://github.com/khoinguyen59/colab-cli-hub.git
```

*(Hoặc clone về máy cài chế độ editable:)*
```bash
git clone https://github.com/khoinguyen59/colab-cli-hub.git
cd colab-cli-hub
pip install -e .
```

### Đăng nhập 1 lần (chỉ cần nhập API Key)
Gõ lệnh `colab login` rồi nhấn **Enter**, hệ thống sẽ tự xuống dòng hỏi riêng `Nhập API Key:` *(ẩn ký tự)* — dán key vào và nhấn **Enter** là dùng ngay như `google-colab-cli`:
```text
$ colab login
Nhập API Key: ********
Đăng nhập thành công! Đã lưu cấu hình tại: ~/.colab-hub/config.json
  Key:                nhom-vla (k_nhom_vla_xxxxxx)
  CU đã dùng:         0.00 / 100.00 CU
  GPU cho phép:       T4, L4, G4
  Giới hạn song song: 2 phiên
```

*(Để đăng xuất / đổi key: chạy `colab logout` hoặc chạy lại `colab login`. Để cập nhật phiên bản mới nhất: `pip install --upgrade git+https://github.com/khoinguyen59/colab-cli-hub.git`. Với CI/CD tự động có thể đặt biến môi trường `COLAB_HUB_KEY="ck_live_..."`.)*

---

## 2. Hướng dẫn sử dụng nhanh các lệnh CLI

Mọi lệnh đều hỗ trợ cờ `--json` để xuất dữ liệu JSON sạch cho script hoặc AI Agent.

### Kiểm tra hạn mức CU & quyền GPU
```bash
colab status
```

### Bật GPU Google Colab mới
```bash
# GPU T4 (tiết kiệm CU)
colab new -s train1 -g T4

# GPU L4 (24 GB VRAM)
colab new -s train1 -g L4

# GPU G4 (RTX PRO 6000 Blackwell ~96 GB VRAM) / A100 / H100
colab new -s train1 -g G4
colab new -s train1 -g A100 --high-mem
```

> **Lưu ý thời gian cấp máy:** `T4` thường có ngay trong `3–10 giây`. Với GPU lớn (`L4`, `G4`, `A100`, `H100`), hệ thống Broker sẽ tự động chờ warm-up và tự động chuyển dự phòng sang tài khoản kế tiếp nếu tài khoản chính đang bận — quá trình này có thể mất `1–2 phút`, hãy kiên nhẫn chờ lệnh trả về.

### Chạy lệnh Shell & Script Python trên GPU Colab
```bash
# Chạy nhanh lệnh bash shell
colab run -s train1 "nvidia-smi"

# Chạy đoạn mã Python trực tiếp
colab exec -s train1 "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Chạy một file script Python cục bộ trên GPU Colab
colab exec -s train1 -f ./train.py --timeout 1800
```

### Đẩy code & Kéo kết quả nhẹ (`<= 50 MB`)
```bash
# Đẩy script/config lên /content
colab push -s train1 ./train.py /content/train.py

# Kéo kết quả (log, metrics.json, ảnh, file .ipynb) về máy
colab pull -s train1 /content/metrics.json ./metrics.json
```

### Chạy file Notebook (`.ipynb`) & Tải file Notebook kết quả về máy
Nếu bạn cần chạy nguyên file `.ipynb` trên GPU Colab rồi tải lại file `.ipynb` đã lưu sẵn toàn bộ output (log, bảng số liệu, biểu đồ trong từng cell):

```bash
# 1. Đẩy file notebook gốc lên Colab
colab push -s train1 ./bai_tap.ipynb /content/bai_tap.ipynb

# 2. Chạy toàn bộ các cell trên GPU và xuất ra file notebook kết quả
colab run -s train1 "jupyter nbconvert --to notebook --execute /content/bai_tap.ipynb --output /content/bai_tap_ket_qua.ipynb --ExecutePreprocessor.timeout=-1" --timeout 1800

# (Nếu notebook chạy lâu nhiều giờ, chạy nền bằng nohup rồi theo dõi log:)
# colab run -s train1 "nohup jupyter nbconvert --to notebook --execute /content/bai_tap.ipynb --output /content/bai_tap_ket_qua.ipynb --ExecutePreprocessor.timeout=-1 > /content/nb.log 2>&1 < /dev/null &"
# colab run -s train1 "tail -n 20 /content/nb.log"

# 3. Tải file notebook kết quả về máy
colab pull -s train1 /content/bai_tap_ket_qua.ipynb ./bai_tap_ket_qua.ipynb

# (Nếu file .ipynb kết quả > 50 MB do chứa nhiều ảnh lớn, thêm cờ --direct:)
# colab pull -s train1 /content/bai_tap_ket_qua.ipynb ./bai_tap_ket_qua.ipynb --direct
```

*(Ngoài ra có thể nén toàn bộ thư mục kết quả `zip -r /content/results.zip /content/outputs` rồi kéo 1 lần bằng `colab pull` hoặc `colab pull --direct`.)*

### Quản lý & Tắt GPU (RẤT QUAN TRỌNG)
```bash
# Xem các phiên đang chạy của API Key hiện tại
colab list

# Giữ sống phiên khi chạy job dài
colab keepalive -s train1

# Tắt & giải phóng GPU ngay khi chạy xong (để không tiêu hao CU oan)
colab stop -s train1
```

> **Cảnh báo quan trọng:** Ổ đĩa `/content` trên Google Colab là **tạm thời** — toàn bộ dữ liệu trên `/content` sẽ bị xóa ngay khi gọi `colab stop` hoặc khi Google hết thời lượng phiên. Luôn kéo kết quả / đẩy checkpoint ra ngoài **trước khi tắt GPU**.

---

## 3. Quy trình chuẩn khi Train Dataset nặng (ví dụ file `.zip` 7 GB) & Lưu Checkpoint

**Tuyệt đối không** dùng `colab push` / `colab pull` thường cho file `> 50 MB` (hệ thống chặn ở mức `50 MB` để tránh nghẽn proxy). Hãy tách luồng dữ liệu nặng chạy trực tiếp trên mạng tốc độ cao của Google Colab (`200–500 MB/s`):

### Bước A — Tải dataset nặng (`7 GB .zip`) trực tiếp vào Colab
**Cách 1: Từ Google Drive (link chia sẻ Public — "Bất kỳ ai có đường liên kết")**
```bash
colab run -s train1 "pip install -q gdown && gdown --fuzzy 'https://drive.google.com/file/d/<FILE_ID>/view?usp=sharing' -O /content/dataset.zip && unzip -q /content/dataset.zip -d /content/data"
```
> *Lưu ý:* Nếu link Drive public bị tải lặp lại quá nhiều lần trong ngày, Google có thể báo giới hạn lượt tải tạm thời (*"Too many users have viewed or downloaded this file recently"*). Nếu train lặp lại nhiều lần, hãy dùng Cách 2 (HuggingFace).

**Cách 2: Từ HuggingFace Datasets (Khuyên dùng cho dataset > 5 GB / chạy nhiều lần)**
```bash
colab run -s train1 "pip install -q huggingface_hub && HF_TOKEN=<YOUR_HF_TOKEN> hf download <user/dataset-repo> dataset.zip --repo-type dataset --local-dir /content"
```

### Bước B — Chạy Train nền (`nohup`) cho tác vụ kéo dài nhiều giờ
Không nên giữ 1 lệnh `colab exec` chạy liên tục nhiều giờ (dễ đứt kết nối HTTP). Thay vào đó hãy chạy nền trên Colab rồi kiểm tra log định kỳ:
```bash
# 1. Khởi chạy train dưới nền
colab run -s train1 "nohup python /content/train.py > /content/train.log 2>&1 < /dev/null & echo PID=\$!"

# 2. Xem tiến độ log bất cứ lúc nào
colab run -s train1 "tail -n 30 /content/train.log"

# 3. Kiểm tra tiến trình còn sống & GPU utilization
colab run -s train1 "ps aux | grep train.py | grep -v grep; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv"

# 4. Giữ sống phiên định kỳ (mỗi 30–45 phút)
colab keepalive -s train1
```

### Bước C — Tải Checkpoint / Weight nặng (`500 MB – 10 GB`) về máy

**Cách 1: Tải thẳng từ Colab về máy không cần tài khoản ngoài (`colab pull --direct`)**
```bash
colab pull -s train1 /content/checkpoints/best_model.pt ./best_model.pt --direct
```
Lệnh này sẽ tự mở 1 đường hầm HTTPS tạm thời (có token xác thực 1 lần, tự hủy sau 15 phút) ngay trên máy ảo Colab để máy của bạn **tải trực tiếp từ Google Colab về**, không đi qua máy chủ trung gian.

**Cách 2: Đẩy thẳng checkpoint từng epoch lên HuggingFace Private Repo (Khuyên dùng khi train dài)**
```bash
colab run -s train1 "HF_TOKEN=<YOUR_HF_TOKEN> python -c \"from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='/content/checkpoints/best.pt', path_in_repo='best.pt', repo_id='<user/my-checkpoints>', repo_type='model')\""
```
*Ưu điểm:* Kể cả Google Colab đột ngột ngắt phiên giữa đêm, toàn bộ checkpoint đã lưu an toàn trên repo Private của bạn.

### Bước D — Tắt GPU sau khi đã lấy xong kết quả
```bash
colab stop -s train1
```

---

## 4. Tích hợp cho AI Coding Agents (Antigravity, Claude Code, Cursor, Codex...)

Bạn có **2 cách** để AI Agent tự động thuê GPU, đẩy code train, theo dõi log và tải kết quả:

### Cách 1: Dùng Skill / Hướng dẫn sẵn (`SKILL.md` + `AGENTS.md`) — khuyên dùng nhất
1. Cài package và đăng nhập 1 lần ngoài terminal:
   ```bash
   pip install git+https://github.com/khoinguyen59/colab-cli-hub.git
   colab login
   ```
   *(Nhấn Enter → dán API Key → nhấn Enter.)*
2. Copy file [`SKILL.md`](./SKILL.md) vào thư mục skills của Agent (hoặc nhắc Agent đọc `SKILL.md` trong repo này).
3. Từ đó bạn chỉ cần ra lệnh tự nhiên cho Agent, ví dụ:
   > *"Hãy thuê 1 GPU L4 trên Colab bằng `colab`, tải dataset từ link Drive này, chạy `train.py` dưới nền, theo dõi đến khi xong rồi kéo `metrics.json` và `best.pt` về, cuối cùng nhớ `colab stop`."*

### Cách 2: Gắn MCP Server (`colab-mcp`)
Nếu đã chạy `colab login` trước đó, chỉ cần cấu hình gọn đúng 1 dòng lệnh:
```json
{
  "mcpServers": {
    "colab-hub": {
      "command": "colab-mcp"
    }
  }
}
```
*(Hoặc truyền trực tiếp `COLAB_HUB_KEY` qua `env` nếu chưa chạy `colab login`.)*

Danh sách các MCP tools được cung cấp:
- `colab_status` — xem hạn mức CU & quyền GPU
- `colab_list` — xem các phiên đang chạy
- `colab_new` — bật GPU/TPU mới
- `colab_exec` — chạy Python hoặc bash shell (`shell: true`)
- `colab_push` — tải file nhỏ (`<= 50 MB`) lên Colab
- `colab_pull` — kéo file về (đặt `direct: true` cho file nặng `> 50 MB`)
- `colab_keepalive` — giữ sống phiên
- `colab_stop` — tắt và giải phóng GPU

---

## 5. Xử lý lỗi thường gặp (Troubleshooting)

| Lỗi | Nguyên nhân & Cách xử lý |
| :--- | :--- |
| `HTTP 401: API Key không hợp lệ` | Kiểm tra lại key và chạy lại `colab login` để nhập key mới. |
| `HTTP 403: API Key đã dùng hết hạn mức CU` | Key đã đạt trần CU do quản trị viên đặt. Liên hệ quản trị viên để nâng hạn mức. |
| `HTTP 403: không được phép dùng '<GPU>'` | Chạy `colab status` để xem danh sách GPU được cấp phép cho key của bạn. |
| `HTTP 429: Đã đạt giới hạn phiên đồng thời` | Chạy `colab list` và tắt bớt phiên cũ bằng `colab stop -s <tên>` trước khi mở mới. |
| `HTTP 503: Không cấp được '<GPU>' lúc này` | Google Colab đang tạm hết slot loại GPU đó (ví dụ `A100`/`H100`). Hãy thử lại sau ít phút hoặc chuyển sang `G4` / `L4` / `T4`. |
| `HTTP 413: File quá lớn (> 50 MB)` | Không đẩy/kéo file > 50 MB qua Broker. Dùng `gdown`/HuggingFace để tải vào Colab và dùng `colab pull --direct` để kéo về. |

---

## 6. Bảo mật
- **Không bao giờ** commit file `~/.colab-hub/config.json` hay chia sẻ `ck_live_...` lên GitHub.
- Mỗi API Key bị cách ly hoàn toàn: bạn chỉ thấy và điều khiển được các phiên do chính API Key của bạn tạo ra.
- Repo này chỉ chứa mã nguồn Client & MCP thuần túy — không chứa bất kỳ khóa truy cập, IP VPS, SSH key hay tài khoản Google nào.
