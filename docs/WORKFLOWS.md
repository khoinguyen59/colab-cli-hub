# Quy trình chuẩn khi Train Dataset nặng (> 50 MB) và Chạy nền thủ công (`nohup`)

[<- Quay lại README.md](../README.md)

> **Lưu ý:** **Không dùng** `colab upload` cho dataset `> 50 MB` (giới hạn `50 MB` qua proxy). Hãy tải trực tiếp vào máy ảo Colab bằng mạng tốc độ cao của Google (`200-500 MB/s`). Với job chạy dài `> 15 phút`, nên ưu tiên `colab submit` (tự động giữ phiên và lưu kết quả lên Google Drive 60 TB) hoặc chạy nền thủ công bằng `nohup` như hướng dẫn bên dưới.

---

## 1. Tải dataset nặng trực tiếp vào Colab

### Cách 1: Tải từ Google Drive (link chia sẻ Public - "Bất kỳ ai có đường liên kết")
```bash
colab exec -s train1 --shell "pip install -q gdown && gdown --fuzzy 'https://drive.google.com/file/d/<FILE_ID>/view?usp=sharing' -O /content/dataset.zip && unzip -q /content/dataset.zip -d /content/data"
```
> *Lưu ý:* Nếu link Drive bị tải lặp quá nhiều lần trong ngày, Google có thể tạm giới hạn lượt tải. Nếu train nhiều lần, hãy dùng Cách 2.

### Cách 2: Tải từ HuggingFace Datasets (khuyên dùng cho dataset > 5 GB)
```bash
colab exec -s train1 --shell "pip install -q huggingface_hub && HF_TOKEN=<YOUR_HF_TOKEN> hf download <user/dataset-repo> dataset.zip --repo-type dataset --local-dir /content"
```

---

## 2. Chạy Train dài nhiều giờ dưới nền thủ công (`nohup`)

*(Nếu bạn muốn tắt máy tính đi ngủ và tự lưu kết quả lên Google Drive 60 TB, hãy dùng `colab submit` trong [README.md](../README.md#5-chạy-treo-xuyên-đêm-và-lưu-kết-quả-lên-google-drive-60-tb-submit-jobs-save-artifacts).)*

### Khởi chạy script Python dưới nền
```bash
colab exec -s train1 --shell "nohup python3 /content/train.py > /content/train.log 2>&1 < /dev/null & echo PID=\$!"
```

### Theo dõi log huấn luyện
```bash
colab exec -s train1 --shell "tail -n 30 /content/train.log"
```

### Kiểm tra tiến trình còn sống và mức dùng GPU
```bash
colab exec -s train1 --shell "ps aux | grep train.py | grep -v grep; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv"
```

### Giữ sống phiên định kỳ (mỗi 30-45 phút)
```bash
colab keepalive -s train1
```

---

## 3. Lấy Checkpoint và Kết quả nặng về máy (hoặc đẩy lên Drive / HuggingFace)

### Cách 1: Đẩy thẳng lên Google Drive 60 TB lấy link tải công khai
```bash
colab save -s train1 /content/checkpoints/best_model.pt /content/outputs --label ket-qua-v1
```

### Cách 2: Tải file checkpoint / model nặng (`> 50 MB`) trực tiếp từ Colab về máy
```bash
colab download -s train1 /content/checkpoints/best_model.pt ./best_model.pt --direct
```

### Nén cả thư mục kết quả trên Colab thành file `.zip`
```bash
colab exec -s train1 --shell "zip -r /content/results.zip /content/outputs"
```

### Tải file `.zip` kết quả đã nén về máy
```bash
colab download -s train1 /content/results.zip ./results.zip --direct
```

### Cách 3: Đẩy checkpoint từng epoch lên HuggingFace Private Repo (khuyên dùng khi train dài)
```bash
colab exec -s train1 --shell "HF_TOKEN=<YOUR_HF_TOKEN> python3 -c \"from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='/content/checkpoints/best.pt', path_in_repo='best.pt', repo_id='<user/my-checkpoints>', repo_type='model')\""
```

---

## 4. Tắt GPU sau khi lấy xong kết quả
```bash
colab stop -s train1
```
