# Ứng Dụng Hồi Quy Tuyến Tính Dự Đoán Sức Khỏe (Health Regression App)

Dự án xây dựng và triển khai ứng dụng hồi quy tuyến tính dự đoán nồng độ Cholesterol và phân tích chỉ số BMI sử dụng **scikit-learn**, **ipywidgets**, **Voilà** và **Render**, được tổ chức chuẩn theo tài liệu hướng dẫn thực hành.

---

## 1. Cấu Trúc Thư Mục Dự Án

```text
web3/
|-- app.ipynb                         # Notebook ứng dụng web Voilà (tuyệt đối không fit lại mô hình)
|-- bai3_health_regression.ipynb      # Notebook nghiên cứu, phân tích EDA và thử nghiệm ban đầu
|-- training/
|   |-- __init__.py
|   `-- train_model.py                # Script nạp dữ liệu, huấn luyện Pipeline và xuất artifact
|-- data/
|   `-- health.csv                    # Tập dữ liệu mẫu sức khỏe (age, bmi, chol)
|-- artifacts/
|   |-- linear_regression.joblib      # File artifact mô hình chính (chuẩn hóa tên theo tài liệu)
|   `-- health_regression.joblib      # File artifact dự phòng
|-- requirements.txt                  # Danh mục các thư viện phụ thuộc
|-- render.yaml                       # Cấu hình triển khai tự động lên Render
|-- .gitignore                        # Loại trừ các file rác, môi trường ảo và bí mật
`-- README.md                         # Hướng dẫn chi tiết sử dụng dự án
```

---

## 2. Nguyên Tắc Thiết Kế

1. **Tách biệt rõ ràng:**
   - Dữ liệu nguồn: nằm tại `data/`.
   - Mã huấn luyện: nằm tại `training/`.
   - Artifact mô hình: đóng gói lưu tại `artifacts/`.
   - Giao diện người dùng: định nghĩa trong `app.ipynb`.
2. **Quy trình triển khai:**
   - Huấn luyện mô hình cục bộ bằng `python -m training.train_model`.
   - Kiểm tra artifact sinh ra và commit vào Git repository.
   - Ứng dụng `app.ipynb` khi chạy trên dịch vụ Voilà/Render **chỉ nạp artifact để dự đoán**, tuyệt đối không chạy lại hàm `fit()` khi khởi động dịch vụ.

---

## 3. Hướng Dẫn Cài Đặt & Sử Dụng

### Bước 1: Khởi tạo môi trường ảo

**Trên macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Trên Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

### Bước 2: Huấn luyện mô hình & Sinh Artifact

Chạy lệnh sau từ thư mục gốc của dự án:
```bash
python -m training.train_model
```

Kiểm tra artifact đã được tạo:
```bash
python -c "import joblib; a=joblib.load('artifacts/linear_regression.joblib'); print(a.keys()); print(a['metrics'])"
```

---

### Bước 3: Chạy ứng dụng cục bộ bằng Voilà

```bash
voila app.ipynb --no-browser --port=8866
```

Mở trình duyệt truy cập: `http://localhost:8866`

Giao diện gồm có:
- **Widget 1:** Tính chỉ số BMI từ Chiều cao (`cm`) và Cân nặng (`kg`), phân loại thể trạng theo tiêu chuẩn WHO kèm thanh đo màu trực quan.
- **Widget 2:** Dự đoán nồng độ Cholesterol từ Chiều cao, Cân nặng và Tuổi tác sử dụng mô hình hồi quy 2 biến `chol ~ age + bmi`, kèm cảnh báo ngoại suy khi giá trị vượt miền dữ liệu huấn luyện.

---

### Bước 4: Triển khai lên Render

1. Khởi tạo Git và đẩy mã nguồn lên GitHub:
   ```bash
   git init
   git add .
   git commit -m "Triển khai ứng dụng hồi quy sức khỏe với Voilà và Render"
   git branch -M main
   git remote add origin <URL_REPOSITORY_CUA_BAN>
   git push -u origin main
   ```
2. Đăng nhập vào [Render Dashboard](https://dashboard.render.com).
3. Chọn **New +** -> **Blueprint**, kết nối với repository GitHub vừa đẩy lên.
4. Render sẽ tự động đọc file `render.yaml` và triển khai ứng dụng Voilà.
