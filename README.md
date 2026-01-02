# Speech Denoising System

Hệ thống web khử nhiễu âm thanh sử dụng Deep Learning.

## Tính năng

- 🎤 Upload file audio (WAV, MP3, FLAC, OGG, M4A)
- 🔄 Xử lý khử nhiễu tự động
- 🎧 Nghe và so sánh audio gốc và đã khử nhiễu
- ⬇️ Tải xuống kết quả

## Cài đặt

### 1. Cài đặt Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Chuẩn bị model

Đảm bảo file model `best_model_denoise.pt` đã có trong thư mục gốc của project.

### 3. Điều chỉnh model architecture (nếu cần)

Nếu model của bạn có kiến trúc khác với placeholder trong code, bạn cần chỉnh sửa hàm `load_model()` trong file `app.py` để load đúng kiến trúc model của bạn.

Ví dụ, nếu bạn biết kiến trúc model, bạn có thể thay thế class `SimpleDenoiseModel` bằng kiến trúc thực tế:

```python
# Thay thế phần này trong app.py
class YourDenoiseModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Định nghĩa kiến trúc model của bạn ở đây
        pass
    
    def forward(self, x):
        # Định nghĩa forward pass
        return x
```

## Chạy ứng dụng

```bash
python app.py
```

Sau đó mở trình duyệt và truy cập: `http://localhost:5000`

## Cấu trúc thư mục

```
Speech_Denoising/
├── app.py                 # Backend Flask server
├── best_model_denoise.pt  # Model đã train
├── requirements.txt       # Python dependencies
├── README.md             # File hướng dẫn
├── templates/
│   └── index.html        # Frontend HTML
├── static/
│   ├── style.css         # CSS styling
│   └── script.js         # JavaScript logic
├── uploads/              # Thư mục lưu file upload (tự động tạo)
└── outputs/              # Thư mục lưu kết quả (tự động tạo)
```

## Sử dụng

1. Mở trình duyệt và truy cập `http://localhost:5000`
2. Chọn hoặc kéo thả file audio vào vùng upload
3. Nhấn nút "Xử lý khử nhiễu"
4. Chờ quá trình xử lý hoàn tất
5. Nghe và so sánh audio gốc với audio đã khử nhiễu
6. Tải xuống kết quả nếu hài lòng

## Lưu ý

- Model cần được load thành công trước khi có thể xử lý audio
- File audio sẽ được resample về 16kHz nếu cần
- Kích thước file tối đa: 50MB
- Model sẽ tự động sử dụng GPU nếu có, nếu không sẽ dùng CPU

## Troubleshooting

### Model không load được

Kiểm tra và điều chỉnh hàm `load_model()` trong `app.py` để phù hợp với kiến trúc model của bạn.

### Lỗi xử lý audio

Đảm bảo các thư viện `librosa` và `soundfile` đã được cài đặt đúng. Trên Windows, có thể cần cài thêm `pip install librosa soundfile`.

### Port đã được sử dụng

Nếu port 5000 đã được sử dụng, bạn có thể thay đổi trong dòng cuối của `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5001)  # Đổi port
```

