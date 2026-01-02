import os
import torch
import torch.nn as nn
import torchaudio
import numpy as np
from flask import Flask, request, jsonify, send_from_directory, render_template
from werkzeug.utils import secure_filename
import librosa
import soundfile as sf
from datetime import datetime
import json
import collections

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'wav', 'mp3', 'flac', 'ogg', 'm4a'}

# Tạo thư mục nếu chưa tồn tại
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = None
model_path = 'best_model_denoise.pt'

# Define model architecture - khớp với SimpleUNet trong Colab
class UNetDenoiseModel(nn.Module):
    """Simple U-Net model for speech denoising - khớp với Colab"""
    def __init__(self):
        super(UNetDenoiseModel, self).__init__()
        
        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.LeakyReLU(0.2)
            )
        
        self.enc1 = conv_block(1, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = conv_block(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = conv_block(32, 64)
        self.pool3 = nn.MaxPool2d(2)
        self.bridge = conv_block(64, 128)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec3 = conv_block(128 + 64, 64)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec2 = conv_block(64 + 32, 32)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec1 = conv_block(32 + 16, 16)
        self.final = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        b = self.bridge(p3)
        u3 = self.up3(b)
        u3 = torch.cat([u3, e3], dim=1)
        d3 = self.dec3(u3)
        u2 = self.up2(d3)
        u2 = torch.cat([u2, e2], dim=1)
        d2 = self.dec2(u2)
        u1 = self.up1(d2)
        u1 = torch.cat([u1, e1], dim=1)
        d1 = self.dec1(u1)
        return self.final(d1)

def load_model():
    """Load the denoising model"""
    global model
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        # Kiểm tra xem checkpoint có phải là OrderedDict (state_dict trực tiếp) không
        if isinstance(checkpoint, collections.OrderedDict) or (isinstance(checkpoint, dict) and not any(k in checkpoint for k in ['model_state_dict', 'state_dict', 'model', 'epoch', 'optimizer'])):
            # Checkpoint là state_dict trực tiếp
            state_dict = checkpoint
            model = UNetDenoiseModel()
            model.load_state_dict(state_dict, strict=False)
            
        elif isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                # Tương tự như trên, nhưng state_dict nằm trong checkpoint
                state_dict = checkpoint['model_state_dict']
                model = UNetDenoiseModel()
                model.load_state_dict(state_dict, strict=False)
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                model = UNetDenoiseModel()
                model.load_state_dict(state_dict, strict=False)
            else:
                # Có thể là model object đã được save
                model = checkpoint
        else:
            # Model object trực tiếp
            model = checkpoint
        
        # Chuyển model sang device và set eval mode
        if hasattr(model, 'to'):
            model = model.to(device)
        if hasattr(model, 'eval'):
            model.eval()
        
        print(f"Model loaded successfully on {device}")
        return True
    except Exception as e:
        import traceback
        print(f"Error loading model: {e}")
        print(traceback.format_exc())
        print("Note: You may need to adjust the model architecture in load_model()")
        return False

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preprocess_audio_chunk(audio_chunk, n_fft=255, hop_length=62):
    """Preprocess một đoạn audio - giống Colab"""
    # Compute STFT
    spec = librosa.stft(audio_chunk, n_fft=n_fft, hop_length=hop_length)
    mag = np.abs(spec)
    phase = np.angle(spec)
    
    # Resize an toàn về 128x128 (giống Colab)
    h, w = mag.shape
    if w < 128:
        mag = librosa.util.fix_length(mag, size=128, axis=1)
        phase = librosa.util.fix_length(phase, size=128, axis=1)
    
    # Cắt chính xác 128x128 để đưa vào model (giống Colab)
    mag_in = mag[:128, :128]
    phase_in = phase[:128, :128]
    
    # Log scale (giống Colab: mag_log = np.log1p(mag_in))
    mag_log = np.log1p(mag_in)
    
    # Convert to tensor
    inp_tensor = torch.tensor(mag_log, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    
    return inp_tensor, phase_in, mag_in.shape

def process_long_audio(audio, sr=8000, chunk_len=8000):
    """Xử lý file audio dài - giống Colab"""
    global model
    if model is None:
        raise Exception("Model not loaded")
    
    # Padding để độ dài chia hết cho chunk_len
    total_len = len(audio)
    pad_len = int(np.ceil(total_len / chunk_len)) * chunk_len - total_len
    if pad_len > 0:
        audio = np.pad(audio, (0, pad_len), 'constant')
    
    # Chia nhỏ thành các đoạn
    chunks = np.split(audio, len(audio) // chunk_len)
    processed_chunks = []
    
    n_fft = 255
    hop_length = 62
    
    for i, chunk in enumerate(chunks):
        # Preprocess từng đoạn
        inp_tensor, phase_in, _ = preprocess_audio_chunk(chunk, n_fft, hop_length)
        inp_tensor = inp_tensor.to(device)
        
        # Inference
        with torch.no_grad():
            pred_tensor = model(inp_tensor)
        
        pred_spec = pred_tensor.squeeze().cpu().numpy()
        
        # Postprocess - giống Colab: mag_pred = np.expm1(pred_spec)
        mag_pred = np.expm1(pred_spec)
        
        # Đảm bảo không có giá trị âm
        mag_pred = np.maximum(mag_pred, 0)
        
        # Tái tạo âm thanh (dùng phase gốc của đoạn đó) - giống Colab
        stft_pred = mag_pred * np.exp(1j * phase_in)
        y_recon = librosa.istft(stft_pred, hop_length=hop_length)
        
        processed_chunks.append(y_recon)
    
    # Ghép lại
    full_audio = np.concatenate(processed_chunks)
    # Cắt bỏ phần padding thừa
    full_audio = full_audio[:total_len]
    
    return full_audio

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        safe_filename = f"{timestamp}_{filename}"
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)
        file.save(input_path)
        
        # Load audio file
        audio, sr = librosa.load(input_path, sr=8000, mono=True)
        
        # Xử lý file dài (giống Colab)
        denoised_audio = process_long_audio(audio, sr=8000)
        
        # Save denoised audio
        output_filename = f"denoised_{safe_filename.rsplit('.', 1)[0]}.wav"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
        sf.write(output_path, denoised_audio, sr)
        
        return jsonify({
            'success': True,
            'input_file': safe_filename,
            'output_file': output_filename,
            'sample_rate': int(sr),
            'duration': len(denoised_audio) / sr
        })
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Error in upload_file: {e}")
        print(error_trace)
        return jsonify({'error': str(e), 'traceback': error_trace}), 500

@app.route('/api/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename, as_attachment=True)

@app.route('/api/model_info', methods=['GET'])
def model_info():
    global model
    if model is None:
        return jsonify({'loaded': False, 'error': 'Model not loaded'}), 500
    
    try:
        model_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
        return jsonify({
            'loaded': True,
            'device': str(device),
            'model_size_mb': round(model_size, 2)
        })
    except Exception as e:
        return jsonify({'loaded': False, 'error': str(e)}), 500

if __name__ == '__main__':
    print("Loading model...")
    if load_model():
        print("Starting Flask server...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Warning: Model could not be loaded. Server will start but denoising may not work.")
        print("Please check the model architecture in load_model() function.")
        app.run(debug=True, host='0.0.0.0', port=5000)

