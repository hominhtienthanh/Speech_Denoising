const uploadBox = document.getElementById('uploadBox');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const originalAudio = document.getElementById('originalAudio');
const processBtn = document.getElementById('processBtn');
const btnText = document.getElementById('btnText');
const btnLoader = document.getElementById('btnLoader');
const resultSection = document.getElementById('resultSection');
const originalResult = document.getElementById('originalResult');
const denoisedResult = document.getElementById('denoisedResult');
const originalInfo = document.getElementById('originalInfo');
const denoisedInfo = document.getElementById('denoisedInfo');
const downloadBtn = document.getElementById('downloadBtn');
const statusMessage = document.getElementById('statusMessage');
const modelStatus = document.getElementById('modelStatus');

let selectedFile = null;

// Kiểm tra trạng thái model khi trang load
window.addEventListener('load', () => {
    checkModelStatus();
});

async function checkModelStatus() {
    try {
        const response = await fetch('/api/model_info');
        const data = await response.json();
        
        if (data.loaded) {
            modelStatus.textContent = `✅ Model đã sẵn sàng (${data.device}, ${data.model_size_mb}MB)`;
            modelStatus.className = 'model-status loaded';
        } else {
            modelStatus.textContent = `⚠️ Model chưa được load: ${data.error || 'Unknown error'}`;
            modelStatus.className = 'model-status error';
        }
    } catch (error) {
        modelStatus.textContent = '❌ Không thể kết nối đến server';
        modelStatus.className = 'model-status error';
    }
}

// Drag and drop
uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('dragover');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('dragover');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('dragover');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelect(files[0]);
    }
});

uploadBox.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelect(e.target.files[0]);
    }
});

function handleFileSelect(file) {
    // Kiểm tra loại file
    const allowedTypes = ['audio/wav', 'audio/mpeg', 'audio/mp3', 'audio/flac', 'audio/ogg', 'audio/m4a'];
    const fileExtension = file.name.split('.').pop().toLowerCase();
    const allowedExtensions = ['wav', 'mp3', 'flac', 'ogg', 'm4a'];
    
    if (!allowedExtensions.includes(fileExtension)) {
        showStatus('error', 'Định dạng file không được hỗ trợ. Vui lòng chọn file WAV, MP3, FLAC, OGG hoặc M4A.');
        return;
    }
    
    // Kiểm tra kích thước file (50MB)
    if (file.size > 50 * 1024 * 1024) {
        showStatus('error', 'File quá lớn. Vui lòng chọn file nhỏ hơn 50MB.');
        return;
    }
    
    selectedFile = file;
    fileName.textContent = file.name;
    originalAudio.src = URL.createObjectURL(file);
    fileInfo.style.display = 'block';
    processBtn.disabled = false;
    resultSection.style.display = 'none';
    hideStatus();
}

processBtn.addEventListener('click', async () => {
    if (!selectedFile) {
        showStatus('error', 'Vui lòng chọn file audio trước.');
        return;
    }
    
    // Disable button và hiển thị loading
    processBtn.disabled = true;
    btnText.textContent = 'Đang xử lý...';
    btnLoader.style.display = 'inline-block';
    hideStatus();
    
    try {
        // Tạo FormData để upload file
        const formData = new FormData();
        formData.append('file', selectedFile);
        
        // Gửi request đến server
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.ok && data.success) {
            // Hiển thị kết quả
            originalResult.src = originalAudio.src;
            originalInfo.textContent = `Thời lượng: ${data.duration.toFixed(2)}s | Sample rate: ${data.sample_rate}Hz`;
            
            // Load audio đã khử nhiễu
            const denoisedUrl = `/api/download/${data.output_file}`;
            denoisedResult.src = denoisedUrl;
            denoisedInfo.textContent = `Thời lượng: ${data.duration.toFixed(2)}s | Sample rate: ${data.sample_rate}Hz`;
            
            // Setup download button
            downloadBtn.href = denoisedUrl;
            downloadBtn.download = data.output_file;
            
            resultSection.style.display = 'block';
            showStatus('success', 'Khử nhiễu thành công! Bạn có thể nghe và tải xuống kết quả.');
            
            // Scroll to result
            resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        } else {
            showStatus('error', data.error || 'Có lỗi xảy ra khi xử lý file.');
        }
    } catch (error) {
        showStatus('error', `Lỗi kết nối: ${error.message}`);
    } finally {
        // Enable button và ẩn loading
        processBtn.disabled = false;
        btnText.textContent = 'Xử lý khử nhiễu';
        btnLoader.style.display = 'none';
    }
});

function showStatus(type, message) {
    statusMessage.textContent = message;
    statusMessage.className = `status-message ${type}`;
}

function hideStatus() {
    statusMessage.style.display = 'none';
    statusMessage.className = 'status-message';
}

