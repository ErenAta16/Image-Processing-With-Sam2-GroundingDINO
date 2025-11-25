// API endpoint
const API_URL = 'http://localhost:8000';

// DOM elements
const uploadArea = document.getElementById('uploadArea');
const imageInput = document.getElementById('imageInput');
const previewImage = document.getElementById('previewImage');
const promptInput = document.getElementById('promptInput');
const boxThreshold = document.getElementById('boxThreshold');
const boxThresholdValue = document.getElementById('boxThresholdValue');
const textThreshold = document.getElementById('textThreshold');
const textThresholdValue = document.getElementById('textThresholdValue');
const multimaskCheck = document.getElementById('multimaskCheck');
const processButton = document.getElementById('processButton');
const resultsSection = document.getElementById('resultsSection');
const errorMessage = document.getElementById('errorMessage');
const detectionCount = document.getElementById('detectionCount');
const boxesImage = document.getElementById('boxesImage');
const masksImage = document.getElementById('masksImage');
const originalImage = document.getElementById('originalImage');
const resultsDetails = document.getElementById('resultsDetails');

// Tab switching
const tabButtons = document.querySelectorAll('.tab-button');
tabButtons.forEach(button => {
    button.addEventListener('click', () => {
        const tabName = button.dataset.tab;
        
        // Update active tab button
        tabButtons.forEach(btn => btn.classList.remove('active'));
        button.classList.add('active');
        
        // Update active tab content
        document.querySelectorAll('.tab-content').forEach(content => {
            content.classList.remove('active');
        });
        document.getElementById(`${tabName}Tab`).classList.add('active');
    });
});

// Upload area click
uploadArea.addEventListener('click', () => {
    imageInput.click();
});

// File input change
imageInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
});

// Drag and drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleFile(file);
    }
});

// Handle file
function handleFile(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        previewImage.style.display = 'block';
        uploadArea.querySelector('.upload-placeholder').style.display = 'none';
        processButton.disabled = false;
        hideError();
    };
    reader.readAsDataURL(file);
}

// Threshold value updates
boxThreshold.addEventListener('input', (e) => {
    boxThresholdValue.textContent = parseFloat(e.target.value).toFixed(2);
});

textThreshold.addEventListener('input', (e) => {
    textThresholdValue.textContent = parseFloat(e.target.value).toFixed(2);
});

// Process button
processButton.addEventListener('click', async () => {
    if (!imageInput.files[0]) {
        showError('Lütfen bir görüntü seçin');
        return;
    }
    
    if (!promptInput.value.trim()) {
        showError('Lütfen bir prompt girin');
        return;
    }
    
    await processImage();
});

// Process image
async function processImage() {
    const formData = new FormData();
    formData.append('file', imageInput.files[0]);
    formData.append('prompt', promptInput.value);
    formData.append('box_threshold', parseFloat(boxThreshold.value));
    formData.append('text_threshold', parseFloat(textThreshold.value));
    formData.append('multimask', multimaskCheck.checked);
    
    // Show loading state
    processButton.disabled = true;
    processButton.querySelector('.button-text').style.display = 'none';
    processButton.querySelector('.button-loader').style.display = 'inline';
    hideError();
    resultsSection.style.display = 'none';
    
    try {
        const response = await fetch(`${API_URL}/process`, {
            method: 'POST',
            body: formData,
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.detail || 'İşlem başarısız oldu');
        }
        
        if (!data.success) {
            showError(data.message || 'Nesne tespit edilemedi');
            return;
        }
        
        // Display results
        displayResults(data);
        
    } catch (error) {
        console.error('Error:', error);
        showError(`Hata: ${error.message}`);
    } finally {
        // Reset button state
        processButton.disabled = false;
        processButton.querySelector('.button-text').style.display = 'inline';
        processButton.querySelector('.button-loader').style.display = 'none';
    }
}

// Display results
function displayResults(data) {
    // Update images
    originalImage.src = data.original_image;
    boxesImage.src = data.boxes_image;
    masksImage.src = data.masks_image;
    
    // Update detection count
    detectionCount.textContent = `${data.detections} nesne tespit edildi`;
    
    // Display results details
    resultsDetails.innerHTML = '';
    
    if (data.results && data.results.length > 0) {
        data.results.forEach((result, index) => {
            const item = document.createElement('div');
            item.className = 'detection-item';
            item.innerHTML = `
                <h3>${result.phrase || `Nesne ${index + 1}`}</h3>
                <p><strong>Güven Skoru:</strong> ${(result.confidence * 100).toFixed(1)}%</p>
                <p><strong>Maske Skoru:</strong> ${(result.mask_score * 100).toFixed(1)}%</p>
            `;
            resultsDetails.appendChild(item);
        });
    }
    
    // Show results section
    resultsSection.style.display = 'block';
    
    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// Show error
function showError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = 'block';
    errorMessage.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// Hide error
function hideError() {
    errorMessage.style.display = 'none';
}

// Check API health on load
async function checkHealth() {
    try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();
        if (!data.models_loaded) {
            showError('Modeller yükleniyor, lütfen bekleyin...');
        } else {
            console.log('✅ Backend bağlantısı başarılı!');
        }
    } catch (error) {
        console.error('Backend bağlantı hatası:', error);
        const errorMsg = `Backend bağlantısı kurulamadı. 
        
Lütfen kontrol edin:
1. Backend çalışıyor mu? (python start_server.py)
2. Frontend HTTP sunucusu üzerinden açıldı mı? (python start_frontend.py)
3. Tarayıcı konsolunda (F12) hata var mı?

Backend URL: ${API_URL}`;
        showError(errorMsg);
    }
}

// Check health on page load
checkHealth();

