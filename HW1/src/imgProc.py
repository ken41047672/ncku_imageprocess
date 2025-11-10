import cv2
import numpy as np
import math

def average_filter(cv_image, kernel_size=(5, 5)):
    return cv2.blur(cv_image, kernel_size)

def median_filter(cv_image, kernel_size=5):
    return cv2.medianBlur(cv_image, kernel_size)

def fft_filter(cv_image):
    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
  
    dft_shift = np.fft.fftshift(dft)

    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    
    mask = np.zeros((rows, cols, 2), np.uint8)
    cutoff_frequency = 30
    center = [crow, ccol]
    x, y = np.ogrid[:rows, :cols]
    mask_area = (x - center[0])**2 + (y - center[1])**2 <= cutoff_frequency**2
    mask[mask_area] = 1

    fshift = dft_shift * mask
    
    f_ishift = np.fft.ifftshift(fshift)
    img_back = cv2.idft(f_ishift)
    img_back = cv2.magnitude(img_back[:,:,0], img_back[:,:,1])
    
    img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
    img_back = np.uint8(img_back)
    return img_back

def sobel_sharp(cv_image):
    
    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)    
    # Sobel 運算子

    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    # 轉換為影像原本儲存的格式 uint8
    absX = cv2.convertScaleAbs(sobel_x)
    absY = cv2.convertScaleAbs(sobel_y)

    # 將兩個軸向的測邊結果相加，形成完整輪廓
    dst = cv2.addWeighted(absX, 0.5, absY, 0.5, 0)

    return dst

def fft_sharp(cv_image):

    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    
    # 獲取圖像尺寸
    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    
    # 創建高通濾波器（保留高頻，去除低頻）
    # 使用高斯高通濾波器
    radius = 30  # 可調整此參數
    
    # 創建坐標網格
    x = np.arange(cols)
    y = np.arange(rows)
    X, Y = np.meshgrid(x, y)
    
    # 計算到中心的距離
    D = np.sqrt((X - ccol)**2 + (Y - crow)**2)
    
    # 高斯高通濾波器: 1 - exp(-(D^2)/(2*D0^2))
    D0 = radius
    gaussian_hpf = 1 - np.exp(-(D**2) / (2 * (D0**2)))
    
    # 擴展到兩個通道
    mask = np.zeros((rows, cols, 2), dtype=np.float32)
    mask[:, :, 0] = gaussian_hpf
    mask[:, :, 1] = gaussian_hpf
    
    # 應用高通濾波器
    fshift_filtered = dft_shift * mask
    
    # 逆傅里葉變換
    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = cv2.idft(f_ishift)
    img_back = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])
    
    # 歸一化
    img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
    img_back = np.uint8(img_back)
    
    # 將高頻細節加到原圖像上
    gray_float = gray.astype(np.float32)
    detail = img_back.astype(np.float32)
    
    # 銳化 = 原圖 + 高頻細節
    sharpened = gray_float + detail
    sharpened = np.clip(sharpened, 0, 255)
    sharpened = np.uint8(sharpened)
    return sharpened

def gaussian_filter(cv_image):
    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    kernel_size = (5, 5)
    return cv2.GaussianBlur(gray, kernel_size, 0)

def fft_lowpass_filter(cv_image):
    
    gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    
    rows, cols = gray.shape
    crow, ccol = rows // 2, cols // 2
    
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)

    D0=30
    H = np.zeros((rows, cols, 2), np.float32)

    for i in range(rows):
        for j in range(cols):
            
            D_sq = (i - crow)**2 + (j - ccol)**2
            
            H[i, j] = math.exp(-D_sq / (2 * D0**2))
            
    fshift_filtered = dft_shift * H

    f_ishift = np.fft.ifftshift(fshift_filtered)
    
    img_back = cv2.idft(f_ishift, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
    
    img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
    final_result = img_back.astype(np.uint8)

    return final_result