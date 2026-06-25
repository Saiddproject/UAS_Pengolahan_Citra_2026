"""
MODUL PREPROCESSING CITRA
Mencakup: Konversi Citra, Perbaikan Kualitas
- RGB → Grayscale
- RGB → Biner
- Histogram Equalization
- Contrast Stretching
- Brightness Adjustment
- Sharpening
"""

import cv2
import numpy as np


class Preprocessing:
    """Kelas untuk preprocessing citra digital."""
    
    @staticmethod
    def rgb_ke_grayscale(image_bgr):
        """
        Konversi citra RGB ke Grayscale.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
        
        Returns:
            Gambar grayscale
        """
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    
    @staticmethod
    def rgb_ke_biner(image_bgr, threshold=127):
        """
        Konversi citra RGB ke Biner (Hitam-Putih).
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
            threshold: Nilai threshold (default: 127)
        
        Returns:
            Gambar biner (0 dan 255)
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        _, biner = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        return biner
    
    @staticmethod
    def histogram_equalization(image_bgr):
        """
        Histogram Equalization untuk meningkatkan kontras.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
        
        Returns:
            Gambar dengan kontras yang ditingkatkan
        """
        img_yuv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YUV)
        img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    
    @staticmethod
    def contrast_stretching(image_bgr):
        """
        Contrast Stretching untuk memperlebar rentang intensitas.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
        
        Returns:
            Gambar dengan rentang intensitas yang diperlebar
        """
        img_float = image_bgr.astype(np.float32)
        min_val = img_float.min()
        max_val = img_float.max()
        if max_val - min_val == 0:
            return image_bgr
        stretched = (img_float - min_val) / (max_val - min_val) * 255
        return stretched.astype(np.uint8)
    
    @staticmethod
    def brightness_adjustment(image_bgr, beta=50):
        """
        Brightness Adjustment untuk mengatur kecerahan.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
            beta: Nilai penambahan kecerahan (default: 50)
        
        Returns:
            Gambar dengan kecerahan yang disesuaikan
        """
        return cv2.convertScaleAbs(image_bgr, alpha=1.0, beta=beta)
    
    @staticmethod
    def sharpening(image_bgr):
        """
        Sharpening menggunakan kernel Laplacian.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
        
        Returns:
            Gambar yang lebih tajam
        """
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ], dtype=np.float32)
        return cv2.filter2D(image_bgr, -1, kernel)