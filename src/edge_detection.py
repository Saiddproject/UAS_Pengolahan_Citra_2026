"""
MODUL DETEKSI TEPI CITRA
Mencakup: Sobel, Canny, Prewitt
"""

import cv2
import numpy as np

# Cek library tambahan untuk Prewitt
try:
    from skimage.filters import prewitt
    LIB_EXTRA = True
except ImportError:
    LIB_EXTRA = False
    print("⚠️  Library scikit-image belum terinstall.")
    print("   Jalankan: pip install scikit-image")


class EdgeDetection:
    """Kelas untuk deteksi tepi citra digital."""
    
    @staticmethod
    def sobel_edge(image_bgr):
        """
        Deteksi tepi menggunakan operator Sobel.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
        
        Returns:
            Gambar hasil deteksi tepi Sobel
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = cv2.magnitude(sobelx, sobely)
        return cv2.convertScaleAbs(magnitude)
    
    @staticmethod
    def canny_edge(image_bgr, low=50, high=150):
        """
        Deteksi tepi menggunakan algoritma Canny.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
            low: Nilai threshold rendah (default: 50)
            high: Nilai threshold tinggi (default: 150)
        
        Returns:
            Gambar hasil deteksi tepi Canny
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.Canny(gray, low, high)
    
    @staticmethod
    def prewitt_edge(image_bgr):
        """
        Deteksi tepi menggunakan operator Prewitt.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
        
        Returns:
            Gambar hasil deteksi tepi Prewitt
        """
        # Fallback ke Sobel jika skimage tidak tersedia
        if not LIB_EXTRA:
            return EdgeDetection.sobel_edge(image_bgr)
        
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(float) / 255.0
        edges = prewitt(gray)
        return (edges * 255).astype(np.uint8)