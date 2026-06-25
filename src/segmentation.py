"""
MODUL SEGMENTASI CITRA
Mencakup: Otsu Thresholding, K-Means, Watershed
"""

import cv2
import numpy as np

# Cek library tambahan untuk Watershed
try:
    from skimage.segmentation import watershed
    LIB_EXTRA = True
except ImportError:
    LIB_EXTRA = False
    print("⚠️  Library scikit-image belum terinstall.")
    print("   Jalankan: pip install scikit-image")


class Segmentation:
    """Kelas untuk segmentasi citra digital."""
    
    @staticmethod
    def thresholding_otsu(image_bgr):
        """
        Segmentasi menggunakan Otsu Thresholding.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
        
        Returns:
            Gambar hasil segmentasi Otsu
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh
    
    @staticmethod
    def kmeans_segmentation(image_bgr, k=3):
        """
        Segmentasi K-Means dengan k kluster warna.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
            k: Jumlah kluster (default: 3)
        
        Returns:
            Gambar hasil segmentasi K-Means
        """
        data = image_bgr.reshape((-1, 3)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(
            data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
        )
        centers = np.uint8(centers)
        return centers[labels.flatten()].reshape(image_bgr.shape)
    
    @staticmethod
    def watershed_segmentation(image_bgr):
        """
        Segmentasi Watershed - memisahkan objek yang berdekatan.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
        
        Returns:
            Gambar hasil segmentasi Watershed
        """
        # Fallback ke K-Means jika skimage tidak tersedia
        if not LIB_EXTRA:
            return Segmentation.kmeans_segmentation(image_bgr, k=3)
        
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        
        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        result = image_bgr.copy()
        result[cv2.watershed(result, markers) == -1] = [0, 0, 255]
        return result