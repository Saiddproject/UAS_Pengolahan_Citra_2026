"""
MODUL FILTERING CITRA
Mencakup: Mean Filter, Median Filter, Gaussian Filter
"""

import cv2


class Filtering:
    """Kelas untuk filtering citra digital."""
    
    @staticmethod
    def mean_filter(image_bgr, ksize=5):
        """
        Mean Filter - menghaluskan citra dengan rata-rata piksel.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
            ksize: Ukuran kernel (default: 5)
        
        Returns:
            Gambar hasil mean filter
        """
        return cv2.blur(image_bgr, (ksize, ksize))
    
    @staticmethod
    def median_filter(image_bgr, ksize=5):
        """
        Median Filter - efektif menghilangkan noise salt-and-pepper.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
            ksize: Ukuran kernel (default: 5)
        
        Returns:
            Gambar hasil median filter
        """
        return cv2.medianBlur(image_bgr, ksize)
    
    @staticmethod
    def gaussian_filter(image_bgr, ksize=5, sigma=1):
        """
        Gaussian Filter - penghalusan berbasis distribusi Gaussian.
        
        Args:
            image_bgr: Gambar dalam format BGR (OpenCV)
            ksize: Ukuran kernel (default: 5)
            sigma: Standar deviasi (default: 1)
        
        Returns:
            Gambar hasil gaussian filter
        """
        return cv2.GaussianBlur(image_bgr, (ksize, ksize), sigma)