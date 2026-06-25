"""
PROGRAM UTAMA PENGOLAHAN CITRA DIGITAL
Mata Kuliah : Pengolahan Citra Digital
Universitas : Pelita Bangsa - Fakultas Teknik
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob

# Import dari folder src
from src.preprocessing import Preprocessing
from src.filtering import Filtering
from src.edge_detection import EdgeDetection
from src.segmentation import Segmentation


class PengolahanCitra:
    """Kelas utama untuk menjalankan semua proses pengolahan citra."""
    
    def __init__(self, image_path=None):
        """
        Inisialisasi dengan path gambar.
        
        Args:
            image_path: Path ke gambar (opsional)
        """
        self.image_path = image_path
        self.image = None
        self.grayscale = None
        self.binary = None
        self.results = {}
        
        if image_path:
            self.load_image(image_path)
    
    def load_image(self, image_path):
        """
        Memuat gambar dari path.
        
        Args:
            image_path: Path ke gambar
        """
        self.image_path = image_path
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Gambar tidak ditemukan: {image_path}")
        print(f"✅ Gambar berhasil dimuat: {os.path.basename(image_path)}")
        print(f"   Dimensi: {self.image.shape[1]}x{self.image.shape[0]} px")
        return self.image
    
    def process_all(self):
        """
        Menjalankan semua proses pengolahan citra.
        
        Returns:
            Dictionary berisi semua hasil proses
        """
        if self.image is None:
            raise ValueError("Gambar belum dimuat! Gunakan load_image() terlebih dahulu.")
        
        print("\n" + "=" * 60)
        print("🔄 MEMPROSES GAMBAR...")
        print("=" * 60)
        
        results = {}
        
        # ---------- 1. PREPROCESSING ----------
        print("\n📌 1. PREPROCESSING")
        
        # Grayscale
        self.grayscale = Preprocessing.rgb_ke_grayscale(self.image)
        results['grayscale'] = self.grayscale
        print("   ✅ RGB → Grayscale")
        
        # Binary
        self.binary = Preprocessing.rgb_ke_biner(self.image)
        results['binary'] = self.binary
        print("   ✅ RGB → Binary")
        
        # Histogram Equalization
        results['hist_eq'] = Preprocessing.histogram_equalization(self.image)
        print("   ✅ Histogram Equalization")
        
        # Contrast Stretching
        results['contrast'] = Preprocessing.contrast_stretching(self.image)
        print("   ✅ Contrast Stretching")
        
        # Brightness Adjustment
        results['brightness'] = Preprocessing.brightness_adjustment(self.image)
        print("   ✅ Brightness Adjustment")
        
        # Sharpening
        results['sharpening'] = Preprocessing.sharpening(self.image)
        print("   ✅ Sharpening")
        
        # ---------- 2. FILTERING ----------
        print("\n📌 2. FILTERING")
        
        results['mean'] = Filtering.mean_filter(self.image)
        print("   ✅ Mean Filter")
        
        results['median'] = Filtering.median_filter(self.image)
        print("   ✅ Median Filter")
        
        results['gaussian'] = Filtering.gaussian_filter(self.image)
        print("   ✅ Gaussian Filter")
        
        # ---------- 3. EDGE DETECTION ----------
        print("\n📌 3. DETEKSI TEPI")
        
        results['sobel'] = EdgeDetection.sobel_edge(self.image)
        print("   ✅ Sobel")
        
        results['canny'] = EdgeDetection.canny_edge(self.image)
        print("   ✅ Canny")
        
        results['prewitt'] = EdgeDetection.prewitt_edge(self.image)
        print("   ✅ Prewitt")
        
        # ---------- 4. SEGMENTASI ----------
        print("\n📌 4. SEGMENTASI")
        
        results['otsu'] = Segmentation.thresholding_otsu(self.image)
        print("   ✅ Otsu Thresholding")
        
        results['kmeans'] = Segmentation.kmeans_segmentation(self.image)
        print("   ✅ K-Means (k=3)")
        
        results['watershed'] = Segmentation.watershed_segmentation(self.image)
        print("   ✅ Watershed")
        
        print("\n" + "=" * 60)
        print("✅ SEMUA PROSES SELESAI!")
        print("=" * 60)
        
        self.results = results
        return results
    
    def display_results(self, save_path=None):
        """
        Menampilkan semua hasil dalam satu figure.
        
        Args:
            save_path: Path untuk menyimpan gambar (opsional)
        """
        if not self.results:
            raise ValueError("Jalankan process_all() terlebih dahulu!")
        
        results = self.results
        
        fig, axes = plt.subplots(4, 4, figsize=(16, 14))
        fig.suptitle('Hasil Pengolahan Citra Digital', fontsize=16, fontweight='bold')
        
        # Mapping hasil
        display_map = [
            ('Original', self.image, 'rgb'),
            ('Grayscale', results['grayscale'], 'gray'),
            ('Binary', results['binary'], 'gray'),
            ('Histogram Eq', results['hist_eq'], 'rgb'),
            ('Contrast Stretch', results['contrast'], 'rgb'),
            ('Brightness', results['brightness'], 'rgb'),
            ('Sharpening', results['sharpening'], 'rgb'),
            ('Mean Filter', results['mean'], 'rgb'),
            ('Median Filter', results['median'], 'rgb'),
            ('Gaussian Filter', results['gaussian'], 'rgb'),
            ('Sobel', results['sobel'], 'gray'),
            ('Canny', results['canny'], 'gray'),
            ('Prewitt', results['prewitt'], 'gray'),
            ('Otsu', results['otsu'], 'gray'),
            ('K-Means', results['kmeans'], 'rgb'),
            ('Watershed', results['watershed'], 'rgb'),
        ]
        
        for i, (title, img, cmap) in enumerate(display_map):
            row = i // 4
            col = i % 4
            ax = axes[row, col]
            
            if img is not None:
                if cmap == 'gray':
                    ax.imshow(img, cmap='gray')
                else:
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            else:
                ax.text(0.5, 0.5, 'No Image', ha='center', va='center')
            
            ax.set_title(title, fontsize=9)
            ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📁 Gambar disimpan ke: {save_path}")
        
        plt.show()
    
    def process_dataset(self, dataset_path='dataset', output_path='hasil'):
        """
        Memproses semua gambar dalam dataset.
        
        Args:
            dataset_path: Path folder dataset
            output_path: Path folder output
        """
        if not os.path.exists(dataset_path):
            print(f"❌ Folder tidak ditemukan: {dataset_path}")
            return
        
        # Buat folder output
        os.makedirs(output_path, exist_ok=True)
        
        # Cari semua gambar
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(dataset_path, ext)))
        
        if not image_files:
            print(f"❌ Tidak ada gambar di folder: {dataset_path}")
            return
        
        print(f"\n📂 Menemukan {len(image_files)} gambar di folder '{dataset_path}'")
        print("=" * 60)
        
        for i, img_path in enumerate(image_files):
            print(f"\n🔄 Memproses gambar {i+1}/{len(image_files)}: {os.path.basename(img_path)}")
            
            try:
                self.load_image(img_path)
                self.process_all()
                
                # Simpan hasil
                save_name = f"hasil_{os.path.basename(img_path).split('.')[0]}.png"
                save_path = os.path.join(output_path, save_name)
                self.display_results(save_path=save_path)
                
            except Exception as e:
                print(f"❌ Gagal memproses {img_path}: {e}")
        
        print("\n" + "=" * 60)
        print(f"✅ Selesai! Hasil disimpan di folder: {output_path}")
        print("=" * 60)


# ============================================================
#  MAIN PROGRAM
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("🚗 APLIKASI PENGOLAHAN CITRA DIGITAL")
    print("   Tema: Kendaraan")
    print("   Universitas Pelita Bangsa")
    print("=" * 60)
    
    # Inisialisasi
    processor = PengolahanCitra()
    
    # Opsi: Proses satu gambar
    # processor.load_image('dataset/mobil_01.jpg')
    # processor.process_all()
    # processor.display_results(save_path='hasil/hasil_mobil.png')
    
    # Opsi: Proses semua gambar di dataset
    processor.process_dataset(dataset_path='dataset', output_path='hasil')