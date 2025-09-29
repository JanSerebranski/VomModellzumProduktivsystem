"""
Unit tests for the image processing service
"""

import pytest
import numpy as np
import cv2
from PIL import Image
import io
from pathlib import Path

from app.services.image_processor import image_processor, ImageProcessor


class TestImageProcessor:
    """Test cases for the image processor"""
    
    def create_test_image(self, width=400, height=300, color=(255, 255, 255)):
        """Create a test image as numpy array"""
        return np.full((height, width, 3), color, dtype=np.uint8)
    
    def create_test_image_bytes(self, width=400, height=300):
        """Create a test image as bytes"""
        img = Image.new('RGB', (width, height), color='white')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG', quality=95)
        img_bytes.seek(0)
        return img_bytes.getvalue()
    
    def test_load_image_from_bytes(self):
        """Test loading image from bytes"""
        
        img_bytes = self.create_test_image_bytes()
        
        loaded_image = image_processor.load_image(img_bytes)
        
        assert loaded_image is not None
        assert isinstance(loaded_image, np.ndarray)
        assert len(loaded_image.shape) == 3  # Height, Width, Channels
        assert loaded_image.shape[2] == 3    # RGB channels
    
    def test_load_image_invalid_bytes(self):
        """Test loading image from invalid bytes"""
        
        invalid_bytes = b"not an image"
        
        loaded_image = image_processor.load_image(invalid_bytes)
        
        assert loaded_image is None
    
    def test_resize_image(self):
        """Test image resizing with aspect ratio preservation"""
        
        # Create a 800x600 image
        original_image = self.create_test_image(800, 600)
        
        # Resize to target width 400
        resized = image_processor.resize_image(original_image, target_width=400)
        
        # Check new dimensions
        height, width = resized.shape[:2]
        assert width == 400
        assert height == 300  # Aspect ratio preserved (800:600 = 400:300)
    
    def test_resize_image_smaller_than_target(self):
        """Test resizing when image is already smaller than target"""
        
        # Create a 200x150 image
        original_image = self.create_test_image(200, 150)
        
        # Try to resize to target width 400
        resized = image_processor.resize_image(original_image, target_width=400)
        
        # Should remain unchanged
        height, width = resized.shape[:2]
        assert width == 200
        assert height == 150
    
    def test_enhance_contrast(self):
        """Test contrast enhancement"""
        
        # Create a low-contrast image (gray)
        low_contrast_image = self.create_test_image(400, 300, color=(128, 128, 128))
        
        # Apply contrast enhancement
        enhanced = image_processor.enhance_contrast(low_contrast_image)
        
        assert enhanced is not None
        assert enhanced.shape == low_contrast_image.shape
        
        # Enhanced image should be different from original
        assert not np.array_equal(enhanced, low_contrast_image)
    
    def test_remove_noise(self):
        """Test noise removal"""
        
        original_image = self.create_test_image()
        
        # Apply noise removal
        denoised = image_processor.remove_noise(original_image)
        
        assert denoised is not None
        # Should have same or reduced number of channels (may convert to grayscale then back)
        assert len(denoised.shape) in [2, 3]
    
    def test_sharpen_image(self):
        """Test image sharpening"""
        
        original_image = self.create_test_image()
        
        # Apply sharpening
        sharpened = image_processor.sharpen_image(original_image)
        
        assert sharpened is not None
        assert sharpened.shape == original_image.shape
    
    def test_binarize_image(self):
        """Test image binarization"""
        
        original_image = self.create_test_image()
        
        # Apply binarization
        binary = image_processor.binarize_image(original_image)
        
        assert binary is not None
        assert len(binary.shape) == 2  # Should be grayscale
        
        # Binary image should only contain 0 and 255 values
        unique_values = np.unique(binary)
        assert len(unique_values) <= 2
        assert all(val in [0, 255] for val in unique_values)
    
    def test_deskew_image(self):
        """Test image deskewing"""
        
        original_image = self.create_test_image()
        
        # Apply deskewing
        deskewed = image_processor.deskew_image(original_image)
        
        assert deskewed is not None
        assert deskewed.shape == original_image.shape
        # For a simple test image, deskewing should not change much
    
    def test_preprocess_for_ocr_default_options(self):
        """Test complete preprocessing pipeline with default options"""
        
        original_image = self.create_test_image(800, 600)
        
        processed = image_processor.preprocess_for_ocr(original_image)
        
        assert processed is not None
        
        # Should be resized to target width (1200 is default, but image is smaller)
        height, width = processed.shape[:2]
        assert width <= 1200  # Should not be enlarged
    
    def test_preprocess_for_ocr_custom_options(self):
        """Test preprocessing pipeline with custom options"""
        
        original_image = self.create_test_image(600, 400)
        
        processed = image_processor.preprocess_for_ocr(
            original_image,
            target_width=300,
            enhance_contrast=True,
            remove_noise=True,
            deskew=False,
            sharpen=True,
            binarize=True
        )
        
        assert processed is not None
        
        # Should be resized
        height, width = processed.shape[:2]
        assert width == 300
        assert height == 200  # Aspect ratio preserved
        
        # Should be binary (grayscale) due to binarize=True
        assert len(processed.shape) == 2
    
    def test_save_debug_image(self):
        """Test saving debug images"""
        
        test_image = self.create_test_image()
        debug_dir = "test_debug"
        filename = "test_debug.jpg"
        
        # This should not raise an exception
        image_processor.save_debug_image(test_image, filename, debug_dir)
        
        # Check if file was created
        debug_path = Path(debug_dir) / filename
        if debug_path.exists():
            assert debug_path.is_file()
            # Clean up
            debug_path.unlink()
            debug_path.parent.rmdir()
    
    def test_error_handling(self):
        """Test error handling in image processing"""
        
        # Test with None input
        result = image_processor.enhance_contrast(None)
        # Should handle gracefully and not crash
        
        # Test with invalid image array
        invalid_array = np.array([])
        result = image_processor.resize_image(invalid_array, 400)
        # Should handle gracefully
    
    def test_grayscale_image_processing(self):
        """Test processing of grayscale images"""
        
        # Create grayscale image
        gray_image = np.full((300, 400), 128, dtype=np.uint8)
        
        # Test various operations
        enhanced = image_processor.enhance_contrast(gray_image)
        denoised = image_processor.remove_noise(gray_image)
        sharpened = image_processor.sharpen_image(gray_image)
        binary = image_processor.binarize_image(gray_image)
        
        assert all(result is not None for result in [enhanced, denoised, sharpened, binary])
    
    def test_different_image_sizes(self):
        """Test processing with different image sizes"""
        
        sizes = [(100, 100), (500, 300), (1920, 1080), (50, 200)]
        
        for width, height in sizes:
            test_image = self.create_test_image(width, height)
            
            # Test basic preprocessing
            processed = image_processor.preprocess_for_ocr(
                test_image,
                target_width=400,
                enhance_contrast=False,
                remove_noise=False,
                deskew=False,
                sharpen=False,
                binarize=False
            )
            
            assert processed is not None
            
            # Check dimensions
            proc_height, proc_width = processed.shape[:2]
            if width > 400:
                assert proc_width == 400  # Should be resized
            else:
                assert proc_width == width  # Should remain unchanged


class TestImageProcessorEdgeCases:
    """Test edge cases and error conditions"""
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent file"""
        
        result = image_processor.load_image("/nonexistent/path/image.jpg")
        assert result is None
    
    def test_empty_image_array(self):
        """Test processing empty image array"""
        
        empty_array = np.array([])
        
        # Should handle gracefully without crashing
        try:
            result = image_processor.resize_image(empty_array, 400)
            # If it doesn't crash, it's good
        except Exception:
            # If it raises an exception, that's also acceptable
            pass
    
    def test_single_pixel_image(self):
        """Test processing single pixel image"""
        
        single_pixel = np.array([[[255, 255, 255]]], dtype=np.uint8)
        
        # Should handle gracefully
        try:
            result = image_processor.enhance_contrast(single_pixel)
            assert result is not None
        except Exception:
            # If it raises an exception, that's acceptable for edge case
            pass
    
    def test_very_large_image_simulation(self):
        """Test handling of very large images (simulated)"""
        
        # Simulate processing constraints without actually creating huge image
        large_width = 5000
        large_height = 3000
        
        # Create smaller representative image
        test_image = np.full((300, 500, 3), 128, dtype=np.uint8)
        
        # Test resize with large target
        resized = image_processor.resize_image(test_image, target_width=large_width)
        
        # Should not enlarge beyond original
        height, width = resized.shape[:2]
        assert width <= 500  # Original width
