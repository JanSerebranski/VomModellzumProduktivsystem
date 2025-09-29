"""
Image preprocessing service for Receipt Recognition System
"""

import cv2
import numpy as np
from PIL import Image
import io
from typing import Tuple, Optional, Union, List
from loguru import logger
from pathlib import Path
import imutils
from skimage import filters
import pdf2image


class ImageProcessor:
    """Image preprocessing for optimal OCR results"""
    
    @staticmethod
    def load_image(file_path_or_bytes: Union[str, bytes, Path]) -> Optional[np.ndarray]:
        """Load image from file path or bytes"""
        try:
            if isinstance(file_path_or_bytes, (str, Path)):
                file_path = Path(file_path_or_bytes)
                
                # Handle PDF files
                if file_path.suffix.lower() == '.pdf':
                    return ImageProcessor._load_pdf_as_image(file_path)
                
                # Load regular image files
                image = cv2.imread(str(file_path))
                if image is None:
                    logger.error(f"Could not load image: {file_path}")
                    return None
                
                logger.info(f"Loaded image: {file_path}, shape: {image.shape}")
                return image
                
            elif isinstance(file_path_or_bytes, bytes):
                # Load from bytes
                nparr = np.frombuffer(file_path_or_bytes, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if image is None:
                    logger.error("Could not decode image from bytes")
                    return None
                
                logger.info(f"Loaded image from bytes, shape: {image.shape}")
                return image
            
        except Exception as e:
            logger.error(f"Error loading image: {e}")
            return None
    
    @staticmethod
    def _load_pdf_as_image(pdf_path: Path) -> Optional[np.ndarray]:
        """Convert PDF first page to image"""
        try:
            # Convert PDF to images (first page only)
            images = pdf2image.convert_from_path(
                pdf_path, 
                first_page=1, 
                last_page=1, 
                dpi=300
            )
            
            if not images:
                logger.error(f"No pages found in PDF: {pdf_path}")
                return None
            
            # Convert PIL image to OpenCV format
            pil_image = images[0]
            opencv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            logger.info(f"Converted PDF to image: {pdf_path}, shape: {opencv_image.shape}")
            return opencv_image
            
        except Exception as e:
            logger.error(f"Error converting PDF to image: {e}")
            return None
    
    @staticmethod
    def resize_image(image: np.ndarray, target_width: int = 1200) -> np.ndarray:
        """Resize image while maintaining aspect ratio and ensuring minimum size"""
        height, width = image.shape[:2]
        
        # Always upscale small images for better OCR performance
        if width < 800 or height < 600:
            # Calculate scale factor to reach minimum dimensions
            scale_factor = max(800/width, 600/height, target_width/width)
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            
            resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            logger.info(f"Upscaled small image from {width}x{height} to {new_width}x{new_height} (scale: {scale_factor:.2f})")
            return resized
        elif width > target_width:
            # Downscale large images
            aspect_ratio = height / width
            new_height = int(target_width * aspect_ratio)
            
            resized = cv2.resize(image, (target_width, new_height), interpolation=cv2.INTER_AREA)
            logger.debug(f"Resized large image from {width}x{height} to {target_width}x{new_height}")
            return resized
        else:
            # Image size is acceptable
            return image
    
    @staticmethod
    def deskew_image(image: np.ndarray) -> np.ndarray:
        """Correct skewed/rotated documents"""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            
            # Apply Gaussian blur
            blurred = cv2.GaussianBlur(gray, (9, 9), 0)
            
            # Apply threshold to get binary image
            thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
            
            # Find contours and get the largest one (document boundary)
            cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = imutils.grab_contours(cnts)
            
            if not cnts:
                return image
            
            # Get the largest contour
            largest_contour = max(cnts, key=cv2.contourArea)
            
            # Compute the rotated bounding box
            rect = cv2.minAreaRect(largest_contour)
            angle = rect[2]
            
            # Correct angle
            if angle < -45:
                angle = 90 + angle
            
            # Rotate image if significant skew detected
            if abs(angle) > 0.5:
                (h, w) = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                logger.debug(f"Corrected skew by {angle:.2f} degrees")
                return rotated
            
            return image
            
        except Exception as e:
            logger.warning(f"Deskewing failed, returning original image: {e}")
            return image
    
    @staticmethod
    def enhance_contrast(image: np.ndarray) -> np.ndarray:
        """Enhance image contrast using CLAHE"""
        try:
            if len(image.shape) == 3:
                # Convert to LAB color space
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l_channel = lab[:, :, 0]
            else:
                l_channel = image
            
            # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced_l = clahe.apply(l_channel)
            
            if len(image.shape) == 3:
                # Merge channels back
                lab[:, :, 0] = enhanced_l
                enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            else:
                enhanced = enhanced_l
            
            logger.debug("Applied contrast enhancement")
            return enhanced
            
        except Exception as e:
            logger.warning(f"Contrast enhancement failed: {e}")
            return image
    
    @staticmethod
    def remove_noise(image: np.ndarray) -> np.ndarray:
        """Remove noise from image using morphological operations"""
        try:
            if len(image.shape) == 3:
                # Convert to grayscale for noise removal
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Apply morphological opening to remove small noise
            kernel = np.ones((2, 2), np.uint8)
            opening = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # Apply Gaussian blur to smooth
            denoised = cv2.GaussianBlur(opening, (3, 3), 0)
            
            # If original was color, convert back
            if len(image.shape) == 3:
                denoised = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
            
            logger.debug("Applied noise reduction")
            return denoised
            
        except Exception as e:
            logger.warning(f"Noise removal failed: {e}")
            return image
    
    @staticmethod
    def sharpen_image(image: np.ndarray) -> np.ndarray:
        """Sharpen image for better text recognition"""
        try:
            # Sharpening kernel
            kernel = np.array([[-1,-1,-1],
                              [-1, 9,-1],
                              [-1,-1,-1]])
            
            sharpened = cv2.filter2D(image, -1, kernel)
            
            logger.debug("Applied image sharpening")
            return sharpened
            
        except Exception as e:
            logger.warning(f"Image sharpening failed: {e}")
            return image
    
    @staticmethod
    def binarize_image(image: np.ndarray) -> np.ndarray:
        """Convert image to binary (black and white) for OCR"""
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Apply adaptive threshold
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            
            logger.debug("Applied adaptive binarization")
            return binary
            
        except Exception as e:
            logger.warning(f"Binarization failed: {e}")
            return image
    
    @classmethod
    def preprocess_for_ocr(
        cls, 
        image: np.ndarray, 
        target_width: int = 1200,
        enhance_contrast: bool = True,
        remove_noise: bool = True,
        deskew: bool = True,
        sharpen: bool = False,
        binarize: bool = False
    ) -> np.ndarray:
        """Complete preprocessing pipeline for OCR with multiple strategies"""
        
        logger.info(f"Starting image preprocessing pipeline, input shape: {image.shape}")
        
        if image is None:
            logger.error("Input image is None")
            raise ValueError("Input image cannot be None")
        
        # Check image quality first
        quality_score = cls._assess_image_quality(image)
        logger.info(f"Image quality score: {quality_score:.2f}")
        
        # Check if image is too small first
        height, width = image.shape[:2]
        is_small_image = width < 800 or height < 600
        
        if is_small_image:
            logger.info("Small image detected - applying enhanced preprocessing for OCR")
            processed = image.copy()
            processed = cls.resize_image(processed, target_width)  # This will upscale
            processed = cls.enhance_contrast(processed)  # Always enhance small images
            processed = cls.sharpen_image(processed)     # Always sharpen upscaled images
            if remove_noise:
                processed = cls.remove_noise(processed)
        elif quality_score > 0.8:
            # High quality image - minimal processing
            logger.debug("High quality image detected - using minimal preprocessing")
            processed = image.copy()
            processed = cls.resize_image(processed, target_width)
            if enhance_contrast:
                processed = cls.enhance_contrast(processed)
        elif quality_score > 0.5:
            # Medium quality - standard processing
            logger.debug("Medium quality image detected - using standard preprocessing")
            processed = image.copy()
            processed = cls.resize_image(processed, target_width)
            if deskew:
                processed = cls.deskew_image(processed)
            if enhance_contrast:
                processed = cls.enhance_contrast(processed)
            if remove_noise:
                processed = cls.remove_noise(processed)
        else:
            # Low quality - aggressive processing
            logger.debug("Low quality image detected - using aggressive preprocessing")
            processed = image.copy()
            processed = cls.resize_image(processed, target_width)
            if deskew:
                processed = cls.deskew_image(processed)
            processed = cls.enhance_contrast(processed)  # Always enhance for low quality
            processed = cls.remove_noise(processed)     # Always denoise for low quality
            if sharpen:
                processed = cls.sharpen_image(processed)
        
        # Apply binarization as final step if requested
        if binarize:
            processed = cls.binarize_image(processed)
        
        # Final validation
        if processed is None:
            logger.error("Preprocessing resulted in None image")
            processed = image.copy()  # Fallback to original
        
        logger.info(f"Preprocessing completed, output shape: {processed.shape}")
        return processed
    
    @staticmethod
    def _assess_image_quality(image: np.ndarray) -> float:
        """Assess image quality for adaptive preprocessing"""
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Calculate image sharpness using Laplacian variance
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Calculate contrast using standard deviation
            contrast = gray.std()
            
            # Calculate brightness
            brightness = gray.mean()
            
            # Normalize scores (rough heuristics)
            sharpness_score = min(1.0, laplacian_var / 1000.0)
            contrast_score = min(1.0, contrast / 80.0)
            brightness_score = 1.0 - abs(brightness - 127) / 127.0  # Optimal brightness around 127
            
            # Combined quality score
            quality_score = (sharpness_score * 0.4 + contrast_score * 0.4 + brightness_score * 0.2)
            
            logger.debug(f"Quality metrics - Sharpness: {sharpness_score:.2f}, Contrast: {contrast_score:.2f}, Brightness: {brightness_score:.2f}")
            
            return quality_score
            
        except Exception as e:
            logger.warning(f"Quality assessment failed: {e}")
            return 0.5  # Default to medium quality
    
    @classmethod
    def preprocess_multiple_strategies(cls, image: np.ndarray) -> List[np.ndarray]:
        """Generate multiple preprocessed versions for OCR testing"""
        strategies = []
        
        if image is None:
            logger.error("Cannot preprocess None image")
            return [image]
        
        try:
            # Strategy 1: Minimal processing
            minimal = cls.preprocess_for_ocr(
                image.copy(),
                enhance_contrast=True,
                remove_noise=False,
                deskew=False,
                sharpen=False,
                binarize=False
            )
            strategies.append(minimal)
            
            # Strategy 2: Standard processing
            standard = cls.preprocess_for_ocr(
                image.copy(),
                enhance_contrast=True,
                remove_noise=True,
                deskew=True,
                sharpen=False,
                binarize=False
            )
            strategies.append(standard)
            
            # Strategy 3: Aggressive processing
            aggressive = cls.preprocess_for_ocr(
                image.copy(),
                enhance_contrast=True,
                remove_noise=True,
                deskew=True,
                sharpen=True,
                binarize=True
            )
            strategies.append(aggressive)
            
            # Strategy 4: Grayscale only
            if len(image.shape) == 3:
                grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                grayscale = cls.resize_image(grayscale, 1200)
                strategies.append(grayscale)
            
            logger.debug(f"Generated {len(strategies)} preprocessing strategies")
            return strategies
            
        except Exception as e:
            logger.error(f"Multiple strategies preprocessing failed: {e}")
            return [image]  # Return original image as fallback
    
    @staticmethod
    def save_debug_image(image: np.ndarray, filename: str, debug_dir: str = "debug"):
        """Save processed image for debugging purposes"""
        try:
            Path(debug_dir).mkdir(exist_ok=True)
            debug_path = Path(debug_dir) / filename
            cv2.imwrite(str(debug_path), image)
            logger.debug(f"Saved debug image: {debug_path}")
        except Exception as e:
            logger.error(f"Failed to save debug image: {e}")


# Global image processor instance
image_processor = ImageProcessor()
