"""
OCR Service for Receipt Recognition System
Supports both Tesseract and EasyOCR engines
"""

import cv2
import numpy as np
from PIL import Image
import pytesseract
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
import time
import os
from loguru import logger

from app.config import settings


@dataclass
class OCRResult:
    """OCR processing result"""
    text: str
    confidence: float
    bounding_boxes: List[Dict[str, int]]
    processing_time: float


class OCRService:
    """OCR Service supporting multiple engines"""
    
    def __init__(self):
        self.tesseract_available = self._check_tesseract()
        self.easyocr_available = self._check_easyocr()
        self.easyocr_reader = None
        
        # Initialize EasyOCR if available and configured
        if self.easyocr_available and settings.ocr_engine == "easyocr":
            self._init_easyocr()
    
    def _check_tesseract(self) -> bool:
        """Check if Tesseract is available"""
        try:
            # Set tesseract command BEFORE checking version
            if settings.tesseract_cmd != "tesseract":
                logger.info(f"Setting Tesseract path to: {settings.tesseract_cmd}")
                pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
            
            # Check if file exists
            import os
            if not os.path.exists(settings.tesseract_cmd):
                logger.warning(f"Tesseract executable not found at: {settings.tesseract_cmd}")
                return False
            
            pytesseract.get_tesseract_version()
            logger.info(f"Tesseract OCR available: {pytesseract.get_tesseract_version()}")
            return True
        except Exception as e:
            logger.warning(f"Tesseract not available: {e}")
            return False
    
    def _check_easyocr(self) -> bool:
        """Check if EasyOCR is available"""
        try:
            import easyocr
            logger.info("EasyOCR available")
            return True
        except ImportError:
            logger.warning("EasyOCR not available")
            return False
    
    def _init_easyocr(self):
        """Initialize EasyOCR reader"""
        try:
            import easyocr
            # Support German and English
            languages = ['de', 'en'] if 'deu' in settings.ocr_language else ['en']
            self.easyocr_reader = easyocr.Reader(languages, gpu=False)
            logger.info(f"EasyOCR initialized with languages: {languages}")
        except Exception as e:
            logger.error(f"Failed to initialize EasyOCR: {e}")
            self.easyocr_available = False
    
    def extract_text_tesseract(self, image: np.ndarray) -> OCRResult:
        """Extract text using Tesseract OCR with multiple strategies"""
        start_time = time.time()
        
        try:
            # Convert numpy array to PIL Image
            if len(image.shape) == 3:
                pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                logger.debug("Converted BGR to RGB for Tesseract")
            else:
                pil_image = Image.fromarray(image)
                logger.debug("Using grayscale image for Tesseract")
            
            # Try multiple PSM (Page Segmentation Mode) strategies
            psm_modes = [6, 8, 4, 3, 11, 13]  # Different page segmentation modes
            best_result = None
            best_confidence = 0.0
            
            for psm in psm_modes:
                try:
                    # OCR configuration
                    config = f'--oem 3 --psm {psm} -l {settings.ocr_language}'
                    logger.debug(f"Trying Tesseract with PSM {psm}")
                    
                    # Extract text
                    text = pytesseract.image_to_string(pil_image, config=config)
                    
                    # Skip if no text found
                    if not text.strip():
                        logger.debug(f"PSM {psm}: No text found")
                        continue
                    
                    # Get confidence scores and bounding boxes
                    data = pytesseract.image_to_data(pil_image, config=config, output_type=pytesseract.Output.DICT)
                    
                    # Calculate average confidence
                    confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                    avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                    
                    logger.debug(f"PSM {psm}: Found {len(text.strip())} characters with confidence {avg_confidence:.2f}")
                    
                    # Use this result if it's better than previous attempts
                    if avg_confidence > best_confidence and len(text.strip()) > 5:
                        # Extract bounding boxes
                        bounding_boxes = []
                        for i in range(len(data['text'])):
                            if int(data['conf'][i]) > 20:  # Lower threshold for better results
                                box_text = data['text'][i].strip()
                                if box_text:  # Only add non-empty text
                                    bounding_boxes.append({
                                        'x': int(data['left'][i]),
                                        'y': int(data['top'][i]),
                                        'width': int(data['width'][i]),
                                        'height': int(data['height'][i]),
                                        'text': box_text,
                                        'confidence': int(data['conf'][i])
                                    })
                        
                        best_result = {
                            'text': text.strip(),
                            'confidence': avg_confidence / 100.0,
                            'bounding_boxes': bounding_boxes,
                            'psm_used': psm
                        }
                        best_confidence = avg_confidence
                        
                        # If confidence is very high, use this result
                        if avg_confidence > 70:
                            logger.info(f"High confidence result with PSM {psm}: {avg_confidence:.2f}%")
                            break
                    
                except Exception as psm_error:
                    logger.debug(f"PSM {psm} failed: {psm_error}")
                    continue
            
            processing_time = time.time() - start_time
            
            if best_result:
                logger.info(f"Best Tesseract result: PSM {best_result['psm_used']}, confidence {best_result['confidence']:.2f}, {len(best_result['text'])} characters")
                return OCRResult(
                    text=best_result['text'],
                    confidence=best_result['confidence'],
                    bounding_boxes=best_result['bounding_boxes'],
                    processing_time=processing_time
                )
            else:
                logger.warning("All Tesseract PSM modes failed to extract meaningful text")
                return OCRResult(
                    text="",
                    confidence=0.0,
                    bounding_boxes=[],
                    processing_time=processing_time
                )
            
        except Exception as e:
            logger.error(f"Tesseract OCR completely failed: {e}")
            return OCRResult(
                text="",
                confidence=0.0,
                bounding_boxes=[],
                processing_time=time.time() - start_time
            )
    
    def extract_text_easyocr(self, image: np.ndarray) -> OCRResult:
        """Extract text using EasyOCR with enhanced settings"""
        start_time = time.time()
        
        try:
            if self.easyocr_reader is None:
                logger.error("EasyOCR reader is None - not initialized properly")
                raise Exception("EasyOCR not initialized")
            
            logger.debug(f"EasyOCR input image shape: {image.shape}")
            
            # EasyOCR expects RGB format
            if len(image.shape) == 3 and image.shape[2] == 3:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                logger.debug("Converted BGR to RGB for EasyOCR")
            else:
                # Convert grayscale to RGB for better performance
                rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                logger.debug("Converted grayscale to RGB for EasyOCR")
            
            # Extract text with enhanced parameters for better recognition
            logger.debug("Starting EasyOCR text extraction...")
            results = self.easyocr_reader.readtext(
                rgb_image,
                width_ths=0.7,      # Lower threshold for narrower text
                height_ths=0.7,     # Lower threshold for shorter text
                detail=1,           # Return detailed results with coordinates
                paragraph=False,    # Don't group into paragraphs
                text_threshold=0.3, # Lower confidence threshold
                low_text=0.3,       # Lower text detection threshold
                link_threshold=0.2  # Lower link threshold
            )
            logger.debug(f"EasyOCR found {len(results)} text regions")
            
            # Process results
            full_text = []
            bounding_boxes = []
            confidences = []
            
            for i, (bbox, text, confidence) in enumerate(results):
                logger.debug(f"Region {i}: '{text}' (confidence: {confidence:.2f})")
                full_text.append(text)
                confidences.append(confidence)
                
                # Convert bbox to our format
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                
                bounding_boxes.append({
                    'x': int(min(x_coords)),
                    'y': int(min(y_coords)),
                    'width': int(max(x_coords) - min(x_coords)),
                    'height': int(max(y_coords) - min(y_coords)),
                    'text': text,
                    'confidence': int(confidence * 100)
                })
            
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            processing_time = time.time() - start_time
            
            final_text = '\n'.join(full_text)
            logger.info(f"EasyOCR extracted {len(full_text)} text regions, {len(final_text)} characters total")
            logger.debug(f"Final extracted text: '{final_text[:200]}{'...' if len(final_text) > 200 else ''}'")
            
            return OCRResult(
                text=final_text,
                confidence=avg_confidence,
                bounding_boxes=bounding_boxes,
                processing_time=processing_time
            )
            
        except Exception as e:
            logger.error(f"EasyOCR failed: {e}")
            return OCRResult(
                text="",
                confidence=0.0,
                bounding_boxes=[],
                processing_time=time.time() - start_time
            )
    
    def extract_text(self, image: np.ndarray) -> OCRResult:
        """Extract text using configured OCR engine with intelligent fallback"""
        logger.info(f"Starting OCR with engine preference: {settings.ocr_engine}")
        
        # Try primary engine first
        primary_result = None
        secondary_result = None
        
        if settings.ocr_engine == "easyocr" and self.easyocr_available:
            logger.debug("Attempting EasyOCR (primary)")
            if self.easyocr_reader is None:
                logger.info("Initializing EasyOCR on demand...")
                self._init_easyocr()
            
            if self.easyocr_reader is not None:
                primary_result = self.extract_text_easyocr(image)
                
            # If primary result is good enough, use it (lower threshold for EasyOCR)
            if primary_result.text.strip() and primary_result.confidence > 0.2:
                logger.info(f"EasyOCR succeeded: {len(primary_result.text)} chars, confidence {primary_result.confidence:.2f}")
                return primary_result
            else:
                logger.warning(f"EasyOCR result unsatisfactory: {len(primary_result.text)} chars, confidence {primary_result.confidence:.2f}")
            
        elif settings.ocr_engine == "tesseract" and self.tesseract_available:
            logger.debug("Attempting Tesseract (primary)")
            primary_result = self.extract_text_tesseract(image)
            
            # If primary result is good enough, use it (lower threshold for Tesseract)
            if primary_result.text.strip() and primary_result.confidence > 0.1:
                logger.info(f"Tesseract succeeded: {len(primary_result.text)} chars, confidence {primary_result.confidence:.2f}")
                return primary_result
            else:
                logger.warning(f"Tesseract result unsatisfactory: {len(primary_result.text)} chars, confidence {primary_result.confidence:.2f}")
        
        # Try fallback engine if primary failed or gave poor results
        logger.info("Attempting fallback OCR engine...")
        
        if settings.ocr_engine == "easyocr" and self.tesseract_available:
            logger.debug("Trying Tesseract as fallback")
            secondary_result = self.extract_text_tesseract(image)
        elif settings.ocr_engine == "tesseract" and self.easyocr_available:
            logger.debug("Trying EasyOCR as fallback")
            if self.easyocr_reader is None:
                logger.info("Initializing EasyOCR for fallback...")
                self._init_easyocr()
            
            if self.easyocr_reader is not None:
                secondary_result = self.extract_text_easyocr(image)
        
        # Choose best result between primary and secondary
        best_result = self._choose_best_result(primary_result, secondary_result)
        
        if best_result and best_result.text.strip():
            logger.info(f"Final OCR result: {len(best_result.text)} characters, confidence {best_result.confidence:.2f}")
            return best_result
        else:
            # If neither engine worked, try last-ditch efforts
            logger.warning("Both OCR engines failed, trying emergency fallback...")
            return self._emergency_fallback_ocr(image)
    
    def _choose_best_result(self, result1: Optional[OCRResult], result2: Optional[OCRResult]) -> Optional[OCRResult]:
        """Choose the better of two OCR results"""
        if not result1 and not result2:
            return None
        if not result1:
            return result2
        if not result2:
            return result1
        
        # Prefer result with more text and reasonable confidence
        score1 = len(result1.text.strip()) * result1.confidence
        score2 = len(result2.text.strip()) * result2.confidence
        
        if score1 > score2:
            logger.debug(f"Chose result 1: score {score1:.2f} vs {score2:.2f}")
            return result1
        else:
            logger.debug(f"Chose result 2: score {score2:.2f} vs {score1:.2f}")
            return result2
    
    def _emergency_fallback_ocr(self, image: np.ndarray) -> OCRResult:
        """Last resort OCR attempt with simplified processing"""
        start_time = time.time()
        logger.warning("Using emergency fallback OCR")
        
        try:
            # Try basic Tesseract with minimal preprocessing
            if self.tesseract_available:
                # Convert to grayscale
                if len(image.shape) == 3:
                    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                else:
                    gray_image = image
                
                pil_image = Image.fromarray(gray_image)
                
                # Try most basic OCR config
                config = '--oem 3 --psm 6'  # No language specification
                text = pytesseract.image_to_string(pil_image, config=config)
                
                if text.strip():
                    logger.info(f"Emergency OCR found {len(text.strip())} characters")
                    return OCRResult(
                        text=text.strip(),
                        confidence=0.2,  # Low confidence but something found
                        bounding_boxes=[],
                        processing_time=time.time() - start_time
                    )
            
            # If all else fails, return empty result
            logger.error("All OCR methods failed completely")
            return OCRResult(
                text="",
                confidence=0.0,
                bounding_boxes=[],
                processing_time=time.time() - start_time
            )
            
        except Exception as e:
            logger.error(f"Emergency fallback OCR failed: {e}")
            return OCRResult(
                text="",
                confidence=0.0,
                bounding_boxes=[],
                processing_time=time.time() - start_time
            )
    
    def get_engine_status(self) -> Dict[str, bool]:
        """Get status of available OCR engines"""
        return {
            "tesseract_available": self.tesseract_available,
            "easyocr_available": self.easyocr_available,
            "current_engine": settings.ocr_engine
        }


# Global OCR service instance
ocr_service = OCRService()
