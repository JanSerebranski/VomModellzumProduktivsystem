"""
Main receipt processing service that orchestrates the entire pipeline
"""

import time
import uuid
from typing import Optional, Dict, Any
from pathlib import Path
from loguru import logger

from app.models import ProcessingResult, ReceiptData
from app.services.image_processor import image_processor
from app.services.ocr_service import ocr_service
from app.services.information_extractor import information_extractor


class ReceiptProcessor:
    """Main service that orchestrates the complete receipt processing pipeline"""
    
    def __init__(self):
        self.processing_stats = {
            "total_processed": 0,
            "successful": 0,
            "failed": 0
        }
    
    async def process_image_file(
        self, 
        file_path: str, 
        extract_all_text: bool = False,
        preprocessing_options: Optional[Dict[str, bool]] = None
    ) -> ProcessingResult:
        """Process a single image file through the complete pipeline"""
        
        start_time = time.time()
        file_path_obj = Path(file_path)
        
        logger.info(f"Starting processing of file: {file_path_obj.name}")
        
        try:
            # 1. Load image
            logger.info(f"Loading image: {file_path}")
            image = image_processor.load_image(file_path)
            if image is None:
                return ProcessingResult(
                    filename=file_path_obj.name,
                    success=False,
                    error_message="Failed to load image file - file may be corrupted or in unsupported format",
                    processing_time=time.time() - start_time,
                    file_size=file_path_obj.stat().st_size if file_path_obj.exists() else None
                )
            
            logger.info(f"Image loaded successfully: {image.shape}")
            
            # 2. Check OCR engine status
            ocr_status = ocr_service.get_engine_status()
            logger.info(f"OCR engines available - Tesseract: {ocr_status['tesseract_available']}, EasyOCR: {ocr_status['easyocr_available']}")
            
            if not ocr_status['tesseract_available'] and not ocr_status['easyocr_available']:
                return ProcessingResult(
                    filename=file_path_obj.name,
                    success=False,
                    error_message="No OCR engines available - please install Tesseract or EasyOCR",
                    processing_time=time.time() - start_time,
                    file_size=file_path_obj.stat().st_size
                )
            
            # 3. Try multiple preprocessing strategies if needed
            ocr_result = self._try_ocr_with_strategies(image, preprocessing_options)
            
            if not ocr_result or not ocr_result.text.strip():
                # Last resort: try with original image
                logger.warning("All preprocessing strategies failed, trying original image")
                ocr_result = ocr_service.extract_text(image)
                
                if not ocr_result or not ocr_result.text.strip():
                    # Provide detailed diagnostic information
                    diagnostics = self._generate_diagnostics(image, ocr_status)
                    return ProcessingResult(
                        filename=file_path_obj.name,
                        success=False,
                        error_message=f"No text could be extracted from image. {diagnostics}",
                        processing_time=time.time() - start_time,
                        file_size=file_path_obj.stat().st_size
                    )
            
            # 4. Extract structured information
            extracted_data = information_extractor.extract_information(ocr_result)
            
            # 5. Add raw text if requested
            if extract_all_text:
                extracted_data.raw_text = ocr_result.text
            
            processing_time = time.time() - start_time
            
            # Update stats
            self.processing_stats["total_processed"] += 1
            self.processing_stats["successful"] += 1
            
            logger.info(f"Successfully processed {file_path_obj.name} in {processing_time:.2f}s")
            
            return ProcessingResult(
                filename=file_path_obj.name,
                success=True,
                extracted_data=extracted_data,
                processing_time=processing_time,
                file_size=file_path_obj.stat().st_size
            )
            
        except Exception as e:
            error_msg = f"Processing failed: {str(e)}"
            logger.error(f"Error processing {file_path_obj.name}: {error_msg}")
            
            # Update stats
            self.processing_stats["total_processed"] += 1
            self.processing_stats["failed"] += 1
            
            return ProcessingResult(
                filename=file_path_obj.name,
                success=False,
                error_message=error_msg,
                processing_time=time.time() - start_time,
                file_size=file_path_obj.stat().st_size if file_path_obj.exists() else None
            )
    
    async def process_image_bytes(
        self, 
        image_bytes: bytes, 
        filename: str,
        extract_all_text: bool = False,
        preprocessing_options: Optional[Dict[str, bool]] = None
    ) -> ProcessingResult:
        """Process image data from bytes (e.g., uploaded files)"""
        
        start_time = time.time()
        
        logger.info(f"Starting processing of uploaded file: {filename}")
        
        try:
            # 1. Load image from bytes
            logger.info(f"Loading image from bytes: {len(image_bytes)} bytes")
            image = image_processor.load_image(image_bytes)
            if image is None:
                return ProcessingResult(
                    filename=filename,
                    success=False,
                    error_message="Failed to decode image data - file may be corrupted or in unsupported format",
                    processing_time=time.time() - start_time,
                    file_size=len(image_bytes)
                )
            
            logger.info(f"Image loaded successfully: {image.shape}")
            
            # 2. Check OCR engine status
            ocr_status = ocr_service.get_engine_status()
            logger.info(f"OCR engines available - Tesseract: {ocr_status['tesseract_available']}, EasyOCR: {ocr_status['easyocr_available']}")
            
            if not ocr_status['tesseract_available'] and not ocr_status['easyocr_available']:
                return ProcessingResult(
                    filename=filename,
                    success=False,
                    error_message="No OCR engines available - please install Tesseract or EasyOCR",
                    processing_time=time.time() - start_time,
                    file_size=len(image_bytes)
                )
            
            # 3. Try multiple preprocessing strategies if needed
            ocr_result = self._try_ocr_with_strategies(image, preprocessing_options)
            
            if not ocr_result or not ocr_result.text.strip():
                # Last resort: try with original image
                logger.warning("All preprocessing strategies failed, trying original image")
                ocr_result = ocr_service.extract_text(image)
                
                if not ocr_result or not ocr_result.text.strip():
                    # Provide detailed diagnostic information
                    diagnostics = self._generate_diagnostics(image, ocr_status)
                    return ProcessingResult(
                        filename=filename,
                        success=False,
                        error_message=f"No text could be extracted from image. {diagnostics}",
                        processing_time=time.time() - start_time,
                        file_size=len(image_bytes)
                    )
            
            # 4. Extract structured information
            extracted_data = information_extractor.extract_information(ocr_result)
            
            # 5. Add raw text if requested
            if extract_all_text:
                extracted_data.raw_text = ocr_result.text
            
            processing_time = time.time() - start_time
            
            # Update stats
            self.processing_stats["total_processed"] += 1
            self.processing_stats["successful"] += 1
            
            logger.info(f"Successfully processed {filename} in {processing_time:.2f}s")
            
            return ProcessingResult(
                filename=filename,
                success=True,
                extracted_data=extracted_data,
                processing_time=processing_time,
                file_size=len(image_bytes)
            )
            
        except Exception as e:
            error_msg = f"Processing failed: {str(e)}"
            logger.error(f"Error processing {filename}: {error_msg}")
            
            # Update stats
            self.processing_stats["total_processed"] += 1
            self.processing_stats["failed"] += 1
            
            return ProcessingResult(
                filename=filename,
                success=False,
                error_message=error_msg,
                processing_time=time.time() - start_time,
                file_size=len(image_bytes)
            )
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get current processing statistics"""
        return {
            **self.processing_stats,
            "success_rate": (
                self.processing_stats["successful"] / self.processing_stats["total_processed"] 
                if self.processing_stats["total_processed"] > 0 else 0
            )
        }
    
    def reset_stats(self) -> None:
        """Reset processing statistics"""
        self.processing_stats = {
            "total_processed": 0,
            "successful": 0,
            "failed": 0
        }
        logger.info("Processing statistics reset")
    
    def _try_ocr_with_strategies(self, image, preprocessing_options):
        """Try OCR with multiple preprocessing strategies"""
        logger.info("Trying OCR with multiple preprocessing strategies")
        
        # Default preprocessing options
        preprocessing_opts = preprocessing_options or {
            'enhance_contrast': True,
            'remove_noise': True,
            'deskew': True,
            'sharpen': False,
            'binarize': False
        }
        
        # Strategy 1: User-specified preprocessing
        try:
            logger.debug("Strategy 1: User-specified preprocessing")
            processed_image = image_processor.preprocess_for_ocr(image, **preprocessing_opts)
            
            # Save debug image if in debug mode
            if logger.level == "DEBUG":
                debug_filename = f"debug_strategy1_processed.jpg"
                image_processor.save_debug_image(processed_image, debug_filename)
            
            ocr_result = ocr_service.extract_text(processed_image)
            if ocr_result and ocr_result.text.strip() and ocr_result.confidence > 0.3:
                logger.info(f"Strategy 1 successful: {len(ocr_result.text)} chars, confidence {ocr_result.confidence:.2f}")
                return ocr_result
            else:
                logger.debug(f"Strategy 1 failed: {len(ocr_result.text) if ocr_result else 0} chars, confidence {ocr_result.confidence if ocr_result else 0:.2f}")
        except Exception as e:
            logger.warning(f"Strategy 1 failed with exception: {e}")
        
        # Strategy 2: Multiple preprocessing approaches
        try:
            logger.debug("Strategy 2: Multiple preprocessing approaches")
            strategies = image_processor.preprocess_multiple_strategies(image)
            
            best_result = None
            best_score = 0.0
            
            for i, processed_img in enumerate(strategies):
                try:
                    if logger.level == "DEBUG":
                        debug_filename = f"debug_strategy2_{i}_processed.jpg"
                        image_processor.save_debug_image(processed_img, debug_filename)
                    
                    ocr_result = ocr_service.extract_text(processed_img)
                    if ocr_result and ocr_result.text.strip():
                        # Score based on text length and confidence
                        score = len(ocr_result.text.strip()) * ocr_result.confidence
                        logger.debug(f"Strategy 2.{i}: {len(ocr_result.text)} chars, confidence {ocr_result.confidence:.2f}, score {score:.2f}")
                        
                        if score > best_score:
                            best_result = ocr_result
                            best_score = score
                            
                except Exception as e:
                    logger.debug(f"Strategy 2.{i} failed: {e}")
                    continue
            
            if best_result and best_result.text.strip():
                logger.info(f"Strategy 2 successful: {len(best_result.text)} chars, confidence {best_result.confidence:.2f}")
                return best_result
            
        except Exception as e:
            logger.warning(f"Strategy 2 failed with exception: {e}")
        
        # Strategy 3: Minimal processing (last resort)
        try:
            logger.debug("Strategy 3: Minimal processing")
            minimal_processed = image_processor.preprocess_for_ocr(
                image,
                enhance_contrast=False,
                remove_noise=False,
                deskew=False,
                sharpen=False,
                binarize=False
            )
            
            if logger.level == "DEBUG":
                debug_filename = f"debug_strategy3_minimal.jpg"
                image_processor.save_debug_image(minimal_processed, debug_filename)
            
            ocr_result = ocr_service.extract_text(minimal_processed)
            if ocr_result and ocr_result.text.strip():
                logger.info(f"Strategy 3 successful: {len(ocr_result.text)} chars, confidence {ocr_result.confidence:.2f}")
                return ocr_result
                
        except Exception as e:
            logger.warning(f"Strategy 3 failed with exception: {e}")
        
        logger.warning("All OCR strategies failed")
        return None
    
    def _generate_diagnostics(self, image, ocr_status):
        """Generate diagnostic information for failed OCR"""
        diagnostics = []
        
        try:
            # Image diagnostics
            height, width = image.shape[:2]
            channels = image.shape[2] if len(image.shape) == 3 else 1
            
            diagnostics.append(f"Image: {width}x{height}, {channels} channels")
            
            # Quality assessment
            quality_score = image_processor._assess_image_quality(image)
            diagnostics.append(f"Quality score: {quality_score:.2f}")
            
            if quality_score < 0.3:
                diagnostics.append("Image quality is very low")
            elif quality_score < 0.5:
                diagnostics.append("Image quality is below average")
            
            # OCR engine diagnostics
            if not ocr_status['tesseract_available']:
                diagnostics.append("Tesseract OCR not available")
            if not ocr_status['easyocr_available']:
                diagnostics.append("EasyOCR not available")
            
            # Recommendations
            recommendations = []
            if quality_score < 0.5:
                recommendations.append("try a higher resolution image")
            if width < 800 or height < 600:
                recommendations.append("use a larger image")
            if not ocr_status['tesseract_available'] and not ocr_status['easyocr_available']:
                recommendations.append("install OCR software")
                
            if recommendations:
                diagnostics.append(f"Recommendations: {', '.join(recommendations)}")
            
        except Exception as e:
            diagnostics.append(f"Diagnostic error: {e}")
        
        return " | ".join(diagnostics)


# Global receipt processor instance
receipt_processor = ReceiptProcessor()
