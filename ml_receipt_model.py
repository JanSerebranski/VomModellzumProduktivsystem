"""
ML-basierte Rechnungserkennung mit Kaggle-Datensätzen
Verwendet verschiedene Modelle für OCR und Information Extraction
"""

import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import json
import pickle
from dataclasses import dataclass
from loguru import logger

# ML Libraries
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf_available = True
except ImportError:
    tf_available = False
    logger.warning("TensorFlow not available - ML features disabled")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    sklearn_available = True
except ImportError:
    sklearn_available = False
    logger.warning("Scikit-learn not available - ML features disabled")

try:
    import torch
    import torch.nn as nn
    torch_available = True
except ImportError:
    torch_available = False
    logger.warning("PyTorch not available - advanced ML features disabled")


@dataclass
class ReceiptMLResult:
    """ML-based receipt recognition result"""
    text: str
    confidence: float
    extracted_data: Dict[str, Any]
    model_used: str
    processing_time: float


class ReceiptImageClassifier:
    """Klassifiziert Rechnungsbilder und optimiert Preprocessing"""
    
    def __init__(self):
        self.model = None
        self.model_path = Path("models/receipt_classifier.pkl")
        
    def prepare_image_features(self, image: np.ndarray) -> np.ndarray:
        """Extrahiert Features aus Rechnungsbild"""
        try:
            # Resize to standard size
            resized = cv2.resize(image, (224, 224))
            
            # Convert to grayscale for analysis
            if len(resized.shape) == 3:
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            else:
                gray = resized
            
            # Extract features
            features = []
            
            # 1. Basic image statistics
            features.extend([
                gray.mean(),  # Average brightness
                gray.std(),   # Contrast
                gray.min(),   # Darkest pixel
                gray.max()    # Brightest pixel
            ])
            
            # 2. Edge detection features
            edges = cv2.Canny(gray, 50, 150)
            features.extend([
                edges.sum(),  # Total edge pixels
                (edges > 0).sum()  # Number of edge pixels
            ])
            
            # 3. Text-like pattern detection
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            morphed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            features.append(morphed.std())
            
            # 4. Histogram features
            hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
            features.extend(hist.flatten())
            
            return np.array(features).reshape(1, -1)
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            return np.array([]).reshape(1, -1)
    
    def classify_receipt_type(self, image: np.ndarray) -> str:
        """Klassifiziert den Rechnungstyp"""
        try:
            if self.model is None:
                return "generic"
            
            features = self.prepare_image_features(image)
            if features.shape[1] == 0:
                return "generic"
            
            prediction = self.model.predict(features)[0]
            return prediction
            
        except Exception as e:
            logger.error(f"Receipt classification failed: {e}")
            return "generic"


class ReceiptTextExtractor:
    """Verbesserte Textextraktion mit ML-Unterstützung"""
    
    def __init__(self):
        self.vectorizer = None
        self.confidence_model = None
        self.model_path = Path("models/text_quality_model.pkl")
        
    def extract_with_confidence(self, image: np.ndarray, ocr_result: str) -> Tuple[str, float]:
        """Extrahiert Text und schätzt Confidence mit ML"""
        try:
            if not ocr_result.strip():
                return "", 0.0
            
            # Basic confidence based on text characteristics
            base_confidence = self._calculate_base_confidence(ocr_result, image)
            
            # ML-enhanced confidence if model available
            if self.confidence_model is not None:
                ml_confidence = self._predict_confidence(ocr_result, image)
                final_confidence = (base_confidence + ml_confidence) / 2
            else:
                final_confidence = base_confidence
            
            return ocr_result, final_confidence
            
        except Exception as e:
            logger.error(f"Text extraction with confidence failed: {e}")
            return ocr_result, 0.5
    
    def _calculate_base_confidence(self, text: str, image: np.ndarray) -> float:
        """Berechnet Basis-Confidence basierend auf Textmerkmalen"""
        confidence_factors = []
        
        # Text length factor
        if len(text) > 50:
            confidence_factors.append(0.8)
        elif len(text) > 20:
            confidence_factors.append(0.6)
        else:
            confidence_factors.append(0.3)
        
        # Character diversity
        unique_chars = len(set(text.lower()))
        total_chars = len(text)
        if total_chars > 0:
            diversity = unique_chars / total_chars
            confidence_factors.append(min(1.0, diversity * 2))
        
        # Presence of typical receipt patterns
        patterns = ['€', '€', 'EUR', 'MwSt', 'USt', 'Summe', 'Total', 'Datum', 'Date']
        pattern_count = sum(1 for pattern in patterns if pattern.lower() in text.lower())
        confidence_factors.append(min(1.0, pattern_count / 5))
        
        # Image quality factor
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Sharpness (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness_score = min(1.0, laplacian_var / 1000)
        confidence_factors.append(sharpness_score)
        
        return sum(confidence_factors) / len(confidence_factors)
    
    def _predict_confidence(self, text: str, image: np.ndarray) -> float:
        """Verwendet ML-Modell zur Confidence-Vorhersage"""
        try:
            # This would use a trained model to predict confidence
            # For now, return base confidence
            return 0.7  # Placeholder
        except Exception:
            return 0.5


class ReceiptInformationExtractor:
    """ML-basierte Informationsextraktion aus Rechnungstext"""
    
    def __init__(self):
        self.models = {}
        self.model_dir = Path("models")
        self.model_dir.mkdir(exist_ok=True)
        
    def extract_structured_data(self, text: str, receipt_type: str = "generic") -> Dict[str, Any]:
        """Extrahiert strukturierte Daten aus Rechnungstext"""
        try:
            data = {}
            
            # Extract total amount
            data['total_amount'] = self._extract_total_amount(text)
            
            # Extract merchant name
            data['merchant_name'] = self._extract_merchant_name(text)
            
            # Extract date
            data['date'] = self._extract_date(text)
            
            # Extract items (if possible)
            data['items'] = self._extract_items(text)
            
            # Extract VAT information
            data['vat_amount'] = self._extract_vat(text)
            
            return data
            
        except Exception as e:
            logger.error(f"Information extraction failed: {e}")
            return {}
    
    def _extract_total_amount(self, text: str) -> Optional[float]:
        """Extrahiert Gesamtbetrag"""
        import re
        
        # Patterns für Gesamtbeträge
        patterns = [
            r'(?:summe|total|gesamt|betrag).*?(\d+[,\.]\d{2})',
            r'(\d+[,\.]\d{2})\s*€',
            r'€\s*(\d+[,\.]\d{2})',
            r'EUR\s*(\d+[,\.]\d{2})'
        ]
        
        amounts = []
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    amount_str = match.group(1).replace(',', '.')
                    amount = float(amount_str)
                    amounts.append(amount)
                except (ValueError, IndexError):
                    continue
        
        # Return highest amount (likely the total)
        return max(amounts) if amounts else None
    
    def _extract_merchant_name(self, text: str) -> Optional[str]:
        """Extrahiert Händlername"""
        lines = text.strip().split('\n')
        # Usually the merchant name is in the first few lines
        for line in lines[:5]:
            line = line.strip()
            if len(line) > 3 and len(line) < 50:
                # Skip lines with only numbers or common words
                if not line.replace(' ', '').isdigit():
                    return line
        return None
    
    def _extract_date(self, text: str) -> Optional[str]:
        """Extrahiert Datum"""
        import re
        
        date_patterns = [
            r'(\d{1,2}[\.\/]\d{1,2}[\.\/]\d{2,4})',
            r'(\d{2,4}-\d{1,2}-\d{1,2})',
            r'(\d{1,2}\.\d{1,2}\.\d{4})'
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1)
        
        return None
    
    def _extract_items(self, text: str) -> List[Dict[str, Any]]:
        """Extrahiert Artikel (basic implementation)"""
        # This is a simplified implementation
        # In a real ML model, this would be much more sophisticated
        lines = text.split('\n')
        items = []
        
        for line in lines:
            # Look for lines with prices
            if '€' in line or 'EUR' in line:
                parts = line.split()
                if len(parts) >= 2:
                    items.append({
                        'description': ' '.join(parts[:-1]),
                        'amount': parts[-1]
                    })
        
        return items[:10]  # Limit to first 10 items
    
    def _extract_vat(self, text: str) -> Optional[float]:
        """Extrahiert Mehrwertsteuer"""
        import re
        
        vat_patterns = [
            r'(?:mwst|ust|vat).*?(\d+[,\.]\d{2})',
            r'(\d+[,\.]\d{2})\s*%'
        ]
        
        for pattern in vat_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    vat_str = match.group(1).replace(',', '.')
                    return float(vat_str)
                except ValueError:
                    continue
        
        return None


class MLReceiptProcessor:
    """Hauptklasse für ML-basierte Rechnungsverarbeitung"""
    
    def __init__(self):
        self.classifier = ReceiptImageClassifier()
        self.text_extractor = ReceiptTextExtractor()
        self.info_extractor = ReceiptInformationExtractor()
        
        # Load models if available
        self._load_models()
    
    def _load_models(self):
        """Lädt trainierte ML-Modelle"""
        try:
            model_dir = Path("models")
            if model_dir.exists():
                logger.info("Loading ML models...")
                # Load models if they exist
                # This is where trained models would be loaded
            else:
                logger.info("No ML models found - using rule-based extraction")
        except Exception as e:
            logger.error(f"Failed to load ML models: {e}")
    
    def process_receipt(self, image: np.ndarray, ocr_text: str) -> ReceiptMLResult:
        """Verarbeitet Rechnung mit ML-Pipeline"""
        start_time = time.time()
        
        try:
            # 1. Classify receipt type
            receipt_type = self.classifier.classify_receipt_type(image)
            logger.info(f"Classified receipt type: {receipt_type}")
            
            # 2. Enhance text extraction with ML
            enhanced_text, confidence = self.text_extractor.extract_with_confidence(image, ocr_text)
            
            # 3. Extract structured information
            structured_data = self.info_extractor.extract_structured_data(enhanced_text, receipt_type)
            
            processing_time = time.time() - start_time
            
            return ReceiptMLResult(
                text=enhanced_text,
                confidence=confidence,
                extracted_data=structured_data,
                model_used="ml_enhanced",
                processing_time=processing_time
            )
            
        except Exception as e:
            logger.error(f"ML receipt processing failed: {e}")
            processing_time = time.time() - start_time
            
            # Fallback to basic processing
            return ReceiptMLResult(
                text=ocr_text,
                confidence=0.5,
                extracted_data={},
                model_used="fallback",
                processing_time=processing_time
            )


# Global ML processor instance
ml_processor = MLReceiptProcessor()


def train_models_from_kaggle():
    """
    Placeholder für Training mit Kaggle-Datensätzen
    
    Empfohlene Datensätze:
    1. CORD (Consolidated Receipt Dataset)
    2. SROIE (Scanned Receipts OCR and Information Extraction)
    3. FUNSD (Form Understanding in Noisy Scanned Documents)
    
    Trainingsschritte:
    1. Datensätze von Kaggle herunterladen
    2. Daten preprocessing
    3. Modelle trainieren (Classification, OCR Quality, Information Extraction)
    4. Modelle speichern
    """
    logger.info("Training functionality not implemented yet")
    logger.info("To implement:")
    logger.info("1. Download datasets from Kaggle")
    logger.info("2. Preprocess training data")
    logger.info("3. Train classification and extraction models")
    logger.info("4. Save trained models to ./models/ directory")
    
    # This would be implemented with actual training code
    pass
