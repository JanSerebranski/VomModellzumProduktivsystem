#!/usr/bin/env python3
"""
EasyOCR Service als Alternative zu Tesseract
Bietet OCR-Funktionalität ohne Tesseract Installation
"""

import easyocr
import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import time

class EasyOCRService:
    def __init__(self, languages: List[str] = ['de', 'en']):
        """Initialize EasyOCR Reader"""
        try:
            self.reader = easyocr.Reader(languages, gpu=False)  # CPU-only für Kompatibilität
            self.languages = languages
            print(f"✅ EasyOCR initialisiert mit Sprachen: {languages}")
        except Exception as e:
            print(f"❌ EasyOCR Initialisierung fehlgeschlagen: {e}")
            self.reader = None
    
    def extract_text(self, image_path: str, confidence_threshold: float = 0.5) -> Dict:
        """Extrahiert Text aus Bild"""
        if not self.reader:
            return {'text': '', 'confidence': 0.0, 'error': 'EasyOCR nicht initialisiert'}
        
        try:
            start_time = time.time()
            
            # Lade Bild
            if isinstance(image_path, (str, Path)):
                image = cv2.imread(str(image_path))
            else:
                # Bereits geladenes Bild
                image = image_path
            
            if image is None:
                return {'text': '', 'confidence': 0.0, 'error': 'Bild konnte nicht geladen werden'}
            
            # EasyOCR Extraktion
            results = self.reader.readtext(image, detail=1)
            
            # Filtere nach Confidence
            filtered_results = [
                result for result in results 
                if result[2] >= confidence_threshold
            ]
            
            # Extrahiere Text und durchschnittliche Confidence
            text_parts = []
            confidences = []
            
            for bbox, text, conf in filtered_results:
                text_parts.append(text)
                confidences.append(conf)
            
            final_text = ' '.join(text_parts)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
            
            processing_time = time.time() - start_time
            
            return {
                'text': final_text,
                'confidence': avg_confidence,
                'processing_time': processing_time,
                'results_count': len(filtered_results),
                'method': 'easyocr'
            }
            
        except Exception as e:
            return {'text': '', 'confidence': 0.0, 'error': str(e)}
    
    def extract_german_receipt_data(self, image_path: str) -> Dict:
        """Spezielle Extraktion für deutsche Rechnungen"""
        ocr_result = self.extract_text(image_path, confidence_threshold=0.3)
        
        if ocr_result.get('error'):
            return ocr_result
        
        text = ocr_result['text']
        
        # Extrahiere strukturierte Daten
        structured_data = {
            'total_amount': self._extract_total_amount(text),
            'date': self._extract_date(text),
            'company': self._extract_company_name(text),
            'raw_text': text,
            'confidence': ocr_result['confidence']
        }
        
        return structured_data
    
    def _extract_total_amount(self, text: str) -> Optional[float]:
        """Extrahiert Gesamtbetrag aus Text"""
        import re
        
        patterns = [
            r'(?:gesamt|total|summe).*?(\d+[,\.]\d{2})',
            r'(\d+[,\.]\d{2})\s*€',
            r'(\d+[,\.]\d{2})\s*EUR'
        ]
        
        amounts = []
        for pattern in patterns:
            matches = re.finditer(pattern, text.lower())
            for match in matches:
                try:
                    amount_str = match.group(1).replace(',', '.')
                    amounts.append(float(amount_str))
                except (ValueError, IndexError):
                    continue
        
        return max(amounts) if amounts else None
    
    def _extract_date(self, text: str) -> Optional[str]:
        """Extrahiert Datum aus Text"""
        import re
        
        date_patterns = [
            r'(\d{1,2}[\.\/]\d{1,2}[\.\/]\d{2,4})',
            r'(\d{2,4}-\d{1,2}-\d{1,2})'
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1)
        
        return None
    
    def _extract_company_name(self, text: str) -> Optional[str]:
        """Extrahiert Firmennamen (erste sinnvolle Zeile)"""
        lines = text.split('\n') if '\n' in text else text.split(' ')
        
        for line in lines[:5]:  # Erste 5 "Zeilen"
            line = line.strip()
            if len(line) > 3 and len(line) < 50:
                if not line.replace(' ', '').isdigit():
                    return line
        
        return None

# Globaler EasyOCR Service
easyocr_service = EasyOCRService(['de', 'en'])

def get_easyocr_service() -> EasyOCRService:
    """Returns global EasyOCR service instance"""
    return easyocr_service
