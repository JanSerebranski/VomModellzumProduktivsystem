"""
Information extraction service for German receipts and invoices
"""

import re
from typing import Dict, Optional, List, Tuple
from datetime import datetime
import unicodedata
from loguru import logger

from app.models import ExtractedField, ReceiptData
from app.services.ocr_service import OCRResult


class InformationExtractor:
    """Extract structured information from German receipt/invoice text"""
    
    def __init__(self):
        # German patterns for information extraction
        self.patterns = {
            'total_amount': [
                r'(?:summe|gesamt|total|betrag|zu zahlen)[\s:]*(\d+[,.]\d{2})\s*€?',
                r'€\s*(\d+[,.]\d{2})(?:\s*€)?',
                r'(\d+[,.]\d{2})\s*€(?:\s*(?:gesamt|total))?',
                r'(?:endbetrag|gesamtbetrag)[\s:]*(\d+[,.]\d{2})'
            ],
            'tax_amount': [
                r'(?:mwst|ust|steuer|tax)[\s:]*(\d+[,.]\d{2})\s*€?',
                r'(?:mehrwertsteuer|umsatzsteuer)[\s:]*(\d+[,.]\d{2})',
                r'(\d+[,.]\d{2})\s*€?\s*(?:mwst|ust)',
                r'(?:19%|7%)\s*(\d+[,.]\d{2})'
            ],
            'date': [
                r'(?:datum|date)[\s:]*(\d{1,2}[.\/-]\d{1,2}[.\/-]\d{2,4})',
                r'(\d{1,2}[.\/-]\d{1,2}[.\/-]\d{2,4})',
                r'(\d{2,4}[-\/\.]\d{1,2}[-\/\.]\d{1,2})',
                r'(?:vom|am)[\s:]*(\d{1,2}[.\/-]\d{1,2}[.\/-]\d{2,4})'
            ],
            'customer_number': [
                r'(?:kunden?[-\s]?nr|kundennummer|customer\s*(?:no|number))[\s:]*([a-zA-Z0-9\-\/]+)',
                r'(?:kd[-\s]?nr)[\s:]*([a-zA-Z0-9\-\/]+)',
                r'(?:kunde)[\s:]*([a-zA-Z0-9\-\/]{3,})'
            ],
            'invoice_number': [
                r'(?:rechnung?s?[-\s]?nr|rechnungsnummer|invoice\s*(?:no|number))[\s:]*([a-zA-Z0-9\-\/]+)',
                r'(?:rg[-\s]?nr|re[-\s]?nr)[\s:]*([a-zA-Z0-9\-\/]+)',
                r'(?:beleg[-\s]?nr|belegnummer)[\s:]*([a-zA-Z0-9\-\/]+)',
                r'(?:quittung[-\s]?nr)[\s:]*([a-zA-Z0-9\-\/]+)'
            ]
        }
        
        # Additional context patterns for better accuracy
        self.context_patterns = {
            'amount_context': [
                r'(?:betrag|summe|gesamt|total|zu zahlen|endsumme)',
                r'€',
                r'eur'
            ],
            'date_context': [
                r'(?:datum|date|vom|am)',
                r'\d{2}[.\/-]\d{2}[.\/-]\d{4}'
            ]
        }
    
    def normalize_text(self, text: str) -> str:
        """Normalize text for better pattern matching"""
        if not text:
            return ""
        
        # Convert to lowercase
        normalized = text.lower()
        
        # Remove extra whitespace
        normalized = re.sub(r'\s+', ' ', normalized)
        
        # Normalize unicode characters
        normalized = unicodedata.normalize('NFKD', normalized)
        
        return normalized.strip()
    
    def extract_amount(self, text: str, patterns: List[str]) -> Optional[ExtractedField]:
        """Extract monetary amount with confidence scoring"""
        normalized_text = self.normalize_text(text)
        best_match = None
        best_confidence = 0.0
        best_position = None
        
        for pattern in patterns:
            matches = list(re.finditer(pattern, normalized_text, re.IGNORECASE | re.MULTILINE))
            
            for match in matches:
                amount_str = match.group(1)
                position = {
                    'start': match.start(),
                    'end': match.end(),
                    'x': 0, 'y': 0, 'width': 0, 'height': 0
                }
                
                # Normalize amount format (comma to dot)
                normalized_amount = amount_str.replace(',', '.')
                
                try:
                    amount_value = float(normalized_amount)
                    
                    # Skip unrealistic amounts
                    if amount_value <= 0 or amount_value > 99999:
                        continue
                    
                    # Calculate confidence based on context
                    confidence = self._calculate_amount_confidence(text, match, amount_value)
                    
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_match = f"{amount_value:.2f}"
                        best_position = position
                        
                except ValueError:
                    continue
        
        if best_match:
            return ExtractedField(
                value=best_match,
                confidence=best_confidence,
                position=best_position
            )
        
        return ExtractedField()
    
    def _calculate_amount_confidence(self, text: str, match: re.Match, amount: float) -> float:
        """Calculate confidence score for amount extraction"""
        confidence = 0.5  # Base confidence
        
        # Get surrounding context
        start = max(0, match.start() - 50)
        end = min(len(text), match.end() + 50)
        context = text[start:end].lower()
        
        # Boost confidence for context keywords
        context_keywords = ['summe', 'gesamt', 'total', 'betrag', 'zu zahlen', 'endbetrag']
        for keyword in context_keywords:
            if keyword in context:
                confidence += 0.15
        
        # Boost for EUR symbol proximity
        if '€' in context or 'eur' in context:
            confidence += 0.1
        
        # Reasonable amount range boosts confidence
        if 1 <= amount <= 1000:
            confidence += 0.1
        elif amount <= 10000:
            confidence += 0.05
        
        # Pattern quality bonus
        if re.search(r'(?:summe|gesamt|total).*?€', context):
            confidence += 0.1
        
        return min(confidence, 1.0)
    
    def extract_date(self, text: str) -> Optional[ExtractedField]:
        """Extract date with various German formats"""
        normalized_text = self.normalize_text(text)
        best_match = None
        best_confidence = 0.0
        best_position = None
        
        date_patterns = self.patterns['date']
        
        for pattern in date_patterns:
            matches = list(re.finditer(pattern, normalized_text, re.IGNORECASE))
            
            for match in matches:
                date_str = match.group(1)
                position = {
                    'start': match.start(),
                    'end': match.end(),
                    'x': 0, 'y': 0, 'width': 0, 'height': 0
                }
                
                # Try to parse the date
                parsed_date = self._parse_german_date(date_str)
                if parsed_date:
                    confidence = self._calculate_date_confidence(text, match)
                    
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_match = parsed_date.strftime('%Y-%m-%d')
                        best_position = position
        
        if best_match:
            return ExtractedField(
                value=best_match,
                confidence=best_confidence,
                position=best_position
            )
        
        return ExtractedField()
    
    def _parse_german_date(self, date_str: str) -> Optional[datetime]:
        """Parse German date formats"""
        # Common German date formats
        date_formats = [
            '%d.%m.%Y',
            '%d.%m.%y',
            '%d/%m/%Y',
            '%d/%m/%y',
            '%d-%m-%Y',
            '%d-%m-%y',
            '%Y-%m-%d',
            '%Y/%m/%d'
        ]
        
        for fmt in date_formats:
            try:
                parsed = datetime.strptime(date_str.strip(), fmt)
                
                # Convert 2-digit years
                if parsed.year < 1950:
                    parsed = parsed.replace(year=parsed.year + 100)
                
                # Validate reasonable date range
                current_year = datetime.now().year
                if 1900 <= parsed.year <= current_year + 1:
                    return parsed
                    
            except ValueError:
                continue
        
        return None
    
    def _calculate_date_confidence(self, text: str, match: re.Match) -> float:
        """Calculate confidence for date extraction"""
        confidence = 0.6  # Base confidence
        
        # Get context
        start = max(0, match.start() - 30)
        end = min(len(text), match.end() + 30)
        context = text[start:end].lower()
        
        # Boost for date context keywords
        if any(keyword in context for keyword in ['datum', 'date', 'vom', 'am']):
            confidence += 0.2
        
        # Format quality bonus
        date_str = match.group(1)
        if re.match(r'\d{2}\.\d{2}\.\d{4}', date_str):  # DD.MM.YYYY
            confidence += 0.15
        
        return min(confidence, 1.0)
    
    def extract_number_field(self, text: str, patterns: List[str], field_name: str) -> Optional[ExtractedField]:
        """Extract customer or invoice number"""
        normalized_text = self.normalize_text(text)
        best_match = None
        best_confidence = 0.0
        best_position = None
        
        for pattern in patterns:
            matches = list(re.finditer(pattern, normalized_text, re.IGNORECASE))
            
            for match in matches:
                number = match.group(1).strip()
                position = {
                    'start': match.start(),
                    'end': match.end(),
                    'x': 0, 'y': 0, 'width': 0, 'height': 0
                }
                
                # Validate number format
                if len(number) < 2 or len(number) > 50:
                    continue
                
                confidence = self._calculate_number_confidence(text, match, number, field_name)
                
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_match = number.upper()  # Normalize to uppercase
                    best_position = position
        
        if best_match:
            return ExtractedField(
                value=best_match,
                confidence=best_confidence,
                position=best_position
            )
        
        return ExtractedField()
    
    def _calculate_number_confidence(self, text: str, match: re.Match, number: str, field_type: str) -> float:
        """Calculate confidence for number field extraction"""
        confidence = 0.5
        
        # Get context
        start = max(0, match.start() - 30)
        end = min(len(text), match.end() + 30)
        context = text[start:end].lower()
        
        # Field-specific confidence boosts
        if field_type == 'customer':
            context_words = ['kunde', 'customer', 'kd', 'kundennummer']
        else:  # invoice
            context_words = ['rechnung', 'invoice', 'rg', 'beleg', 'quittung']
        
        if any(word in context for word in context_words):
            confidence += 0.2
        
        # Format quality bonus
        if re.match(r'^[A-Z0-9\-\/]+$', number.upper()):
            confidence += 0.1
        
        # Length bonus (reasonable length)
        if 3 <= len(number) <= 20:
            confidence += 0.1
        
        return min(confidence, 1.0)
    
    def enhance_with_position_data(self, extracted_data: ReceiptData, ocr_result: OCRResult) -> ReceiptData:
        """Enhance extracted data with position information from OCR bounding boxes"""
        
        if not ocr_result.bounding_boxes:
            return extracted_data
        
        # Map extracted text to OCR bounding boxes
        fields_to_enhance = [
            ('total_amount', extracted_data.total_amount),
            ('tax_amount', extracted_data.tax_amount),
            ('date', extracted_data.date),
            ('customer_number', extracted_data.customer_number),
            ('invoice_number', extracted_data.invoice_number)
        ]
        
        for field_name, field_data in fields_to_enhance:
            if field_data.value:
                # Find matching bounding box
                best_box = self._find_matching_bbox(field_data.value, ocr_result.bounding_boxes)
                if best_box:
                    field_data.position = {
                        'x': best_box['x'],
                        'y': best_box['y'],
                        'width': best_box['width'],
                        'height': best_box['height']
                    }
        
        return extracted_data
    
    def _find_matching_bbox(self, value: str, bounding_boxes: List[Dict]) -> Optional[Dict]:
        """Find bounding box that best matches the extracted value"""
        best_match = None
        best_score = 0
        
        for bbox in bounding_boxes:
            bbox_text = bbox.get('text', '').strip()
            if not bbox_text:
                continue
            
            # Calculate similarity score
            score = self._calculate_text_similarity(value, bbox_text)
            if score > best_score and score > 0.7:  # Minimum similarity threshold
                best_score = score
                best_match = bbox
        
        return best_match
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate text similarity between extracted value and OCR text"""
        # Simple similarity based on common characters
        text1_norm = self.normalize_text(text1)
        text2_norm = self.normalize_text(text2)
        
        if text1_norm in text2_norm or text2_norm in text1_norm:
            return 0.9
        
        # Character overlap score
        set1 = set(text1_norm.replace(' ', ''))
        set2 = set(text2_norm.replace(' ', ''))
        
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    def extract_information(self, ocr_result: OCRResult) -> ReceiptData:
        """Main method to extract all information from OCR result"""
        logger.info(f"Extracting information from OCR text ({len(ocr_result.text)} chars)")
        
        extracted_data = ReceiptData()
        
        if not ocr_result.text:
            logger.warning("No text provided for information extraction")
            return extracted_data
        
        # Extract each field
        extracted_data.total_amount = self.extract_amount(
            ocr_result.text, 
            self.patterns['total_amount']
        ) or ExtractedField()
        
        extracted_data.tax_amount = self.extract_amount(
            ocr_result.text, 
            self.patterns['tax_amount']
        ) or ExtractedField()
        
        extracted_data.date = self.extract_date(ocr_result.text) or ExtractedField()
        
        extracted_data.customer_number = self.extract_number_field(
            ocr_result.text, 
            self.patterns['customer_number'], 
            'customer'
        ) or ExtractedField()
        
        extracted_data.invoice_number = self.extract_number_field(
            ocr_result.text, 
            self.patterns['invoice_number'], 
            'invoice'
        ) or ExtractedField()
        
        # Add metadata
        extracted_data.raw_text = ocr_result.text
        extracted_data.processing_time = ocr_result.processing_time
        extracted_data.ocr_confidence = ocr_result.confidence
        
        # Enhance with position data
        extracted_data = self.enhance_with_position_data(extracted_data, ocr_result)
        
        logger.info(f"Information extraction completed - Fields found: "
                   f"Total: {bool(extracted_data.total_amount.value)}, "
                   f"Tax: {bool(extracted_data.tax_amount.value)}, "
                   f"Date: {bool(extracted_data.date.value)}, "
                   f"Customer: {bool(extracted_data.customer_number.value)}, "
                   f"Invoice: {bool(extracted_data.invoice_number.value)}")
        
        return extracted_data


# Global information extractor instance
information_extractor = InformationExtractor()
