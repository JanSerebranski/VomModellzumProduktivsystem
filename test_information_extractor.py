"""
Unit tests for the information extraction service
"""

import pytest
from app.services.information_extractor import information_extractor, InformationExtractor
from app.services.ocr_service import OCRResult


class TestInformationExtractor:
    """Test cases for the information extractor"""
    
    def test_extract_german_total_amount(self):
        """Test extraction of German total amounts"""
        
        test_text = """
        REWE Markt GmbH
        Musterstraße 123
        
        Milch 1L                     1,49 €
        Brot                         2,29 €
        
        Zwischensumme:              3,78 €
        MwSt 7%:                    0,25 €
        ========================================
        SUMME:                      4,03 €
        """
        
        ocr_result = OCRResult(
            text=test_text,
            confidence=0.9,
            bounding_boxes=[],
            processing_time=0.5
        )
        
        extracted = information_extractor.extract_information(ocr_result)
        
        assert extracted.total_amount.value == "4.03"
        assert extracted.total_amount.confidence > 0.7
    
    def test_extract_tax_amount(self):
        """Test extraction of tax amounts"""
        
        test_text = """
        Rechnung Nr: RG-123456
        
        Artikel                     100,00 €
        Umsatzsteuer 19%:            19,00 €
        Gesamtbetrag:               119,00 €
        """
        
        ocr_result = OCRResult(
            text=test_text,
            confidence=0.85,
            bounding_boxes=[],
            processing_time=0.3
        )
        
        extracted = information_extractor.extract_information(ocr_result)
        
        assert extracted.tax_amount.value == "19.00"
        assert extracted.total_amount.value == "119.00"
    
    def test_extract_german_date(self):
        """Test extraction of German date formats"""
        
        test_cases = [
            ("Datum: 15.12.2023", "2023-12-15"),
            ("vom 05.01.2024", "2024-01-05"),
            ("28/11/2023", "2023-11-28"),
            ("Rechnungsdatum: 31.03.2024", "2024-03-31")
        ]
        
        for test_text, expected_date in test_cases:
            ocr_result = OCRResult(
                text=test_text,
                confidence=0.9,
                bounding_boxes=[],
                processing_time=0.1
            )
            
            extracted = information_extractor.extract_information(ocr_result)
            assert extracted.date.value == expected_date, f"Failed for: {test_text}"
    
    def test_extract_customer_number(self):
        """Test extraction of customer numbers"""
        
        test_cases = [
            ("Kunden-Nr: KD12345", "KD12345"),
            ("Kundennummer: 987654", "987654"),
            ("Customer No: ABC-123", "ABC-123"),
            ("KD-Nr: XYZ789", "XYZ789")
        ]
        
        for test_text, expected_number in test_cases:
            ocr_result = OCRResult(
                text=test_text,
                confidence=0.9,
                bounding_boxes=[],
                processing_time=0.1
            )
            
            extracted = information_extractor.extract_information(ocr_result)
            assert extracted.customer_number.value == expected_number.upper()
    
    def test_extract_invoice_number(self):
        """Test extraction of invoice numbers"""
        
        test_cases = [
            ("Rechnungsnummer: RG-2024-001", "RG-2024-001"),
            ("RG-Nr: 123456", "123456"),
            ("Invoice No: INV-789", "INV-789"),
            ("Beleg-Nr: B2024-123", "B2024-123")
        ]
        
        for test_text, expected_number in test_cases:
            ocr_result = OCRResult(
                text=test_text,
                confidence=0.9,
                bounding_boxes=[],
                processing_time=0.1
            )
            
            extracted = information_extractor.extract_information(ocr_result)
            assert extracted.invoice_number.value == expected_number.upper()
    
    def test_complete_german_receipt(self):
        """Test extraction from a complete German receipt"""
        
        receipt_text = """
        EDEKA Minden-Hannover
        Hauptstraße 45
        10117 Berlin
        
        KASSENBON
        ========================================
        
        Datum: 25.11.2024    Zeit: 14:30
        Kasse: 003    Bon-Nr.: 7542
        
        Milch 3.5% 1L                    1,49 €
        Brot Vollkorn 500g               2,29 €
        Käse Gouda 200g                  3,99 €
        
        ========================================
        Zwischensumme:                   7,30 €
        MwSt 7%:                         0,47 €
        ----------------------------------------
        SUMME:                           7,77 €
        
        Bar:                             7,77 €
        Rückgeld:                        0,00 €
        
        Vielen Dank für Ihren Einkauf!
        Beleg-Nr: RG-789012
        Kunden-Nr: KD54321
        """
        
        ocr_result = OCRResult(
            text=receipt_text,
            confidence=0.92,
            bounding_boxes=[],
            processing_time=1.2
        )
        
        extracted = information_extractor.extract_information(ocr_result)
        
        # Check all extracted fields
        assert extracted.total_amount.value == "7.77"
        assert extracted.tax_amount.value == "0.47"
        assert extracted.date.value == "2024-11-25"
        assert extracted.customer_number.value == "KD54321"
        assert extracted.invoice_number.value == "RG-789012"
        
        # Check confidence scores
        assert all([
            extracted.total_amount.confidence > 0.5,
            extracted.tax_amount.confidence > 0.5,
            extracted.date.confidence > 0.5,
            extracted.customer_number.confidence > 0.5,
            extracted.invoice_number.confidence > 0.5
        ])
    
    def test_edge_cases(self):
        """Test edge cases and invalid inputs"""
        
        # Empty text
        ocr_result = OCRResult(text="", confidence=0.0, bounding_boxes=[], processing_time=0.0)
        extracted = information_extractor.extract_information(ocr_result)
        
        assert not extracted.total_amount.value
        assert not extracted.date.value
        
        # Text without relevant information
        ocr_result = OCRResult(
            text="This is just random text without any receipt information",
            confidence=0.9,
            bounding_boxes=[],
            processing_time=0.1
        )
        extracted = information_extractor.extract_information(ocr_result)
        
        assert not extracted.total_amount.value
        assert not extracted.tax_amount.value
    
    def test_confidence_scoring(self):
        """Test confidence scoring mechanism"""
        
        # High confidence case (clear context)
        high_conf_text = "Gesamtsumme: 25,99 € (inkl. MwSt)"
        ocr_result = OCRResult(text=high_conf_text, confidence=0.95, bounding_boxes=[], processing_time=0.1)
        extracted = information_extractor.extract_information(ocr_result)
        
        high_confidence = extracted.total_amount.confidence
        
        # Low confidence case (ambiguous context)
        low_conf_text = "25,99 € somewhere in text"
        ocr_result = OCRResult(text=low_conf_text, confidence=0.95, bounding_boxes=[], processing_time=0.1)
        extracted = information_extractor.extract_information(ocr_result)
        
        low_confidence = extracted.total_amount.confidence
        
        # High confidence should be significantly higher
        assert high_confidence > low_confidence
        assert high_confidence > 0.7
    
    def test_normalize_text(self):
        """Test text normalization"""
        
        extractor = InformationExtractor()
        
        test_cases = [
            ("  Multiple   Spaces  ", "multiple spaces"),
            ("UPPERCASE TEXT", "uppercase text"),
            ("Mixed CASE text", "mixed case text"),
            ("Special\u00a0Characters", "special characters")  # Non-breaking space
        ]
        
        for input_text, expected in test_cases:
            result = extractor.normalize_text(input_text)
            assert result == expected
