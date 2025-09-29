"""
Test data generator for Receipt Recognition System
Creates synthetic German receipts and invoices for testing
"""

import random
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
import os
from pathlib import Path
from loguru import logger


class TestDataGenerator:
    """Generate synthetic German receipt data for testing"""
    
    def __init__(self):
        self.companies = [
            "REWE Markt GmbH",
            "EDEKA Minden-Hannover",
            "Kaufland Deutschland",
            "ALDI SÜD",
            "Lidl Dienstleistung GmbH",
            "MediaMarkt Deutschland",
            "Saturn Deutschland",
            "H&M Deutschland",
            "C&A Mode GmbH",
            "Sparkasse Köln Bonn"
        ]
        
        self.addresses = [
            "Musterstraße 123\n50667 Köln",
            "Hauptstraße 45\n10117 Berlin",
            "Bahnhofstraße 89\n80331 München",
            "Königsallee 67\n40212 Düsseldorf",
            "Marktplatz 12\n20095 Hamburg",
            "Poststraße 34\n60311 Frankfurt",
            "Schillerplatz 56\n70173 Stuttgart",
            "Altstadt 78\n30159 Hannover"
        ]
        
        self.items = [
            ("Milch 3.5% 1L", 1.49),
            ("Brot Vollkorn 500g", 2.29),
            ("Käse Gouda 200g", 3.99),
            ("Äpfel 1kg", 2.79),
            ("Kaffee 500g", 4.99),
            ("Laptop HP Pavilion", 699.00),
            ("Smartphone Samsung Galaxy", 299.00),
            ("Kopfhörer Sony", 89.99),
            ("T-Shirt Baumwolle", 19.99),
            ("Jeans Herren", 49.99),
            ("Shampoo 250ml", 3.49),
            ("Zahnpasta 75ml", 1.99)
        ]
    
    def generate_receipt_text(self, receipt_type: str = "receipt") -> Dict[str, str]:
        """Generate synthetic receipt text"""
        
        # Basic information
        company = random.choice(self.companies)
        address = random.choice(self.addresses)
        
        # Generate date (last 30 days)
        date_obj = datetime.now() - timedelta(days=random.randint(0, 30))
        date_str = date_obj.strftime("%d.%m.%Y")
        time_str = f"{random.randint(8, 22):02d}:{random.randint(0, 59):02d}"
        
        # Generate numbers
        invoice_number = f"RG-{random.randint(100000, 999999)}"
        customer_number = f"KD{random.randint(10000, 99999)}"
        
        # Generate items and calculate totals
        num_items = random.randint(1, 5)
        selected_items = random.sample(self.items, num_items)
        
        item_lines = []
        subtotal = 0.0
        
        for item_name, price in selected_items:
            quantity = random.randint(1, 3)
            total_price = price * quantity
            subtotal += total_price
            
            if quantity == 1:
                item_lines.append(f"{item_name}                    {total_price:.2f} €")
            else:
                item_lines.append(f"{item_name} {quantity}x {price:.2f}        {total_price:.2f} €")
        
        # Calculate tax (19% for most items, 7% for food)
        tax_rate = 0.19 if "Laptop" in str(selected_items) or "Smartphone" in str(selected_items) else 0.07
        tax_amount = subtotal * tax_rate / (1 + tax_rate)
        net_amount = subtotal - tax_amount
        
        # Build receipt text
        if receipt_type == "receipt":
            receipt_text = f"""
{company}
{address}

KASSENBON
========================================

Datum: {date_str}    Zeit: {time_str}
Kasse: 003    Bon-Nr.: {random.randint(1000, 9999)}

{chr(10).join(item_lines)}

========================================
Zwischensumme:                {net_amount:.2f} €
MwSt {int(tax_rate * 100)}%:                      {tax_amount:.2f} €
----------------------------------------
SUMME:                       {subtotal:.2f} €

Bar:                         {subtotal:.2f} €
Rückgeld:                         0,00 €

Vielen Dank für Ihren Einkauf!
Beleg-Nr: {invoice_number}
Kunden-Nr: {customer_number}

Öffnungszeiten:
Mo-Sa: 07:00-22:00, So: 08:00-20:00
"""
        else:  # invoice
            receipt_text = f"""
{company}
{address}
Telefon: 0221-{random.randint(100000, 999999)}
E-Mail: info@{company.lower().replace(' ', '').replace('&', 'und')}.de

RECHNUNG
========================================

Rechnungsnummer: {invoice_number}
Kundennummer: {customer_number}
Rechnungsdatum: {date_str}

Rechnung an:
Max Mustermann
Beispielstraße 123
12345 Musterstadt

========================================

{chr(10).join(item_lines)}

========================================
Netto-Betrag:                {net_amount:.2f} €
Umsatzsteuer {int(tax_rate * 100)}%:           {tax_amount:.2f} €
----------------------------------------
GESAMTBETRAG:               {subtotal:.2f} €

Zahlungsziel: 14 Tage
Bei Rückfragen wenden Sie sich gerne an uns.

Mit freundlichen Grüßen
{company}
"""
        
        return {
            'text': receipt_text.strip(),
            'total_amount': f"{subtotal:.2f}",
            'tax_amount': f"{tax_amount:.2f}",
            'date': date_obj.strftime("%Y-%m-%d"),
            'customer_number': customer_number,
            'invoice_number': invoice_number,
            'company': company
        }
    
    def create_test_receipt_files(self, output_dir: str = "test_data", count: int = 10) -> List[str]:
        """Create test receipt text files"""
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        created_files = []
        
        for i in range(count):
            receipt_type = "receipt" if i % 2 == 0 else "invoice"
            receipt_data = self.generate_receipt_text(receipt_type)
            
            # Create filename
            filename = f"test_{receipt_type}_{i+1:03d}.txt"
            file_path = output_path / filename
            
            # Write to file
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(receipt_data['text'])
                
                created_files.append(str(file_path))
                logger.info(f"Created test file: {file_path}")
                
            except Exception as e:
                logger.error(f"Failed to create test file {file_path}: {e}")
        
        return created_files
    
    def get_sample_receipts(self) -> List[Dict[str, str]]:
        """Get a list of sample receipt data for immediate testing"""
        
        samples = []
        
        # Generate different types of receipts
        receipt_types = ["receipt", "invoice"]
        
        for i, receipt_type in enumerate(receipt_types):
            receipt_data = self.generate_receipt_text(receipt_type)
            samples.append(receipt_data)
        
        return samples
    
    def create_sample_data_for_testing(self) -> Dict[str, List[str]]:
        """Create comprehensive test data for the system"""
        
        # Create test directory
        test_dir = Path("test_data")
        test_dir.mkdir(exist_ok=True)
        
        # Generate various receipt formats
        created_files = []
        
        # German supermarket receipts
        for i in range(3):
            receipt_data = self.generate_receipt_text("receipt")
            filename = f"supermarket_receipt_{i+1}.txt"
            file_path = test_dir / filename
            
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(receipt_data['text'])
            created_files.append(str(file_path))
        
        # German invoices
        for i in range(3):
            receipt_data = self.generate_receipt_text("invoice")
            filename = f"invoice_{i+1}.txt"
            file_path = test_dir / filename
            
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(receipt_data['text'])
            created_files.append(str(file_path))
        
        logger.info(f"Created {len(created_files)} test files in {test_dir}")
        
        return {
            "files": created_files,
            "directory": str(test_dir)
        }


# Global test data generator instance
test_data_generator = TestDataGenerator()
