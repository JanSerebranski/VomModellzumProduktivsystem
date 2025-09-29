#!/usr/bin/env python3
"""
ML Receipt Model Training
Trainiert ML-Modelle mit synthetischen Rechnungsdaten
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import cv2
from typing import Dict, List, Tuple
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
import joblib
import matplotlib.pyplot as plt

class ReceiptMLTrainer:
    def __init__(self):
        self.datasets_dir = Path('datasets')
        self.models_dir = Path('models')
        self.models_dir.mkdir(exist_ok=True)
        
        self.synthetic_dir = self.datasets_dir / 'synthetic_receipts'
        self.ocr_dir = self.datasets_dir / 'ocr_samples'
        
    def load_synthetic_data(self) -> Tuple[List, List]:
        """Lädt synthetische Rechnungsdaten"""
        print("📊 Lade synthetische Rechnungsdaten...")
        
        annotations = []
        images = []
        
        if not self.synthetic_dir.exists():
            print("❌ Keine synthetischen Daten gefunden!")
            return [], []
        
        json_files = list(self.synthetic_dir.glob('*.json'))
        print(f"   Gefunden: {len(json_files)} Rechnungen")
        
        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    annotation = json.load(f)
                
                # Lade korrespondierendes Bild
                img_file = json_file.with_suffix('.png')
                if img_file.exists():
                    image = cv2.imread(str(img_file))
                    if image is not None:
                        annotations.append(annotation)
                        images.append(image)
                        
            except Exception as e:
                print(f"   ⚠️ Fehler bei {json_file}: {e}")
        
        print(f"✅ {len(annotations)} Datensätze erfolgreich geladen")
        return annotations, images
    
    def extract_features_from_annotations(self, annotations: List[Dict]) -> pd.DataFrame:
        """Extrahiert Features aus Annotationen für ML Training"""
        print("🔧 Extrahiere Features aus Annotationen...")
        
        features_data = []
        
        for ann in annotations:
            try:
                # Text Features
                company_name = ann.get('company', '')
                company_length = len(company_name)
                company_word_count = len(company_name.split())
                
                # Numerical Features  
                total_amount = float(ann.get('total', 0))
                vat_amount = float(ann.get('vat', 0))
                product_count = len(ann.get('products', []))
                
                # Date Features
                date_str = ann.get('date', '')
                try:
                    day = int(date_str.split('.')[0]) if '.' in date_str else 15
                    month = int(date_str.split('.')[1]) if '.' in date_str else 9
                except:
                    day, month = 15, 9
                
                # Receipt Number Features
                receipt_num = str(ann.get('receipt_number', '1000'))
                receipt_num_value = int(''.join(filter(str.isdigit, receipt_num)))
                
                # Durchschnittlicher Produktpreis
                avg_product_price = 0
                if product_count > 0:
                    total_product_value = sum(float(p.get('price', 0)) for p in ann.get('products', []))
                    avg_product_price = total_product_value / product_count
                
                feature_row = {
                    # Input Features
                    'company_length': company_length,
                    'company_word_count': company_word_count,
                    'product_count': product_count,
                    'day': day,
                    'month': month,
                    'receipt_num': receipt_num_value,
                    'avg_product_price': avg_product_price,
                    'vat_rate': (vat_amount / total_amount * 100) if total_amount > 0 else 19,
                    
                    # Target Variables
                    'total_amount': total_amount,
                    'vat_amount': vat_amount,
                    'company_type': self._classify_company_type(company_name)
                }
                
                features_data.append(feature_row)
                
            except Exception as e:
                print(f"   ⚠️ Feature extraction error: {e}")
                continue
        
        df = pd.DataFrame(features_data)
        print(f"✅ Features extrahiert: {len(df)} Samples, {len(df.columns)} Features")
        return df
    
    def _classify_company_type(self, company_name: str) -> str:
        """Klassifiziert Unternehmenstyp basierend auf Namen"""
        name_lower = company_name.lower()
        
        if any(word in name_lower for word in ['bäckerei', 'brot', 'weber']):
            return 'bakery'
        elif any(word in name_lower for word in ['supermarkt', 'rewe', 'markt']):
            return 'supermarket'
        elif any(word in name_lower for word in ['apotheke', 'medizin']):
            return 'pharmacy'
        elif any(word in name_lower for word in ['elektronik', 'computer', 'tech']):
            return 'electronics'
        else:
            return 'general'
    
    def train_amount_predictor(self, df: pd.DataFrame) -> Dict:
        """Trainiert Modell zur Betrag-Vorhersage"""
        print("🤖 Trainiere Gesamtbetrag-Vorhersage-Modell...")
        
        # Features für Betrag-Vorhersage
        feature_cols = ['product_count', 'avg_product_price', 'day', 'month', 'company_length']
        X = df[feature_cols]
        y = df['total_amount']
        
        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        # Trainiere Linear Regression
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Predictions
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        
        # Metrics
        train_mae = mean_absolute_error(y_train, train_pred)
        test_mae = mean_absolute_error(y_test, test_pred)
        
        print(f"   📊 Training MAE: {train_mae:.2f} EUR")
        print(f"   📊 Test MAE: {test_mae:.2f} EUR")
        
        # Speichere Modell
        model_path = self.models_dir / 'amount_predictor.pkl'
        joblib.dump(model, model_path)
        print(f"   💾 Modell gespeichert: {model_path}")
        
        return {
            'model': model,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'feature_cols': feature_cols
        }
    
    def train_company_classifier(self, df: pd.DataFrame) -> Dict:
        """Trainiert Firmentyp-Klassifikator"""
        print("🏢 Trainiere Firmentyp-Klassifikator...")
        
        # Features für Klassifikation
        feature_cols = ['company_length', 'company_word_count', 'product_count', 'avg_product_price']
        X = df[feature_cols]
        y = df['company_type']
        
        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        # Trainiere Random Forest
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Predictions
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        
        # Metrics
        train_acc = accuracy_score(y_train, train_pred)
        test_acc = accuracy_score(y_test, test_pred)
        
        print(f"   📊 Training Accuracy: {train_acc:.3f}")
        print(f"   📊 Test Accuracy: {test_acc:.3f}")
        
        # Feature Importance
        feature_importance = dict(zip(feature_cols, model.feature_importances_))
        print("   🔍 Feature Importance:")
        for feature, importance in sorted(feature_importance.items(), key=lambda x: x[1], reverse=True):
            print(f"      {feature}: {importance:.3f}")
        
        # Speichere Modell
        model_path = self.models_dir / 'company_classifier.pkl'
        joblib.dump(model, model_path)
        print(f"   💾 Modell gespeichert: {model_path}")
        
        return {
            'model': model,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc,
            'feature_cols': feature_cols,
            'feature_importance': feature_importance
        }
    
    def create_text_vectorizer(self, annotations: List[Dict]) -> Dict:
        """Erstellt Text-Vectorizer für OCR Text"""
        print("📝 Erstelle Text-Vectorizer...")
        
        # Sammle alle Texte
        company_names = [ann.get('company', '') for ann in annotations]
        
        # TF-IDF Vectorizer
        vectorizer = TfidfVectorizer(
            max_features=100,
            ngram_range=(1, 2),
            stop_words=None  # Behalte deutsche Wörter
        )
        
        # Fit auf Firmennamen
        if company_names:
            vectorizer.fit(company_names)
            
            # Test Transformation
            test_vectors = vectorizer.transform(company_names[:5])
            print(f"   📊 Vocabulary Size: {len(vectorizer.vocabulary_)}")
            print(f"   📊 Vector Shape: {test_vectors.shape}")
            
            # Speichere Vectorizer
            vectorizer_path = self.models_dir / 'text_vectorizer.pkl'
            joblib.dump(vectorizer, vectorizer_path)
            print(f"   💾 Vectorizer gespeichert: {vectorizer_path}")
            
            return {
                'vectorizer': vectorizer,
                'vocab_size': len(vectorizer.vocabulary_),
                'sample_features': vectorizer.get_feature_names_out()[:10].tolist()
            }
        
        return {}
    
    def create_training_report(self, results: Dict):
        """Erstellt Training Report"""
        print("\n📋 Erstelle Training Report...")
        
        report = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'dataset_info': {
                'synthetic_receipts': len(results.get('annotations', [])),
                'total_samples': len(results.get('features_df', [])),
                'feature_count': len(results.get('features_df', pd.DataFrame()).columns) if 'features_df' in results else 0
            },
            'models': {
                'amount_predictor': {
                    'type': 'LinearRegression',
                    'train_mae': results.get('amount_model', {}).get('train_mae', 0),
                    'test_mae': results.get('amount_model', {}).get('test_mae', 0)
                },
                'company_classifier': {
                    'type': 'RandomForestClassifier',
                    'train_accuracy': results.get('company_model', {}).get('train_accuracy', 0),
                    'test_accuracy': results.get('company_model', {}).get('test_accuracy', 0),
                    'feature_importance': results.get('company_model', {}).get('feature_importance', {})
                },
                'text_vectorizer': {
                    'vocab_size': results.get('vectorizer', {}).get('vocab_size', 0),
                    'sample_features': results.get('vectorizer', {}).get('sample_features', [])
                }
            }
        }
        
        # Speichere Report
        report_path = self.models_dir / 'training_report.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"📄 Training Report gespeichert: {report_path}")
        return report
    
    def run_complete_training(self) -> Dict:
        """Führt komplettes ML Training durch"""
        print("=== ML Receipt Model Training ===\n")
        
        results = {}
        
        # 1. Lade Daten
        annotations, images = self.load_synthetic_data()
        if not annotations:
            print("❌ Keine Trainingsdaten verfügbar!")
            return results
        
        results['annotations'] = annotations
        results['images'] = images
        
        # 2. Extrahiere Features
        features_df = self.extract_features_from_annotations(annotations)
        if features_df.empty:
            print("❌ Feature Extraction fehlgeschlagen!")
            return results
        
        results['features_df'] = features_df
        
        # 3. Trainiere Modelle
        print("\n🚀 Starte Model Training...\n")
        
        # Amount Predictor
        amount_model = self.train_amount_predictor(features_df)
        results['amount_model'] = amount_model
        
        print()  # Leerzeile
        
        # Company Classifier  
        company_model = self.train_company_classifier(features_df)
        results['company_model'] = company_model
        
        print()  # Leerzeile
        
        # Text Vectorizer
        vectorizer = self.create_text_vectorizer(annotations)
        results['vectorizer'] = vectorizer
        
        # 4. Erstelle Report
        report = self.create_training_report(results)
        results['report'] = report
        
        return results

def main():
    trainer = ReceiptMLTrainer()
    
    print("🤖 Starte ML Training mit synthetischen Rechnungsdaten...")
    print()
    
    try:
        results = trainer.run_complete_training()
        
        if results:
            print("\n🎉 ML Training erfolgreich abgeschlossen!")
            print(f"\nErgebnisse:")
            print(f"   📊 Trainingssamples: {len(results.get('annotations', []))}")
            print(f"   🏢 Firmentyp-Klassifikator: {results.get('company_model', {}).get('test_accuracy', 0):.1%} Accuracy")
            print(f"   💰 Betrag-Vorhersage: {results.get('amount_model', {}).get('test_mae', 0):.2f} EUR MAE")
            print(f"   📝 Text-Vectorizer: {results.get('vectorizer', {}).get('vocab_size', 0)} Features")
            print(f"\n💾 Modelle gespeichert in: ./models/")
            print(f"📄 Vollständiger Report: ./models/training_report.json")
            
        else:
            print("❌ Training fehlgeschlagen - keine Ergebnisse")
        
    except Exception as e:
        print(f"❌ Training Fehler: {e}")

if __name__ == "__main__":
    main()
