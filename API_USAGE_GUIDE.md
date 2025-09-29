# API-Nutzungsanleitung

## 🚀 Anwendung starten

```bash
python -m app.main
```

Die Anwendung läuft dann auf: **http://localhost:8000**

## 📖 Dokumentation aufrufen

**Interactive API Documentation (Swagger UI):**
```
http://localhost:8000/docs
```

**Alternative Documentation (ReDoc):**
```
http://localhost:8000/redoc
```

## 🧪 OCR testen

### 1. Mit der Web-Dokumentation (empfohlen)

1. Öffnen Sie: `http://localhost:8000/docs`
2. Klicken Sie auf `POST /api/v1/process`
3. Klicken Sie auf "Try it out"
4. Laden Sie Ihr Rechnungsbild hoch
5. Klicken Sie auf "Execute"

### 2. Mit curl (Kommandozeile)

```bash
# Rechnungsbild hochladen und verarbeiten
curl -X POST "http://localhost:8000/api/v1/process" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@test_receipt.png" \
     -F "extract_all_text=true"
```

### 3. Mit Python (requests)

```python
import requests

# Bild hochladen
url = "http://localhost:8000/api/v1/process"
files = {"file": open("test_receipt.png", "rb")}
data = {"extract_all_text": True}

response = requests.post(url, files=files, data=data)
print(response.json())
```

## 📊 System-Status prüfen

### Health Check
```
GET http://localhost:8000/api/v1/health
```

### Verarbeitungsstatistiken
```
GET http://localhost:8000/api/v1/stats
```

### OCR-Engine Status
```
GET http://localhost:8000/api/v1/ocr-status
```

## 🎯 Testen der OCR-Verbesserungen

### Typische API-Antwort (Erfolg):
```json
{
  "success": true,
  "message": "Image processed successfully",
  "data": {
    "filename": "test_receipt.png",
    "success": true,
    "extracted_data": {
      "total_amount": 25.99,
      "merchant_name": "REWE",
      "date": "2023-10-15",
      "items": [...],
      "raw_text": "Vollständiger extrahierter Text..."
    },
    "processing_time": 2.34,
    "file_size": 156834
  },
  "timestamp": "2023-10-15T10:30:00"
}
```

### Bei OCR-Problemen (mit neuer Diagnose):
```json
{
  "success": false,
  "message": "Processing failed: No text could be extracted from image. Image: 640x480, 3 channels | Quality score: 0.23 | Image quality is very low | Recommendations: try a higher resolution image, use a larger image",
  "data": {
    "filename": "test_receipt.png",
    "success": false,
    "extracted_data": null,
    "error_message": "No text could be extracted from image. Image: 640x480, 3 channels | Quality score: 0.23 | Image quality is very low | Recommendations: try a higher resolution image, use a larger image",
    "processing_time": 3.2,
    "file_size": 13108
  }
}
```

## 🔧 Debug-Modus aktivieren

1. **Logging-Level ändern:**
   - In `.env` datei: `LOG_LEVEL=DEBUG`
   - Oder in `app/config.py`: `log_level: str = "DEBUG"`

2. **Debug-Bilder anzeigen:**
   - Nach der Verarbeitung finden Sie Debug-Bilder im `debug/` Ordner
   - Diese zeigen die verschiedenen Preprocessing-Schritte

3. **Logs verfolgen:**
```bash
# In einem separaten Terminal
tail -f logs/app.log
```

## 🎨 Frontend-Interface

Falls Sie ein Frontend haben, können Sie die Anwendung über die Web-Oberfläche verwenden.
Andernfalls ist die Swagger-Dokumentation unter `http://localhost:8000/docs` die beste Option für Tests.

## 📝 Problembehandlung

### "Connection refused" Fehler
- Stellen Sie sicher, dass die Anwendung läuft: `python -m app.main`
- Prüfen Sie die Ausgabe im Terminal auf Fehler

### "No OCR engines available"
- Installieren Sie Tesseract: https://github.com/UB-Mannheim/tesseract/wiki
- Oder installieren Sie EasyOCR: `pip install easyocr`

### Schlechte OCR-Ergebnisse
- Verwenden Sie höhere Auflösungen (min. 800x600)
- Stellen Sie sicher, dass der Text klar lesbar ist
- Aktivieren Sie den Debug-Modus für detaillierte Diagnose
