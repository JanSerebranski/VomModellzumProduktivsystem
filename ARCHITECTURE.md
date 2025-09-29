# Systemarchitektur - Beleg- und Rechnungserkennung

## Projektstruktur

```
receipt-recognition-system/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI Hauptanwendung
│   ├── config.py              # Konfigurationsmanagement
│   ├── models.py              # Pydantic Datenmodelle
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py          # API Endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   └── logging.py         # Logging-Konfiguration
│   └── services/              # Business Logic Layer (wird implementiert)
│       └── __init__.py
├── tests/                     # Unit & Integration Tests
│   └── __init__.py
├── uploads/                   # Upload-Verzeichnis (wird erstellt)
├── output/                    # Ausgabe-Verzeichnis (wird erstellt)
├── batch_input/              # Batch-Verarbeitung Input (wird erstellt)
├── logs/                     # Log-Dateien (wird erstellt)
├── requirements.txt          # Python Dependencies
├── .env.example             # Umgebungsvariablen Template
├── .gitignore              # Git Ignore Regeln
├── setup.py               # Installation Setup
├── install.bat           # Windows Installation Script
├── README.md            # Projekt Dokumentation
└── ARCHITECTURE.md     # Diese Datei
```

## Architektur-Komponenten

### 1. API Layer (`app/api/`)
- **FastAPI**: Moderne, high-performance Web API
- **Automatische OpenAPI/Swagger Dokumentation**
- **Asynchrone Request Handling**

### 2. Core Layer (`app/core/`)
- **Logging**: Strukturierte Logs mit loguru
- **Configuration**: Pydantic Settings Management
- **Error Handling**: Zentrale Fehlerbehandlung

### 3. Service Layer (`app/services/`) - TODO
- **OCR Service**: Tesseract/EasyOCR Integration
- **Image Processing**: OpenCV Bildvorverarbeitung
- **Information Extraction**: Pattern Matching & ML
- **Batch Processing**: Automated Job Processing
- **File Management**: Upload/Output Handling

### 4. Data Models (`app/models.py`)
- **Pydantic Models**: Type-safe Datenstrukturen
- **API Request/Response Models**
- **Business Domain Models**
- **Validation & Serialization**

## Technologie-Stack

### Backend
- **Python 3.9+**: Hauptprogrammiersprache
- **FastAPI**: Web Framework
- **Pydantic**: Datenvalidierung
- **Uvicorn**: ASGI Server

### OCR & Bildverarbeitung
- **Tesseract**: OCR Engine
- **EasyOCR**: Alternative OCR Solution
- **OpenCV**: Computer Vision
- **Pillow**: Bildmanipulation

### Datenverarbeitung
- **pandas**: Datenanalyse
- **numpy**: Numerische Operationen

### Infrastruktur
- **loguru**: Erweiterte Logging-Funktionalität
- **python-dotenv**: Environment Management
- **APScheduler**: Task Scheduling

## Datenfluss-Architektur

```
[Client Request] 
    ↓
[FastAPI Router] 
    ↓
[Validation Layer (Pydantic)]
    ↓
[Business Logic (Services)]
    ↓
[Image Processing Pipeline]
    ├── Preprocessing
    ├── OCR Engine
    └── Information Extraction
    ↓
[Response Formatting]
    ↓
[JSON/CSV Output]
```

## API Endpoints Design

### Core Endpoints
- `GET /api/v1/` - Root Information
- `GET /api/v1/health` - System Health Check

### Processing Endpoints (TODO)
- `POST /api/v1/upload` - Single File Processing
- `POST /api/v1/batch` - Batch Processing
- `GET /api/v1/status/{job_id}` - Job Status
- `GET /api/v1/results/{job_id}` - Get Results

## Konfiguration & Environment

### Environment Variables
- **Application Settings**: Debug, Host, Port
- **OCR Configuration**: Engine, Language, Commands
- **File Processing**: Sizes, Formats, Directories
- **Batch Processing**: Schedule, Cleanup
- **Logging**: Levels, Rotation, Retention

## Installation & Setup

### Windows
```batch
# Automatische Installation
install.bat

# Manuelle Installation
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python -m app.main
```

## Nächste Schritte (Phase 2)

1. **OCR Service Implementation**
   - Tesseract Integration
   - EasyOCR Alternative
   - Image Preprocessing Pipeline

2. **Information Extraction**
   - Pattern Recognition für deutsche Rechnungen
   - Field-specific Extraction Logic
   - Confidence Scoring

3. **API Endpoints**
   - Upload Handling
   - Batch Processing
   - Job Management
   - Result Export

4. **Automatisierung**
   - Scheduler Integration
   - File System Monitoring
   - Cleanup Routines

## Qualitätssicherung

### Testing Strategy
- **Unit Tests**: Einzelne Komponenten
- **Integration Tests**: API Endpoints
- **End-to-End Tests**: Kompletter Workflow

### Monitoring
- **Health Checks**: System Status
- **Performance Metrics**: Processing Times
- **Error Tracking**: Failure Analysis
- **Audit Logs**: Processing History
