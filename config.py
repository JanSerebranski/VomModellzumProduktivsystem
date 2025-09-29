"""
Configuration management for the Receipt Recognition System
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import field_validator
from typing import List, Union


class Settings(BaseSettings):
    """Application settings"""
    
    # Application Configuration
    app_name: str = "Beleg-Rechnungserkennung API"
    app_version: str = "1.0.0"
    debug: bool = False
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    
    # OCR Configuration
    ocr_engine: str = "easyocr"  # tesseract or easyocr
    ocr_language: str = "deu+eng"  # German + English
    tesseract_cmd: str = "tesseract"
    
    # File Processing
    max_file_size_mb: int = 10
    allowed_extensions: List[str] = ["jpg", "jpeg", "png", "pdf"]
    upload_dir: str = "./uploads"
    output_dir: str = "./output"
    batch_dir: str = "./batch_input"
    
    # Batch Processing
    batch_schedule_hour: int = 2  # 2 AM
    batch_schedule_minute: int = 0
    auto_cleanup_days: int = 30
    
    # Logging
    log_level: str = "INFO"
    log_file: str = "./logs/app.log"
    log_rotation: str = "1 week"
    log_retention: str = "4 weeks"
    
    @field_validator('allowed_extensions', mode='before')
    @classmethod
    def parse_extensions(cls, v):
        if isinstance(v, str):
            return [ext.strip() for ext in v.split(',')]
        return v
    
    model_config = {
        "env_file": ".env",
        "case_sensitive": False
    }


def create_directories():
    """Create necessary directories if they don't exist"""
    settings = get_settings()
    
    directories = [
        settings.upload_dir,
        settings.output_dir,
        settings.batch_dir,
        "logs",
        "tests/test_data"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Get application settings"""
    return Settings()


# Global settings instance
settings = get_settings()
