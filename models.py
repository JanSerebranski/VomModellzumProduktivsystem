"""
Data models for the Receipt Recognition System
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class ProcessingStatus(str, Enum):
    """Status of document processing"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ExtractedField(BaseModel):
    """Individual extracted field with confidence"""
    value: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0, le=1)
    position: Optional[Dict[str, int]] = None  # x, y, width, height


class ReceiptData(BaseModel):
    """Extracted receipt/invoice data"""
    total_amount: ExtractedField = Field(default_factory=ExtractedField)
    tax_amount: ExtractedField = Field(default_factory=ExtractedField)
    date: ExtractedField = Field(default_factory=ExtractedField)
    customer_number: ExtractedField = Field(default_factory=ExtractedField)
    invoice_number: ExtractedField = Field(default_factory=ExtractedField)
    
    # Additional metadata
    raw_text: Optional[str] = None
    processing_time: Optional[float] = None
    ocr_confidence: Optional[float] = None


class ProcessingJob(BaseModel):
    """Processing job for batch operations"""
    job_id: str
    status: ProcessingStatus = ProcessingStatus.PENDING
    created_at: datetime = Field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    file_count: int = 0
    processed_count: int = 0
    failed_count: int = 0
    results: List[Dict[str, Any]] = Field(default_factory=list)
    error_message: Optional[str] = None


class UploadRequest(BaseModel):
    """Single file upload request"""
    filename: str
    extract_all_text: bool = Field(default=False)


class BatchRequest(BaseModel):
    """Batch processing request"""
    source_path: Optional[str] = None
    output_format: str = Field(default="csv", pattern="^(json|csv)$")
    extract_all_text: bool = Field(default=False)


class HealthStatus(BaseModel):
    """API health status"""
    status: str
    timestamp: datetime = Field(default_factory=datetime.now)
    version: str
    ocr_engine: str
    tesseract_available: bool = False
    easyocr_available: bool = False


class APIResponse(BaseModel):
    """Standard API response wrapper"""
    success: bool
    message: str
    data: Optional[Any] = None
    timestamp: datetime = Field(default_factory=datetime.now)


class ProcessingResult(BaseModel):
    """Complete processing result for a single document"""
    filename: str
    success: bool
    extracted_data: Optional[ReceiptData] = None
    error_message: Optional[str] = None
    processing_time: Optional[float] = None
    file_size: Optional[int] = None
