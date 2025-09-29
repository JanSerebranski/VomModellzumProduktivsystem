"""
API routes for the Receipt Recognition System
"""

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from typing import Optional, List
import os
from pathlib import Path
import uuid
from datetime import datetime
from loguru import logger

from app.models import HealthStatus, APIResponse, ProcessingResult, ProcessingJob, ProcessingStatus
from app.config import settings
from app.services.receipt_processor import receipt_processor
from app.services.batch_processor import batch_processor
from app.services.scheduler_service import scheduler_service

router = APIRouter()


@router.get("/health", response_model=HealthStatus)
async def health_check():
    """Health check endpoint"""
    try:
        # Test OCR availability
        tesseract_available = False
        easyocr_available = False
        
        try:
            import pytesseract
            # Simple test to see if tesseract is available
            pytesseract.get_tesseract_version()
            tesseract_available = True
        except:
            pass
        
        try:
            import easyocr
            easyocr_available = True
        except:
            pass
        
        return HealthStatus(
            status="healthy",
            version=settings.app_version,
            ocr_engine=settings.ocr_engine,
            tesseract_available=tesseract_available,
            easyocr_available=easyocr_available
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@router.get("/", response_model=APIResponse)
async def root():
    """Root endpoint"""
    return APIResponse(
        success=True,
        message=f"Welcome to {settings.app_name} v{settings.app_version}",
        data={
            "endpoints": [
                "/health - Health check",
                "/upload - Upload single file",
                "/batch - Process batch files",
                "/status/{job_id} - Check job status",
                "/results/{job_id} - Get job results",
                "/stats - Processing statistics"
            ]
        }
    )


@router.post("/upload", response_model=APIResponse)
async def upload_receipt(
    file: UploadFile = File(...),
    extract_all_text: bool = Form(False),
    enhance_contrast: bool = Form(True),
    remove_noise: bool = Form(True),
    deskew: bool = Form(True),
    sharpen: bool = Form(False),
    binarize: bool = Form(False)
):
    """Upload and process a single receipt image"""
    
    # Validate file type
    if not file.content_type or not file.content_type.startswith(('image/', 'application/pdf')):
        raise HTTPException(
            status_code=400, 
            detail=f"Invalid file type. Supported types: images and PDF. Got: {file.content_type}"
        )
    
    # Check file size
    if file.size and file.size > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {settings.max_file_size_mb}MB"
        )
    
    try:
        # Read file content
        file_content = await file.read()
        
        # Process the image
        preprocessing_options = {
            'enhance_contrast': enhance_contrast,
            'remove_noise': remove_noise,
            'deskew': deskew,
            'sharpen': sharpen,
            'binarize': binarize
        }
        
        result = await receipt_processor.process_image_bytes(
            image_bytes=file_content,
            filename=file.filename,
            extract_all_text=extract_all_text,
            preprocessing_options=preprocessing_options
        )
        
        if result.success:
            return APIResponse(
                success=True,
                message=f"Successfully processed {file.filename}",
                data=result.dict()
            )
        else:
            return APIResponse(
                success=False,
                message=f"Processing failed: {result.error_message}",
                data=result.dict()
            )
            
    except Exception as e:
        logger.error(f"Upload processing error: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


@router.post("/batch", response_model=APIResponse)
async def start_batch_processing(
    background_tasks: BackgroundTasks,
    source_path: Optional[str] = Form(None),
    output_format: str = Form("csv"),
    extract_all_text: bool = Form(False),
    files: Optional[List[UploadFile]] = File(None)
):
    """Start batch processing of multiple files"""
    
    try:
        job_id = str(uuid.uuid4())
        
        if files:
            # Process uploaded files
            logger.info(f"Starting batch job {job_id} for {len(files)} uploaded files")
            
            # Start background task
            background_tasks.add_task(
                batch_processor.process_uploaded_files,
                job_id, files, output_format, extract_all_text
            )
            
        elif source_path:
            # Process files from directory
            source_dir = Path(source_path)
            if not source_dir.exists() or not source_dir.is_dir():
                raise HTTPException(status_code=400, detail=f"Source directory not found: {source_path}")
            
            logger.info(f"Starting batch job {job_id} for directory: {source_path}")
            
            # Start background task
            background_tasks.add_task(
                batch_processor.process_directory,
                job_id, source_path, output_format, extract_all_text
            )
        else:
            raise HTTPException(
                status_code=400, 
                detail="Either 'files' or 'source_path' must be provided"
            )
        
        return APIResponse(
            success=True,
            message=f"Batch processing started",
            data={
                "job_id": job_id,
                "status": "pending",
                "message": "Batch job has been queued for processing"
            }
        )
        
    except Exception as e:
        logger.error(f"Batch processing error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to start batch processing: {str(e)}")


@router.get("/status/{job_id}", response_model=APIResponse)
async def get_job_status(job_id: str):
    """Get the status of a batch processing job"""
    
    job = batch_processor.get_job_status(job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    
    return APIResponse(
        success=True,
        message="Job status retrieved",
        data=job.dict()
    )


@router.get("/results/{job_id}")
async def get_job_results(job_id: str):
    """Get the results of a completed batch processing job"""
    
    job = batch_processor.get_job_status(job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    
    if job.status != ProcessingStatus.COMPLETED:
        raise HTTPException(
            status_code=400, 
            detail=f"Job not completed yet. Current status: {job.status}"
        )
    
    # Check if results file exists
    results_file = batch_processor.get_results_file_path(job_id)
    
    if results_file and results_file.exists():
        return FileResponse(
            path=str(results_file),
            filename=f"batch_results_{job_id}.csv",
            media_type='text/csv'
        )
    else:
        return APIResponse(
            success=True,
            message="Results retrieved (JSON format)",
            data={
                "job_id": job_id,
                "results": job.results
            }
        )


@router.get("/stats", response_model=APIResponse)
async def get_processing_statistics():
    """Get current processing statistics"""
    
    stats = receipt_processor.get_processing_stats()
    batch_stats = batch_processor.get_statistics()
    
    return APIResponse(
        success=True,
        message="Processing statistics retrieved",
        data={
            "single_processing": stats,
            "batch_processing": batch_stats,
            "combined": {
                "total_processed": stats["total_processed"] + batch_stats.get("total_files_processed", 0),
                "overall_success_rate": (
                    (stats["successful"] + batch_stats.get("successful_files", 0)) /
                    (stats["total_processed"] + batch_stats.get("total_files_processed", 0))
                    if (stats["total_processed"] + batch_stats.get("total_files_processed", 0)) > 0 else 0
                )
            }
        }
    )


@router.delete("/stats", response_model=APIResponse)
async def reset_statistics():
    """Reset all processing statistics"""
    
    receipt_processor.reset_stats()
    batch_processor.reset_statistics()
    
    return APIResponse(
        success=True,
        message="All processing statistics have been reset"
    )


@router.get("/scheduler/status", response_model=APIResponse)
async def get_scheduler_status():
    """Get scheduler service status and scheduled jobs"""
    
    status = scheduler_service.get_status()
    
    return APIResponse(
        success=True,
        message="Scheduler status retrieved",
        data=status
    )


@router.post("/scheduler/test", response_model=APIResponse)
async def create_test_files():
    """Create test files for scheduler demonstration"""
    
    try:
        test_files = await scheduler_service.create_test_files()
        
        if test_files:
            return APIResponse(
                success=True,
                message="Test files created successfully",
                data={
                    "test_files": test_files["files"],
                    "directory": test_files["directory"]
                }
            )
        else:
            return APIResponse(
                success=False,
                message="Failed to create test files"
            )
            
    except Exception as e:
        logger.error(f"Test file creation error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to create test files: {str(e)}")


@router.post("/scheduler/trigger", response_model=APIResponse)
async def trigger_manual_batch():
    """Manually trigger batch processing (for testing purposes)"""
    
    try:
        # Generate job ID for manual trigger
        job_id = f"manual_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Check if batch directory has files
        batch_dir = Path(settings.batch_dir)
        if not batch_dir.exists():
            return APIResponse(
                success=False,
                message=f"Batch directory does not exist: {batch_dir}"
            )
        
        # Find supported files
        supported_extensions = {'.jpg', '.jpeg', '.png', '.pdf', '.bmp', '.tiff'}
        image_files = [
            f for f in batch_dir.rglob('*') 
            if f.is_file() and f.suffix.lower() in supported_extensions
        ]
        
        if not image_files:
            return APIResponse(
                success=False,
                message="No supported image files found in batch directory"
            )
        
        # Start manual batch processing
        background_tasks = BackgroundTasks()
        background_tasks.add_task(
            batch_processor.process_directory,
            job_id, str(batch_dir), "csv", False
        )
        
        return APIResponse(
            success=True,
            message=f"Manual batch processing triggered with {len(image_files)} files",
            data={
                "job_id": job_id,
                "files_found": len(image_files),
                "batch_directory": str(batch_dir)
            }
        )
        
    except Exception as e:
        logger.error(f"Manual batch trigger error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to trigger batch processing: {str(e)}")
