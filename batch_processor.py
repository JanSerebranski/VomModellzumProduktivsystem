"""
Batch processing service for handling multiple receipt files
"""

import asyncio
import csv
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from loguru import logger
from fastapi import UploadFile

from app.models import ProcessingJob, ProcessingStatus, ProcessingResult
from app.config import settings
from app.services.receipt_processor import receipt_processor


class BatchProcessor:
    """Service for processing multiple receipt files in batches"""
    
    def __init__(self):
        self.active_jobs: Dict[str, ProcessingJob] = {}
        self.completed_jobs: Dict[str, ProcessingJob] = {}
        self.statistics = {
            "total_jobs": 0,
            "completed_jobs": 0,
            "failed_jobs": 0,
            "total_files_processed": 0,
            "successful_files": 0,
            "failed_files": 0
        }
        
        # Ensure output directory exists
        Path(settings.output_dir).mkdir(exist_ok=True)
    
    def create_job(self, job_id: str, file_count: int) -> ProcessingJob:
        """Create a new processing job"""
        
        job = ProcessingJob(
            job_id=job_id,
            status=ProcessingStatus.PENDING,
            file_count=file_count
        )
        
        self.active_jobs[job_id] = job
        self.statistics["total_jobs"] += 1
        
        logger.info(f"Created batch job {job_id} with {file_count} files")
        return job
    
    def update_job_status(self, job_id: str, status: ProcessingStatus, error_message: str = None):
        """Update job status"""
        
        if job_id in self.active_jobs:
            job = self.active_jobs[job_id]
            job.status = status
            
            if status == ProcessingStatus.PROCESSING and not job.started_at:
                job.started_at = datetime.now()
            elif status == ProcessingStatus.COMPLETED:
                job.completed_at = datetime.now()
                self.completed_jobs[job_id] = job
                del self.active_jobs[job_id]
                self.statistics["completed_jobs"] += 1
            elif status == ProcessingStatus.FAILED:
                job.error_message = error_message
                job.completed_at = datetime.now()
                self.completed_jobs[job_id] = job
                del self.active_jobs[job_id]
                self.statistics["failed_jobs"] += 1
    
    def get_job_status(self, job_id: str) -> Optional[ProcessingJob]:
        """Get job status by ID"""
        
        if job_id in self.active_jobs:
            return self.active_jobs[job_id]
        elif job_id in self.completed_jobs:
            return self.completed_jobs[job_id]
        else:
            return None
    
    async def process_uploaded_files(
        self, 
        job_id: str, 
        files: List[UploadFile], 
        output_format: str = "csv",
        extract_all_text: bool = False
    ):
        """Process uploaded files in batch"""
        
        job = self.create_job(job_id, len(files))
        
        try:
            self.update_job_status(job_id, ProcessingStatus.PROCESSING)
            
            results = []
            
            for file in files:
                try:
                    # Read file content
                    file_content = await file.read()
                    
                    # Process the file
                    result = await receipt_processor.process_image_bytes(
                        image_bytes=file_content,
                        filename=file.filename,
                        extract_all_text=extract_all_text
                    )
                    
                    # Add to results
                    results.append(result.dict())
                    
                    # Update job progress
                    job.processed_count += 1
                    if result.success:
                        self.statistics["successful_files"] += 1
                    else:
                        job.failed_count += 1
                        self.statistics["failed_files"] += 1
                    
                    self.statistics["total_files_processed"] += 1
                    
                    logger.info(f"Processed file {file.filename} - Success: {result.success}")
                    
                except Exception as e:
                    logger.error(f"Error processing file {file.filename}: {e}")
                    
                    error_result = ProcessingResult(
                        filename=file.filename,
                        success=False,
                        error_message=str(e)
                    )
                    results.append(error_result.dict())
                    
                    job.failed_count += 1
                    job.processed_count += 1
                    self.statistics["failed_files"] += 1
                    self.statistics["total_files_processed"] += 1
            
            # Save results
            job.results = results
            await self._save_results(job_id, results, output_format)
            
            self.update_job_status(job_id, ProcessingStatus.COMPLETED)
            
            logger.info(f"Batch job {job_id} completed: {job.processed_count - job.failed_count}/{job.processed_count} successful")
            
        except Exception as e:
            logger.error(f"Batch job {job_id} failed: {e}")
            self.update_job_status(job_id, ProcessingStatus.FAILED, str(e))
    
    async def process_directory(
        self, 
        job_id: str, 
        directory_path: str, 
        output_format: str = "csv",
        extract_all_text: bool = False
    ):
        """Process all images in a directory"""
        
        directory = Path(directory_path)
        
        # Find all supported image files
        supported_extensions = {'.jpg', '.jpeg', '.png', '.pdf', '.bmp', '.tiff'}
        image_files = [
            f for f in directory.rglob('*') 
            if f.is_file() and f.suffix.lower() in supported_extensions
        ]
        
        if not image_files:
            logger.warning(f"No supported image files found in {directory_path}")
            self.update_job_status(job_id, ProcessingStatus.FAILED, "No supported image files found")
            return
        
        job = self.create_job(job_id, len(image_files))
        
        try:
            self.update_job_status(job_id, ProcessingStatus.PROCESSING)
            
            results = []
            
            for image_file in image_files:
                try:
                    # Process the file
                    result = await receipt_processor.process_image_file(
                        file_path=str(image_file),
                        extract_all_text=extract_all_text
                    )
                    
                    # Add to results
                    results.append(result.dict())
                    
                    # Update job progress
                    job.processed_count += 1
                    if result.success:
                        self.statistics["successful_files"] += 1
                    else:
                        job.failed_count += 1
                        self.statistics["failed_files"] += 1
                    
                    self.statistics["total_files_processed"] += 1
                    
                    logger.info(f"Processed file {image_file.name} - Success: {result.success}")
                    
                except Exception as e:
                    logger.error(f"Error processing file {image_file}: {e}")
                    
                    error_result = ProcessingResult(
                        filename=image_file.name,
                        success=False,
                        error_message=str(e)
                    )
                    results.append(error_result.dict())
                    
                    job.failed_count += 1
                    job.processed_count += 1
                    self.statistics["failed_files"] += 1
                    self.statistics["total_files_processed"] += 1
            
            # Save results
            job.results = results
            await self._save_results(job_id, results, output_format)
            
            self.update_job_status(job_id, ProcessingStatus.COMPLETED)
            
            logger.info(f"Directory batch job {job_id} completed: {job.processed_count - job.failed_count}/{job.processed_count} successful")
            
        except Exception as e:
            logger.error(f"Directory batch job {job_id} failed: {e}")
            self.update_job_status(job_id, ProcessingStatus.FAILED, str(e))
    
    async def _save_results(self, job_id: str, results: List[Dict], output_format: str):
        """Save batch processing results to file"""
        
        output_dir = Path(settings.output_dir)
        
        try:
            if output_format.lower() == "csv":
                await self._save_as_csv(job_id, results)
            else:  # JSON
                await self._save_as_json(job_id, results)
                
        except Exception as e:
            logger.error(f"Failed to save results for job {job_id}: {e}")
    
    async def _save_as_csv(self, job_id: str, results: List[Dict]):
        """Save results as CSV file"""
        
        output_path = Path(settings.output_dir) / f"batch_results_{job_id}.csv"
        
        # Flatten the results for CSV format
        csv_rows = []
        
        for result in results:
            row = {
                'filename': result.get('filename', ''),
                'success': result.get('success', False),
                'processing_time': result.get('processing_time', 0),
                'file_size': result.get('file_size', 0),
                'error_message': result.get('error_message', ''),
                'total_amount': '',
                'tax_amount': '',
                'date': '',
                'customer_number': '',
                'invoice_number': '',
                'total_amount_confidence': 0,
                'tax_amount_confidence': 0,
                'date_confidence': 0,
                'customer_number_confidence': 0,
                'invoice_number_confidence': 0,
                'ocr_confidence': 0
            }
            
            # Extract structured data if available
            extracted_data = result.get('extracted_data')
            if extracted_data:
                row['total_amount'] = extracted_data.get('total_amount', {}).get('value', '')
                row['tax_amount'] = extracted_data.get('tax_amount', {}).get('value', '')
                row['date'] = extracted_data.get('date', {}).get('value', '')
                row['customer_number'] = extracted_data.get('customer_number', {}).get('value', '')
                row['invoice_number'] = extracted_data.get('invoice_number', {}).get('value', '')
                
                row['total_amount_confidence'] = extracted_data.get('total_amount', {}).get('confidence', 0) or 0
                row['tax_amount_confidence'] = extracted_data.get('tax_amount', {}).get('confidence', 0) or 0
                row['date_confidence'] = extracted_data.get('date', {}).get('confidence', 0) or 0
                row['customer_number_confidence'] = extracted_data.get('customer_number', {}).get('confidence', 0) or 0
                row['invoice_number_confidence'] = extracted_data.get('invoice_number', {}).get('confidence', 0) or 0
                row['ocr_confidence'] = extracted_data.get('ocr_confidence', 0) or 0
            
            csv_rows.append(row)
        
        # Write CSV file
        if csv_rows:
            df = pd.DataFrame(csv_rows)
            df.to_csv(output_path, index=False, encoding='utf-8')
            logger.info(f"Saved CSV results to {output_path}")
        else:
            logger.warning(f"No results to save for job {job_id}")
    
    async def _save_as_json(self, job_id: str, results: List[Dict]):
        """Save results as JSON file"""
        
        output_path = Path(settings.output_dir) / f"batch_results_{job_id}.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"Saved JSON results to {output_path}")
    
    def get_results_file_path(self, job_id: str) -> Optional[Path]:
        """Get the path to the results file for a job"""
        
        output_dir = Path(settings.output_dir)
        
        # Check for CSV first
        csv_path = output_dir / f"batch_results_{job_id}.csv"
        if csv_path.exists():
            return csv_path
        
        # Check for JSON
        json_path = output_dir / f"batch_results_{job_id}.json"
        if json_path.exists():
            return json_path
        
        return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get batch processing statistics"""
        
        return {
            **self.statistics,
            "active_jobs": len(self.active_jobs),
            "jobs_success_rate": (
                self.statistics["completed_jobs"] / self.statistics["total_jobs"]
                if self.statistics["total_jobs"] > 0 else 0
            ),
            "files_success_rate": (
                self.statistics["successful_files"] / self.statistics["total_files_processed"]
                if self.statistics["total_files_processed"] > 0 else 0
            )
        }
    
    def reset_statistics(self):
        """Reset all statistics"""
        
        self.statistics = {
            "total_jobs": 0,
            "completed_jobs": 0,
            "failed_jobs": 0,
            "total_files_processed": 0,
            "successful_files": 0,
            "failed_files": 0
        }
        logger.info("Batch processing statistics reset")
    
    def cleanup_old_jobs(self, max_age_days: int = 7):
        """Clean up old completed jobs and result files"""
        
        cutoff_date = datetime.now() - pd.Timedelta(days=max_age_days)
        
        # Clean up completed jobs
        jobs_to_remove = []
        for job_id, job in self.completed_jobs.items():
            if job.completed_at and job.completed_at < cutoff_date:
                jobs_to_remove.append(job_id)
        
        for job_id in jobs_to_remove:
            del self.completed_jobs[job_id]
            
            # Remove result files
            results_file = self.get_results_file_path(job_id)
            if results_file and results_file.exists():
                results_file.unlink()
                logger.info(f"Cleaned up old job {job_id} and its results file")
        
        if jobs_to_remove:
            logger.info(f"Cleaned up {len(jobs_to_remove)} old completed jobs")


# Global batch processor instance
batch_processor = BatchProcessor()
