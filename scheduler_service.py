"""
Scheduler service for automated receipt processing
Handles scheduled batch processing and system maintenance
"""

import asyncio
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from loguru import logger

from app.config import settings
from app.services.batch_processor import batch_processor
from app.services.test_data_generator import test_data_generator


class FileChangeHandler(FileSystemEventHandler):
    """Handler for file system events in monitored directories"""
    
    def __init__(self, scheduler_service):
        super().__init__()
        self.scheduler_service = scheduler_service
        self.pending_files = set()
        self.last_check = time.time()
    
    def on_created(self, event):
        """Handle file creation events"""
        if not event.is_directory:
            file_path = Path(event.src_path)
            
            # Check if file has supported extension
            supported_extensions = {'.jpg', '.jpeg', '.png', '.pdf', '.bmp', '.tiff'}
            if file_path.suffix.lower() in supported_extensions:
                logger.info(f"New file detected: {file_path}")
                self.pending_files.add(file_path)
                
                # Schedule processing check after a short delay (in case more files arrive)
                self.scheduler_service.schedule_pending_files_check()
    
    def get_pending_files(self) -> List[Path]:
        """Get and clear pending files"""
        files = list(self.pending_files)
        self.pending_files.clear()
        return files


class SchedulerService:
    """Service for automated scheduling and monitoring"""
    
    def __init__(self):
        self.scheduler = AsyncIOScheduler()
        self.file_observer = Observer()
        self.file_handler = FileChangeHandler(self)
        self.is_monitoring = False
        self.monitoring_directories = set()
        
        # Statistics
        self.stats = {
            "scheduled_jobs_executed": 0,
            "files_processed_automatically": 0,
            "last_scheduled_run": None,
            "last_file_monitoring_activity": None
        }
    
    async def start(self):
        """Start the scheduler service"""
        try:
            self.scheduler.start()
            logger.info("Scheduler service started")
            
            # Schedule the main batch processing job
            await self._schedule_main_batch_job()
            
            # Schedule cleanup jobs
            await self._schedule_cleanup_jobs()
            
            # Start file monitoring if configured
            await self._start_file_monitoring()
            
        except Exception as e:
            logger.error(f"Failed to start scheduler service: {e}")
    
    async def stop(self):
        """Stop the scheduler service"""
        try:
            self.scheduler.shutdown()
            if self.is_monitoring:
                self.file_observer.stop()
                self.file_observer.join()
            logger.info("Scheduler service stopped")
        except Exception as e:
            logger.error(f"Error stopping scheduler service: {e}")
    
    async def _schedule_main_batch_job(self):
        """Schedule the main nightly batch processing job"""
        
        # Schedule for the configured time (default: 2:00 AM)
        trigger = CronTrigger(
            hour=settings.batch_schedule_hour,
            minute=settings.batch_schedule_minute
        )
        
        self.scheduler.add_job(
            func=self._execute_scheduled_batch_processing,
            trigger=trigger,
            id='main_batch_job',
            name='Nightly Batch Processing',
            max_instances=1,
            coalesce=True
        )
        
        logger.info(f"Scheduled nightly batch processing at {settings.batch_schedule_hour:02d}:{settings.batch_schedule_minute:02d}")
    
    async def _schedule_cleanup_jobs(self):
        """Schedule system cleanup jobs"""
        
        # Daily cleanup at 3:00 AM (after batch processing)
        self.scheduler.add_job(
            func=self._execute_cleanup,
            trigger=CronTrigger(hour=3, minute=0),
            id='daily_cleanup',
            name='Daily System Cleanup',
            max_instances=1
        )
        
        # Weekly statistics reset (Sunday at midnight)
        self.scheduler.add_job(
            func=self._reset_weekly_stats,
            trigger=CronTrigger(day_of_week=0, hour=0, minute=0),
            id='weekly_stats_reset',
            name='Weekly Statistics Reset',
            max_instances=1
        )
        
        logger.info("Scheduled cleanup and maintenance jobs")
    
    async def _start_file_monitoring(self):
        """Start monitoring directories for new files"""
        
        # Monitor the batch input directory
        batch_dir = Path(settings.batch_dir)
        if batch_dir.exists():
            self._add_monitoring_directory(batch_dir)
        
        # Start the observer if we have directories to monitor
        if self.monitoring_directories:
            self.file_observer.start()
            self.is_monitoring = True
            logger.info(f"Started file monitoring for {len(self.monitoring_directories)} directories")
    
    def _add_monitoring_directory(self, directory: Path):
        """Add a directory to the monitoring list"""
        
        if directory.exists() and directory.is_dir():
            self.file_observer.schedule(
                self.file_handler,
                str(directory),
                recursive=True
            )
            self.monitoring_directories.add(directory)
            logger.info(f"Added directory to monitoring: {directory}")
    
    def schedule_pending_files_check(self):
        """Schedule a check for pending files (with debouncing)"""
        
        # Remove existing pending job if it exists
        try:
            self.scheduler.remove_job('process_pending_files')
        except:
            pass
        
        # Schedule new job with a delay
        self.scheduler.add_job(
            func=self._process_pending_files,
            trigger=IntervalTrigger(seconds=10),  # Wait 10 seconds for more files
            id='process_pending_files',
            name='Process Pending Files',
            max_instances=1
        )
    
    async def _execute_scheduled_batch_processing(self):
        """Execute the scheduled batch processing job"""
        
        logger.info("Starting scheduled batch processing")
        
        try:
            # Check if batch directory exists and has files
            batch_dir = Path(settings.batch_dir)
            
            if not batch_dir.exists():
                logger.info(f"Batch directory does not exist, creating: {batch_dir}")
                batch_dir.mkdir(parents=True, exist_ok=True)
                return
            
            # Find image files to process
            supported_extensions = {'.jpg', '.jpeg', '.png', '.pdf', '.bmp', '.tiff'}
            image_files = [
                f for f in batch_dir.rglob('*') 
                if f.is_file() and f.suffix.lower() in supported_extensions
            ]
            
            if not image_files:
                logger.info("No files found for scheduled batch processing")
                return
            
            # Generate job ID and start processing
            job_id = f"scheduled_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            logger.info(f"Starting scheduled batch job {job_id} with {len(image_files)} files")
            
            await batch_processor.process_directory(
                job_id=job_id,
                directory_path=str(batch_dir),
                output_format="csv",
                extract_all_text=False
            )
            
            # Update statistics
            self.stats["scheduled_jobs_executed"] += 1
            self.stats["files_processed_automatically"] += len(image_files)
            self.stats["last_scheduled_run"] = datetime.now()
            
            logger.info(f"Scheduled batch processing completed: {job_id}")
            
        except Exception as e:
            logger.error(f"Scheduled batch processing failed: {e}")
    
    async def _process_pending_files(self):
        """Process files that were detected by file monitoring"""
        
        pending_files = self.file_handler.get_pending_files()
        
        if not pending_files:
            return
        
        logger.info(f"Processing {len(pending_files)} files from file monitoring")
        
        try:
            # Generate job ID
            job_id = f"monitoring_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            # Create a temporary directory with the files
            temp_dir = Path(settings.batch_dir) / "monitoring"
            temp_dir.mkdir(exist_ok=True)
            
            # Process the directory containing the files
            await batch_processor.process_directory(
                job_id=job_id,
                directory_path=str(pending_files[0].parent),
                output_format="csv",
                extract_all_text=False
            )
            
            # Update statistics
            self.stats["files_processed_automatically"] += len(pending_files)
            self.stats["last_file_monitoring_activity"] = datetime.now()
            
            logger.info(f"File monitoring batch processing completed: {job_id}")
            
        except Exception as e:
            logger.error(f"File monitoring processing failed: {e}")
    
    async def _execute_cleanup(self):
        """Execute system cleanup tasks"""
        
        logger.info("Starting scheduled system cleanup")
        
        try:
            # Clean up old batch processing jobs
            batch_processor.cleanup_old_jobs(max_age_days=settings.auto_cleanup_days)
            
            # Clean up old log files (if needed)
            await self._cleanup_old_logs()
            
            # Clean up processed files from batch directory
            await self._cleanup_processed_files()
            
            logger.info("Scheduled system cleanup completed")
            
        except Exception as e:
            logger.error(f"System cleanup failed: {e}")
    
    async def _cleanup_old_logs(self):
        """Clean up old log files"""
        
        logs_dir = Path("logs")
        if not logs_dir.exists():
            return
        
        # Remove log files older than 30 days
        cutoff_date = datetime.now() - timedelta(days=30)
        
        for log_file in logs_dir.glob("*.log*"):
            try:
                if log_file.stat().st_mtime < cutoff_date.timestamp():
                    log_file.unlink()
                    logger.debug(f"Removed old log file: {log_file}")
            except Exception as e:
                logger.warning(f"Could not remove log file {log_file}: {e}")
    
    async def _cleanup_processed_files(self):
        """Clean up successfully processed files from batch directory"""
        
        batch_dir = Path(settings.batch_dir)
        if not batch_dir.exists():
            return
        
        # Create a processed subdirectory
        processed_dir = batch_dir / "processed"
        processed_dir.mkdir(exist_ok=True)
        
        # Move files that are older than 1 day to processed directory
        cutoff_time = time.time() - (24 * 60 * 60)  # 24 hours ago
        
        supported_extensions = {'.jpg', '.jpeg', '.png', '.pdf', '.bmp', '.tiff'}
        
        for file_path in batch_dir.iterdir():
            if (file_path.is_file() and 
                file_path.suffix.lower() in supported_extensions and
                file_path.stat().st_mtime < cutoff_time):
                
                try:
                    # Move to processed directory
                    new_path = processed_dir / file_path.name
                    file_path.rename(new_path)
                    logger.debug(f"Moved processed file: {file_path.name}")
                except Exception as e:
                    logger.warning(f"Could not move file {file_path}: {e}")
    
    async def _reset_weekly_stats(self):
        """Reset weekly statistics"""
        
        logger.info("Resetting weekly statistics")
        
        # Reset batch processor statistics
        batch_processor.reset_statistics()
        
        # Reset scheduler statistics
        self.stats = {
            "scheduled_jobs_executed": 0,
            "files_processed_automatically": 0,
            "last_scheduled_run": self.stats.get("last_scheduled_run"),
            "last_file_monitoring_activity": self.stats.get("last_file_monitoring_activity")
        }
    
    def get_status(self) -> Dict:
        """Get scheduler service status"""
        
        return {
            "scheduler_running": self.scheduler.running,
            "file_monitoring_active": self.is_monitoring,
            "monitored_directories": [str(d) for d in self.monitoring_directories],
            "scheduled_jobs": [
                {
                    "id": job.id,
                    "name": job.name,
                    "next_run": job.next_run_time.isoformat() if job.next_run_time else None
                }
                for job in self.scheduler.get_jobs()
            ],
            "statistics": self.stats
        }
    
    async def create_test_files(self):
        """Create test files for demonstration purposes"""
        
        logger.info("Creating test files for batch processing demonstration")
        
        try:
            # Create test data
            test_files = test_data_generator.create_sample_data_for_testing()
            
            # Move some files to batch directory for scheduling demonstration
            batch_dir = Path(settings.batch_dir)
            batch_dir.mkdir(exist_ok=True)
            
            logger.info(f"Created test files for scheduler demonstration")
            return test_files
            
        except Exception as e:
            logger.error(f"Failed to create test files: {e}")
            return None


# Global scheduler service instance
scheduler_service = SchedulerService()
