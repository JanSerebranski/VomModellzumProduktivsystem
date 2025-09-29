"""
Integration tests for the Receipt Recognition API
"""

import pytest
import asyncio
from httpx import AsyncClient
from fastapi.testclient import TestClient
from pathlib import Path
import json
import io
from PIL import Image
import time

from app.main import app
from app.services.test_data_generator import test_data_generator


class TestAPI:
    """Test cases for the API endpoints"""
    
    @pytest.fixture
    def client(self):
        """Create test client"""
        return TestClient(app)
    
    @pytest.fixture
    async def async_client(self):
        """Create async test client"""
        async with AsyncClient(app=app, base_url="http://test") as ac:
            yield ac
    
    def test_root_endpoint(self, client):
        """Test root endpoint"""
        response = client.get("/api/v1/")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["success"] is True
        assert "Beleg-Rechnungserkennung API" in data["message"]
        assert "endpoints" in data["data"]
    
    def test_health_endpoint(self, client):
        """Test health check endpoint"""
        response = client.get("/api/v1/health")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["status"] == "healthy"
        assert data["version"] == "1.0.0"
        assert data["ocr_engine"] in ["tesseract", "easyocr"]
        assert isinstance(data["tesseract_available"], bool)
        assert isinstance(data["easyocr_available"], bool)
    
    def test_stats_endpoint(self, client):
        """Test statistics endpoint"""
        response = client.get("/api/v1/stats")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["success"] is True
        assert "single_processing" in data["data"]
        assert "batch_processing" in data["data"]
        assert "combined" in data["data"]
        
        # Check required stats fields
        single_stats = data["data"]["single_processing"]
        assert "total_processed" in single_stats
        assert "successful" in single_stats
        assert "failed" in single_stats
        assert "success_rate" in single_stats
    
    def test_reset_stats_endpoint(self, client):
        """Test statistics reset endpoint"""
        response = client.delete("/api/v1/stats")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["success"] is True
        assert "reset" in data["message"].lower()
    
    def test_scheduler_status_endpoint(self, client):
        """Test scheduler status endpoint"""
        response = client.get("/api/v1/scheduler/status")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["success"] is True
        scheduler_data = data["data"]
        
        assert "scheduler_running" in scheduler_data
        assert "file_monitoring_active" in scheduler_data
        assert "scheduled_jobs" in scheduler_data
        assert "statistics" in scheduler_data
    
    def create_test_image(self, text="Test Receipt", width=400, height=300):
        """Create a test image with text"""
        img = Image.new('RGB', (width, height), color='white')
        
        # Convert to bytes
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG', quality=95)
        img_bytes.seek(0)
        
        return img_bytes
    
    def test_upload_endpoint_invalid_file_type(self, client):
        """Test upload with invalid file type"""
        
        # Create a text file (invalid)
        test_file = ("test.txt", "This is a text file", "text/plain")
        
        response = client.post(
            "/api/v1/upload",
            files={"file": test_file}
        )
        
        assert response.status_code == 400
        assert "Invalid file type" in response.json()["detail"]
    
    def test_upload_endpoint_valid_image(self, client):
        """Test upload with valid image"""
        
        # Create test image
        img_bytes = self.create_test_image("REWE Markt\nSumme: 12,34 €")
        
        response = client.post(
            "/api/v1/upload",
            files={"file": ("test_receipt.jpg", img_bytes, "image/jpeg")},
            data={
                "extract_all_text": False,
                "enhance_contrast": True,
                "deskew": True
            }
        )
        
        # Should succeed even if OCR fails (no actual text in test image)
        assert response.status_code == 200
        data = response.json()
        
        assert "data" in data
        result = data["data"]
        assert "filename" in result
        assert "processing_time" in result
        assert result["filename"] == "test_receipt.jpg"
    
    def test_batch_endpoint_no_input(self, client):
        """Test batch processing without files or source path"""
        
        response = client.post("/api/v1/batch")
        
        assert response.status_code == 400
        assert "Either 'files' or 'source_path' must be provided" in response.json()["detail"]
    
    def test_batch_endpoint_invalid_source_path(self, client):
        """Test batch processing with invalid source path"""
        
        response = client.post(
            "/api/v1/batch",
            data={"source_path": "/nonexistent/path"}
        )
        
        assert response.status_code == 400
        assert "Source directory not found" in response.json()["detail"]
    
    def test_batch_endpoint_with_files(self, client):
        """Test batch processing with uploaded files"""
        
        # Create test images
        img1 = self.create_test_image("Receipt 1\nTotal: 15,50 €")
        img2 = self.create_test_image("Receipt 2\nTotal: 23,75 €")
        
        files = [
            ("files", ("receipt1.jpg", img1, "image/jpeg")),
            ("files", ("receipt2.jpg", img2, "image/jpeg"))
        ]
        
        response = client.post(
            "/api/v1/batch",
            files=files,
            data={"output_format": "csv"}
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["success"] is True
        assert "job_id" in data["data"]
        assert "status" in data["data"]
        
        job_id = data["data"]["job_id"]
        
        # Wait a bit for processing
        time.sleep(2)
        
        # Check job status
        status_response = client.get(f"/api/v1/status/{job_id}")
        assert status_response.status_code == 200
        
        status_data = status_response.json()["data"]
        assert status_data["job_id"] == job_id
        assert status_data["file_count"] == 2
    
    def test_job_status_not_found(self, client):
        """Test job status for non-existent job"""
        
        response = client.get("/api/v1/status/nonexistent-job-id")
        
        assert response.status_code == 404
        assert "Job not found" in response.json()["detail"]
    
    def test_job_results_not_found(self, client):
        """Test job results for non-existent job"""
        
        response = client.get("/api/v1/results/nonexistent-job-id")
        
        assert response.status_code == 404
        assert "Job not found" in response.json()["detail"]
    
    def test_scheduler_test_endpoint(self, client):
        """Test scheduler test file creation"""
        
        response = client.post("/api/v1/scheduler/test")
        
        assert response.status_code == 200
        data = response.json()
        
        if data["success"]:  # May fail if dependencies missing
            assert "test_files" in data["data"]
            assert "directory" in data["data"]
    
    def test_file_size_validation(self, client):
        """Test file size validation"""
        
        # Create a large dummy file content (simulate large file)
        large_content = b"x" * (11 * 1024 * 1024)  # 11MB (exceeds 10MB limit)
        
        response = client.post(
            "/api/v1/upload",
            files={"file": ("large_image.jpg", large_content, "image/jpeg")}
        )
        
        # Should fail due to size limit
        assert response.status_code == 400
        assert "File too large" in response.json()["detail"]
    
    def test_preprocessing_options(self, client):
        """Test different preprocessing options"""
        
        img_bytes = self.create_test_image("Test Receipt")
        
        preprocessing_options = {
            "enhance_contrast": True,
            "remove_noise": False,
            "deskew": True,
            "sharpen": True,
            "binarize": False
        }
        
        response = client.post(
            "/api/v1/upload",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data=preprocessing_options
        )
        
        assert response.status_code == 200
        # Processing should complete even if no text is extracted
    
    @pytest.mark.asyncio
    async def test_concurrent_uploads(self, async_client):
        """Test concurrent upload requests"""
        
        async def upload_file(filename):
            img_bytes = self.create_test_image(f"Receipt {filename}")
            
            response = await async_client.post(
                "/api/v1/upload",
                files={"file": (filename, img_bytes.getvalue(), "image/jpeg")}
            )
            return response
        
        # Send multiple concurrent requests
        tasks = [upload_file(f"test_{i}.jpg") for i in range(5)]
        responses = await asyncio.gather(*tasks)
        
        # All should succeed
        for response in responses:
            assert response.status_code == 200
    
    def test_error_handling(self, client):
        """Test error handling for various scenarios"""
        
        # Test with corrupted image data
        corrupted_data = b"corrupted image data"
        
        response = client.post(
            "/api/v1/upload",
            files={"file": ("corrupted.jpg", corrupted_data, "image/jpeg")}
        )
        
        # Should return error but not crash
        assert response.status_code in [200, 500]  # May succeed or fail gracefully
        
        if response.status_code == 200:
            # If it succeeds, check that processing failed
            data = response.json()
            if not data["success"]:
                assert "error" in data["message"].lower() or "failed" in data["message"].lower()


class TestAPIResponseFormats:
    """Test API response formats and data structures"""
    
    def test_api_response_structure(self, client):
        """Test that all API responses follow the expected structure"""
        
        # Test root endpoint
        response = client.get("/api/v1/")
        data = response.json()
        
        assert "success" in data
        assert "message" in data
        assert "timestamp" in data
        assert isinstance(data["success"], bool)
        
        # Test health endpoint
        response = client.get("/api/v1/health")
        data = response.json()
        
        required_fields = ["status", "timestamp", "version", "ocr_engine"]
        for field in required_fields:
            assert field in data
    
    def test_error_response_format(self, client):
        """Test error response format consistency"""
        
        # Trigger a 404 error
        response = client.get("/api/v1/nonexistent")
        assert response.status_code == 404
        
        # Trigger a 400 error
        response = client.post("/api/v1/batch")  # Missing required data
        assert response.status_code == 400
        data = response.json()
        assert "detail" in data


@pytest.fixture
def client():
    """Global test client fixture"""
    return TestClient(app)
