"""
End-to-end tests for the complete Receipt Recognition System
"""

import pytest
import asyncio
from httpx import AsyncClient
from pathlib import Path
import tempfile
import time
import json

from app.main import app
from app.services.test_data_generator import test_data_generator


class TestEndToEnd:
    """End-to-end integration tests"""
    
    @pytest.fixture
    async def async_client(self):
        """Create async test client"""
        async with AsyncClient(app=app, base_url="http://test") as ac:
            yield ac
    
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_complete_single_file_workflow(self, async_client):
        """Test complete workflow for single file processing"""
        
        # Step 1: Check system health
        health_response = await async_client.get("/api/v1/health")
        assert health_response.status_code == 200
        health_data = health_response.json()
        assert health_data["status"] == "healthy"
        
        # Step 2: Generate test receipt content
        test_receipt = test_data_generator.generate_receipt_text("receipt")
        
        # Step 3: Create a mock image (in real scenario would be OCR-readable)
        from PIL import Image, ImageDraw, ImageFont
        import io
        
        # Create image with receipt text
        img = Image.new('RGB', (600, 800), color='white')
        draw = ImageDraw.Draw(img)
        
        # Add some text to simulate receipt
        receipt_lines = [
            "REWE Markt GmbH",
            "Hauptstraße 123",
            "50667 Köln",
            "",
            "Datum: 28.09.2024",
            "",
            "Milch 1L                1,49 €",
            "Brot                    2,29 €",
            "",
            "Summe:                  3,78 €",
            "",
            f"Kunden-Nr: {test_receipt['customer_number']}",
            f"Beleg-Nr: {test_receipt['invoice_number']}"
        ]
        
        y_position = 50
        for line in receipt_lines:
            draw.text((50, y_position), line, fill='black')
            y_position += 30
        
        # Convert to bytes
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG', quality=95)
        img_bytes.seek(0)
        
        # Step 4: Upload and process the file
        upload_response = await async_client.post(
            "/api/v1/upload",
            files={"file": ("test_receipt.jpg", img_bytes.getvalue(), "image/jpeg")},
            data={
                "extract_all_text": True,
                "enhance_contrast": True,
                "deskew": True
            }
        )
        
        assert upload_response.status_code == 200
        upload_data = upload_response.json()
        
        # Step 5: Verify processing result
        assert upload_data["success"] is True
        result = upload_data["data"]
        assert result["filename"] == "test_receipt.jpg"
        assert "processing_time" in result
        
        # Check if any fields were extracted (may fail due to simple test image)
        if result["success"] and result.get("extracted_data"):
            extracted = result["extracted_data"]
            # At least one field should have been processed
            fields = [
                extracted.get("total_amount"),
                extracted.get("date"),
                extracted.get("customer_number"),
                extracted.get("invoice_number")
            ]
            assert any(field and field.get("value") for field in fields)
    
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_complete_batch_workflow(self, async_client):
        """Test complete batch processing workflow"""
        
        # Step 1: Create multiple test files
        test_files = []
        for i in range(3):
            receipt_data = test_data_generator.generate_receipt_text("receipt")
            
            # Create simple test image
            img = Image.new('RGB', (400, 300), color='white')
            draw = ImageDraw.Draw(img)
            draw.text((50, 50), f"Test Receipt {i+1}", fill='black')
            draw.text((50, 100), f"Total: {receipt_data['total_amount']} €", fill='black')
            
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='JPEG', quality=95)
            img_bytes.seek(0)
            
            test_files.append(
                ("files", (f"receipt_{i+1}.jpg", img_bytes.getvalue(), "image/jpeg"))
            )
        
        # Step 2: Start batch processing
        batch_response = await async_client.post(
            "/api/v1/batch",
            files=test_files,
            data={"output_format": "csv"}
        )
        
        assert batch_response.status_code == 200
        batch_data = batch_response.json()
        
        assert batch_data["success"] is True
        job_id = batch_data["data"]["job_id"]
        
        # Step 3: Monitor job progress
        max_attempts = 10
        for attempt in range(max_attempts):
            await asyncio.sleep(1)  # Wait for processing
            
            status_response = await async_client.get(f"/api/v1/status/{job_id}")
            assert status_response.status_code == 200
            
            status_data = status_response.json()["data"]
            
            if status_data["status"] == "completed":
                # Step 4: Verify completion
                assert status_data["file_count"] == 3
                assert status_data["processed_count"] == 3
                break
            elif status_data["status"] == "failed":
                pytest.fail(f"Batch job failed: {status_data.get('error_message')}")
        else:
            pytest.fail("Batch job did not complete within expected time")
        
        # Step 5: Try to get results
        results_response = await async_client.get(f"/api/v1/results/{job_id}")
        
        # Results might be in CSV format (file download) or JSON format
        assert results_response.status_code == 200
    
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_scheduler_integration(self, async_client):
        """Test scheduler service integration"""
        
        # Step 1: Check scheduler status
        scheduler_response = await async_client.get("/api/v1/scheduler/status")
        assert scheduler_response.status_code == 200
        
        scheduler_data = scheduler_response.json()["data"]
        assert "scheduler_running" in scheduler_data
        assert "scheduled_jobs" in scheduler_data
        
        # Step 2: Create test files for scheduler
        test_response = await async_client.post("/api/v1/scheduler/test")
        
        # May succeed or fail depending on dependencies
        assert test_response.status_code == 200
    
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_statistics_tracking(self, async_client):
        """Test statistics tracking across operations"""
        
        # Step 1: Reset statistics
        reset_response = await async_client.delete("/api/v1/stats")
        assert reset_response.status_code == 200
        
        # Step 2: Get initial stats
        stats_response = await async_client.get("/api/v1/stats")
        initial_stats = stats_response.json()["data"]
        
        initial_processed = initial_stats["combined"]["total_processed"]
        
        # Step 3: Process a file
        from PIL import Image
        import io
        
        img = Image.new('RGB', (300, 200), color='white')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG', quality=95)
        img_bytes.seek(0)
        
        upload_response = await async_client.post(
            "/api/v1/upload",
            files={"file": ("stats_test.jpg", img_bytes.getvalue(), "image/jpeg")}
        )
        
        assert upload_response.status_code == 200
        
        # Step 4: Check updated stats
        stats_response = await async_client.get("/api/v1/stats")
        updated_stats = stats_response.json()["data"]
        
        updated_processed = updated_stats["combined"]["total_processed"]
        
        # Should have incremented by 1
        assert updated_processed >= initial_processed + 1
    
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_error_handling_workflow(self, async_client):
        """Test error handling in complete workflow"""
        
        # Test 1: Invalid file upload
        invalid_response = await async_client.post(
            "/api/v1/upload",
            files={"file": ("test.txt", b"not an image", "text/plain")}
        )
        
        assert invalid_response.status_code == 400
        
        # Test 2: Non-existent job status
        status_response = await async_client.get("/api/v1/status/nonexistent-job")
        assert status_response.status_code == 404
        
        # Test 3: Non-existent job results
        results_response = await async_client.get("/api/v1/results/nonexistent-job")
        assert results_response.status_code == 404
        
        # Test 4: Batch processing with invalid path
        batch_response = await async_client.post(
            "/api/v1/batch",
            data={"source_path": "/nonexistent/path"}
        )
        
        assert batch_response.status_code == 400
    
    @pytest.mark.integration
    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_concurrent_processing(self, async_client):
        """Test concurrent processing capability"""
        
        # Create multiple concurrent upload tasks
        async def upload_file(filename):
            img = Image.new('RGB', (200, 150), color='white')
            img_bytes = io.BytesIO()
            img.save(img_bytes, format='JPEG', quality=95)
            img_bytes.seek(0)
            
            return await async_client.post(
                "/api/v1/upload",
                files={"file": (filename, img_bytes.getvalue(), "image/jpeg")}
            )
        
        # Send 10 concurrent requests
        tasks = [upload_file(f"concurrent_{i}.jpg") for i in range(10)]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Count successful responses
        successful = sum(1 for response in responses 
                        if not isinstance(response, Exception) and response.status_code == 200)
        
        # At least 80% should succeed
        assert successful >= 8, f"Only {successful}/10 concurrent requests succeeded"


class TestSystemResilience:
    """Test system resilience and recovery"""
    
    @pytest.fixture
    async def async_client(self):
        """Create async test client"""
        async with AsyncClient(app=app, base_url="http://test") as ac:
            yield ac
    
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_large_file_handling(self, async_client):
        """Test handling of files near size limit"""
        
        # Create a file close to the size limit (but under)
        img = Image.new('RGB', (2000, 2000), color='white')
        img_bytes = io.BytesIO()
        img.save(img_bytes, format='JPEG', quality=85)  # Lower quality to manage size
        
        file_size_mb = len(img_bytes.getvalue()) / (1024 * 1024)
        
        if file_size_mb < 10:  # Under our limit
            img_bytes.seek(0)
            
            response = await async_client.post(
                "/api/v1/upload",
                files={"file": ("large_image.jpg", img_bytes.getvalue(), "image/jpeg")}
            )
            
            # Should succeed
            assert response.status_code == 200
        
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_malformed_request_handling(self, async_client):
        """Test handling of malformed requests"""
        
        # Test malformed batch request
        response = await async_client.post("/api/v1/batch", data={})
        assert response.status_code == 400
        
        # Test malformed upload
        response = await async_client.post("/api/v1/upload", files={})
        assert response.status_code == 422  # Validation error
