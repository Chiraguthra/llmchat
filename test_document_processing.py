#!/usr/bin/env python3
"""
Test script for document processing capabilities.
This script tests the document processing functionality with sample URLs.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from services.crawler_rag import DocumentProcessor, process_document_url

def test_document_processor():
    """Test the DocumentProcessor class"""
    print("Testing DocumentProcessor class...")
    
    processor = DocumentProcessor()
    
    # Test URL detection
    test_urls = [
        "https://example.com/document.pdf",
        "https://example.com/report.docx",
        "https://example.com/data.csv",
        "https://example.com/paper.txt",
        "https://example.com/page.html",
        "https://example.com/regular-page",  # Should return False
    ]
    
    print("\nTesting document URL detection:")
    for url in test_urls:
        is_doc = processor.is_supported_document(url)
        print(f"  {url}: {'Document' if is_doc else 'Not a document'}")
    
    # Test MIME type detection
    test_mime_types = [
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "text/plain",
        "text/html",
        "text/csv",
        "application/json",  # Should return False
    ]
    
    print("\nTesting MIME type detection:")
    for mime_type in test_mime_types:
        is_supported = processor.is_supported_document("", mime_type)
        print(f"  {mime_type}: {'Supported' if is_supported else 'Not supported'}")


def test_single_document_processing():
    """Test processing a single document URL"""
    print("\n" + "="*50)
    print("Testing single document processing...")
    
    # Note: These are example URLs - replace with actual accessible document URLs
    test_document_urls = [
        # "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf",  # Example PDF
        "https://docs.fcc.gov/public/attachments/DA-25-722A1.docx",  # Example DOCX
    ]
    
    if not test_document_urls:
        print("No test URLs provided. Add actual document URLs to test.")
        return
    
    for url in test_document_urls:
        print(f"\nProcessing: {url}")
        try:
            success = process_document_url(url, tenant_id="test_tenant")
            print(f"Result: {'Success' if success else 'Failed'}")
        except Exception as e:
            print(f"Error: {e}")


def test_document_processor_methods():
    """Test individual DocumentProcessor methods"""
    print("\n" + "="*50)
    print("Testing DocumentProcessor methods...")
    
    processor = DocumentProcessor()
    
    # Test filename extraction
    test_cases = [
        ("https://example.com/document.pdf", None),
        ("https://example.com/path/to/report.docx", None),
        ("https://example.com/file.txt", None),
    ]
    
    print("\nTesting filename extraction:")
    for url, content_disposition in test_cases:
        filename = processor._get_filename(url, content_disposition)
        print(f"  {url} -> {filename}")


def main():
    """Main test function"""
    print("Document Processing Test Suite")
    print("=" * 50)
    
    try:
        # Test DocumentProcessor class
        test_document_processor()
        
        # Test individual methods
        test_document_processor_methods()
        
        # Test single document processing (requires actual URLs)
        test_single_document_processing()
        
        print("\n" + "="*50)
        print("Test suite completed!")
        
    except Exception as e:
        print(f"\nTest suite failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
