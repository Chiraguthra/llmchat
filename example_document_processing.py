#!/usr/bin/env python3
"""
Example script demonstrating document processing capabilities
from the enhanced crawler_rag.py module.

This script shows how to:
1. Process a single document URL
2. Process multiple document URLs
3. Use the crawler with document URLs in the seed list
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from services.crawler_rag import (
    process_document_url, 
    process_document_urls, 
    run_crawler_sync
)

def main():
    print("Document Processing Example")
    print("=" * 50)
    
    # Example document URLs (replace with actual URLs)
    document_urls = [
        "https://example.com/document.pdf",
        "https://example.com/report.docx", 
        "https://example.com/data.csv",
        "https://example.com/paper.txt"
    ]
    
    # Example 1: Process a single document
    print("\n1. Processing a single document:")
    single_url = "https://example.com/sample.pdf"
    success = process_document_url(single_url, tenant_id="example_tenant")
    print(f"Result: {'Success' if success else 'Failed'}")
    
    # Example 2: Process multiple documents
    print("\n2. Processing multiple documents:")
    results = process_document_urls(document_urls, tenant_id="batch_tenant")
    for url, success in results.items():
        print(f"  {url}: {'Success' if success else 'Failed'}")
    
    # Example 3: Use crawler with document URLs in seeds
    print("\n3. Running crawler with document URLs in seeds:")
    seeds_with_docs = [
        "https://example.com/",
        "https://example.com/document.pdf",  # Document URL
        "https://example.com/report.docx"    # Document URL
    ]
    
    # Run crawler with document URLs (will automatically detect and process them)
    try:
        run_crawler_sync(seeds=seeds_with_docs, max_pages=10)
        print("Crawler completed successfully")
    except Exception as e:
        print(f"Crawler failed: {e}")

if __name__ == "__main__":
    main()
