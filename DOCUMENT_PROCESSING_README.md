# Document Processing Capabilities

This document describes the enhanced document processing capabilities added to the `crawler_rag.py` module.

## Overview

The enhanced crawler now supports downloading, parsing, embedding, and inserting documents from web URLs directly into the Milvus database. This includes support for various document formats commonly found on the web.

## Supported Document Types

The system supports the following document formats:

- **PDF** (`application/pdf`) - `.pdf`
- **Microsoft Word** (`application/vnd.openxmlformats-officedocument.wordprocessingml.document`) - `.docx`
- **Legacy Word** (`application/msword`) - `.doc`
- **Plain Text** (`text/plain`) - `.txt`
- **HTML** (`text/html`) - `.html`
- **CSV** (`text/csv`) - `.csv`
- **Microsoft Excel** (`application/vnd.ms-excel`) - `.xls`
- **Excel OpenXML** (`application/vnd.openxmlformats-officedocument.spreadsheetml.sheet`) - `.xlsx`
- **Microsoft PowerPoint** (`application/vnd.ms-powerpoint`) - `.ppt`
- **PowerPoint OpenXML** (`application/vnd.openxmlformats-officedocument.presentationml.presentation`) - `.pptx`

## Key Features

### 1. Automatic Document Detection
The crawler automatically detects document URLs based on:
- File extensions in the URL path
- MIME types from HTTP headers
- Content-Disposition headers

### 2. Robust Text Extraction
- **PDF**: Uses PyPDF2 for text extraction
- **DOCX**: Uses python-docx for structured text extraction
- **HTML**: Uses trafilatura for clean text extraction with fallback to BeautifulSoup
- **CSV**: Converts to readable text format
- **Plain Text**: Supports multiple encodings (UTF-8, Latin-1, CP1252)

### 3. Intelligent Chunking
- Documents are chunked using the same algorithm as web pages
- Configurable chunk size and overlap
- Maintains document structure where possible

### 4. Duplicate Detection
- Uses SHA256 hashing to detect duplicate documents
- Prevents re-processing of unchanged documents
- Supports ETag and Last-Modified headers for change detection

## Usage Examples

### Process a Single Document

```python
from services.crawler_rag import process_document_url

# Process a single document URL
success = process_document_url(
    "https://example.com/document.pdf", 
    tenant_id="my_tenant"
)
print(f"Processing result: {success}")
```

### Process Multiple Documents

```python
from services.crawler_rag import process_document_urls

# Process multiple document URLs
document_urls = [
    "https://example.com/report.pdf",
    "https://example.com/data.docx",
    "https://example.com/analysis.csv"
]

results = process_document_urls(document_urls, tenant_id="batch_tenant")
for url, success in results.items():
    print(f"{url}: {'Success' if success else 'Failed'}")
```

### Use with Crawler Pipeline

```python
from services.crawler_rag import run_crawler_sync

# Include document URLs in your seed list
seeds = [
    "https://example.com/",  # Regular web page
    "https://example.com/document.pdf",  # Document URL
    "https://example.com/report.docx"    # Document URL
]

# The crawler will automatically detect and process documents
run_crawler_sync(seeds=seeds, max_pages=50)
```

## Configuration

### Environment Variables

The document processing uses the same configuration as the web crawler:

```bash
# Milvus Configuration
MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530
MILVUS_USER=your_user
MILVUS_PASS=your_password

# Crawler Configuration
MILVUS_COLLECTION=web_documents
EMBED_MODEL=all-MiniLM-L6-v2
CHUNK_TOKENS=400
CHUNK_OVERLAP=80
MAX_CONCURRENCY=2
REQUEST_TIMEOUT=25
```

### Dependencies

Install the required dependencies:

```bash
pip install httpx[http2] trafilatura beautifulsoup4 lxml feedparser pymilvus
pip install sentence-transformers numpy tenacity aiolimiter
pip install playwright && playwright install chromium
pip install PyPDF2 python-docx requests
```

## Architecture

### DocumentProcessor Class

The `DocumentProcessor` class handles:
- Document downloading with retry logic
- MIME type detection and validation
- Text extraction from various formats
- Filename extraction from URLs and headers

### Integration with Pipeline

The main `Pipeline` class now includes:
- Automatic document URL detection
- Separate handling for documents vs web pages
- Document-specific processing pipeline
- Integration with existing Milvus storage

### Milvus Storage

Documents are stored in the same Milvus collection as web pages with:
- Document metadata (filename, MIME type, size)
- Chunked text content
- Vector embeddings
- Content hashing for deduplication

## Error Handling

The system includes robust error handling:
- Network timeouts and retries
- Invalid document formats
- Encoding issues
- Milvus connection problems
- Duplicate document detection

## Performance Considerations

- Documents are processed asynchronously in the crawler pipeline
- Large documents are chunked to fit memory constraints
- Embeddings are generated in batches for efficiency
- Duplicate detection prevents unnecessary reprocessing

## Monitoring

The system provides logging for:
- Document download success/failure
- Text extraction results
- Chunking statistics
- Milvus insertion status
- Processing time metrics

## Example Output

```
Processing document: https://example.com/report.pdf
Successfully processed document report.pdf with 15 chunks
Document https://example.com/data.docx already exists in database
Failed to download document from https://example.com/invalid.doc
```

## Troubleshooting

### Common Issues

1. **Document not supported**: Check if the MIME type is in the supported list
2. **Download failures**: Verify URL accessibility and network connectivity
3. **Text extraction issues**: Check if the document is corrupted or password-protected
4. **Milvus connection errors**: Verify Milvus server is running and accessible

### Debug Mode

Enable debug logging to see detailed processing information:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Future Enhancements

Potential improvements include:
- Support for more document formats (RTF, ODT, etc.)
- OCR for image-based PDFs
- Language detection for multilingual documents
- Document metadata extraction (author, creation date, etc.)
- Incremental document updates
- Document versioning support
