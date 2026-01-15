"""Document ingestion module for loading various file formats"""

import os
from typing import Dict, List, Optional
from pathlib import Path
import PyPDF2
from datetime import datetime


class Document:
    """Represents a loaded document with content and metadata"""
    
    def __init__(
        self,
        content: str,
        metadata: Optional[Dict] = None,
        doc_id: Optional[str] = None
    ):
        self.content = content
        self.metadata = metadata or {}
        self.doc_id = doc_id or self._generate_id()
    
    def _generate_id(self) -> str:
        """Generate a unique document ID"""
        return f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    
    def __repr__(self) -> str:
        return f"Document(id={self.doc_id}, length={len(self.content)})"


class DocumentLoader:
    """Loads documents from various file formats"""
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.txt', '.docx'}
    
    def __init__(self):
        self.loaded_documents: Dict[str, Document] = {}
    
    def load(self, file_path: str) -> Document:
        """
        Load a document from file path
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Document object with content and metadata
            
        Raises:
            ValueError: If file format is not supported
            FileNotFoundError: If file does not exist
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = path.suffix.lower()
        
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {extension}. "
                f"Supported formats: {self.SUPPORTED_EXTENSIONS}"
            )
        
        # Extract content based on file type
        if extension == '.pdf':
            content = self._load_pdf(path)
        elif extension == '.txt':
            content = self._load_txt(path)
        elif extension == '.docx':
            content = self._load_docx(path)
        else:
            raise ValueError(f"Unsupported extension: {extension}")
        
        # Create metadata
        metadata = {
            'filename': path.name,
            'filepath': str(path.absolute()),
            'extension': extension,
            'size_bytes': path.stat().st_size,
            'loaded_at': datetime.now().isoformat()
        }
        
        # Create document
        document = Document(content=content, metadata=metadata)
        self.loaded_documents[document.doc_id] = document
        
        return document
    
    def _load_pdf(self, path: Path) -> str:
        """Load content from PDF file"""
        content = []
        
        with open(path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            num_pages = len(pdf_reader.pages)
            
            for page_num in range(num_pages):
                page = pdf_reader.pages[page_num]
                text = page.extract_text()
                if text.strip():
                    content.append(text)
        
        return '\n\n'.join(content)
    
    def _load_txt(self, path: Path) -> str:
        """Load content from TXT file"""
        with open(path, 'r', encoding='utf-8') as file:
            return file.read()
    
    def _load_docx(self, path: Path) -> str:
        """Load content from DOCX file"""
        try:
            from docx import Document as DocxDocument
            
            doc = DocxDocument(path)
            content = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    content.append(paragraph.text)
            
            return '\n\n'.join(content)
        except ImportError:
            raise ImportError(
                "python-docx is required for DOCX support. "
                "Install it with: pip install python-docx"
            )
    
    def load_multiple(self, file_paths: List[str]) -> List[Document]:
        """
        Load multiple documents
        
        Args:
            file_paths: List of file paths
            
        Returns:
            List of Document objects
        """
        documents = []
        for file_path in file_paths:
            try:
                doc = self.load(file_path)
                documents.append(doc)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
        
        return documents
    
    def get_document(self, doc_id: str) -> Optional[Document]:
        """Get a loaded document by ID"""
        return self.loaded_documents.get(doc_id)
    
    def list_documents(self) -> List[Dict]:
        """List all loaded documents with metadata"""
        return [
            {
                'doc_id': doc_id,
                'filename': doc.metadata.get('filename'),
                'size': len(doc.content),
                'loaded_at': doc.metadata.get('loaded_at')
            }
            for doc_id, doc in self.loaded_documents.items()
        ]