"""Text chunking module with multiple chunking strategies"""

import re
from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class Chunk:
    """Represents a text chunk with metadata"""
    text: str
    metadata: Dict
    chunk_id: str
    
    def __repr__(self) -> str:
        return f"Chunk(id={self.chunk_id}, length={len(self.text)})"


class TextChunker:
    """Chunks text using various strategies"""
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        strategy: str = "fixed"
    ):
        """
        Initialize text chunker
        
        Args:
            chunk_size: Size of chunks in characters
            chunk_overlap: Overlap between chunks
            strategy: Chunking strategy (fixed, sentence, semantic)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        
        if strategy not in ["fixed", "sentence", "semantic"]:
            raise ValueError(
                f"Invalid strategy: {strategy}. "
                "Must be one of: fixed, sentence, semantic"
            )
    
    def chunk(
        self,
        text: str,
        metadata: Optional[Dict] = None
    ) -> List[Chunk]:
        """
        Chunk text using the configured strategy
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to chunks
            
        Returns:
            List of Chunk objects
        """
        metadata = metadata or {}
        
        if self.strategy == "fixed":
            return self._chunk_fixed(text, metadata)
        elif self.strategy == "sentence":
            return self._chunk_sentence(text, metadata)
        elif self.strategy == "semantic":
            return self._chunk_semantic(text, metadata)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
    
    def _chunk_fixed(self, text: str, metadata: Dict) -> List[Chunk]:
        """
        Chunk text using fixed-size chunks with overlap
        
        Args:
            text: Text to chunk
            metadata: Metadata to attach
            
        Returns:
            List of chunks
        """
        chunks = []
        start = 0
        chunk_num = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            
            # Create chunk metadata
            chunk_metadata = {
                **metadata,
                'chunk_num': chunk_num,
                'start_pos': start,
                'end_pos': end,
                'strategy': 'fixed'
            }
            
            # Create chunk
            chunk = Chunk(
                text=chunk_text.strip(),
                metadata=chunk_metadata,
                chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
            )
            
            if chunk.text:  # Only add non-empty chunks
                chunks.append(chunk)
            
            # Move to next chunk with overlap
            start = end - self.chunk_overlap
            chunk_num += 1
        
        return chunks
    
    def _chunk_sentence(self, text: str, metadata: Dict) -> List[Chunk]:
        """
        Chunk text by sentences, grouping to approximate chunk_size
        
        Args:
            text: Text to chunk
            metadata: Metadata to attach
            
        Returns:
            List of chunks
        """
        # Split into sentences using regex
        sentence_pattern = r'(?<=[.!?])\s+'
        sentences = re.split(sentence_pattern, text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        chunk_num = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # If adding this sentence exceeds chunk_size, create a new chunk
            if current_size + sentence_size > self.chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                
                chunk_metadata = {
                    **metadata,
                    'chunk_num': chunk_num,
                    'num_sentences': len(current_chunk),
                    'strategy': 'sentence'
                }
                
                chunk = Chunk(
                    text=chunk_text.strip(),
                    metadata=chunk_metadata,
                    chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
                )
                
                chunks.append(chunk)
                
                # Start new chunk with overlap (keep last sentence)
                if self.chunk_overlap > 0 and current_chunk:
                    current_chunk = [current_chunk[-1]]
                    current_size = len(current_chunk[-1])
                else:
                    current_chunk = []
                    current_size = 0
                
                chunk_num += 1
            
            current_chunk.append(sentence)
            current_size += sentence_size
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            
            chunk_metadata = {
                **metadata,
                'chunk_num': chunk_num,
                'num_sentences': len(current_chunk),
                'strategy': 'sentence'
            }
            
            chunk = Chunk(
                text=chunk_text.strip(),
                metadata=chunk_metadata,
                chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
            )
            
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_semantic(self, text: str, metadata: Dict) -> List[Chunk]:
        """
        Chunk text using semantic boundaries (paragraphs)
        
        Args:
            text: Text to chunk
            metadata: Metadata to attach
            
        Returns:
            List of chunks
        """
        # Split by paragraphs (double newlines)
        paragraphs = re.split(r'\n\s*\n', text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        chunk_num = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            paragraph_size = len(paragraph)
            
            # If paragraph alone exceeds chunk_size, split it
            if paragraph_size > self.chunk_size:
                # If we have accumulated content, save it first
                if current_chunk:
                    chunk_text = '\n\n'.join(current_chunk)
                    
                    chunk_metadata = {
                        **metadata,
                        'chunk_num': chunk_num,
                        'num_paragraphs': len(current_chunk),
                        'strategy': 'semantic'
                    }
                    
                    chunk = Chunk(
                        text=chunk_text.strip(),
                        metadata=chunk_metadata,
                        chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
                    )
                    
                    chunks.append(chunk)
                    chunk_num += 1
                    current_chunk = []
                    current_size = 0
                
                # Split large paragraph using fixed chunking
                sub_chunks = self._chunk_fixed(paragraph, metadata)
                for sub_chunk in sub_chunks:
                    sub_chunk.chunk_id = f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
                    sub_chunk.metadata['chunk_num'] = chunk_num
                    sub_chunk.metadata['strategy'] = 'semantic'
                    chunks.append(sub_chunk)
                    chunk_num += 1
                
                continue
            
            # If adding this paragraph exceeds chunk_size, create new chunk
            if current_size + paragraph_size > self.chunk_size and current_chunk:
                chunk_text = '\n\n'.join(current_chunk)
                
                chunk_metadata = {
                    **metadata,
                    'chunk_num': chunk_num,
                    'num_paragraphs': len(current_chunk),
                    'strategy': 'semantic'
                }
                
                chunk = Chunk(
                    text=chunk_text.strip(),
                    metadata=chunk_metadata,
                    chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
                )
                
                chunks.append(chunk)
                chunk_num += 1
                current_chunk = []
                current_size = 0
            
            current_chunk.append(paragraph)
            current_size += paragraph_size
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            
            chunk_metadata = {
                **metadata,
                'chunk_num': chunk_num,
                'num_paragraphs': len(current_chunk),
                'strategy': 'semantic'
            }
            
            chunk = Chunk(
                text=chunk_text.strip(),
                metadata=chunk_metadata,
                chunk_id=f"{metadata.get('doc_id', 'unknown')}_chunk_{chunk_num}"
            )
            
            chunks.append(chunk)
        
        return chunks