"""I optimized the retrieval module across three key aspects:

Native cosine similarity metric
Instead of using L2 distance and then approximately converting it into a score,
I now use Inner Product with normalization, which corresponds to true cosine similarity. 

Multi-criteria re-ranking
After the FAISS search, I re-rank the results by combining:

Semantic similarity (60%)

Optimal chunk length (15%)

Metadata boosting (15%)

Diversity score (10%)

This avoids returning redundant chunks .

Embedding cache
I store embeddings in memory, which allows the index to be rebuilt quickly without recomputing all embeddings.
This is essential for the delete_document() function and for incremental updates."""

import os
import pickle
from typing import List, Dict, Tuple, Optional
import numpy as np
import faiss
from pathlib import Path


class VectorStore:
    """FAISS-based vector store for similarity search with optimized metrics"""
    
    def __init__(
        self,
        embedding_dimension: int,
        index_type: str = "flat",
        persist_dir: Optional[str] = None,
        similarity_metric: str = "cosine"  # NEW: cosine, l2, or ip
    ):
        """
        Initialize vector store
        
        Args:
            embedding_dimension: Dimension of embeddings
            index_type: Type of FAISS index (flat, ivf, hnsw)
            persist_dir: Directory to persist the index
            similarity_metric: Similarity metric to use (cosine, l2, ip)
        """
        self.embedding_dimension = embedding_dimension
        self.index_type = index_type
        self.persist_dir = persist_dir
        self.similarity_metric = similarity_metric  # NEW
        
        # Initialize FAISS index based on metric
        self.index = self._create_index(index_type, similarity_metric)
        
        # Storage for chunks and metadata
        self.chunks: List[str] = []
        self.metadata: List[Dict] = []
        self.chunk_ids: List[str] = []
        self.embeddings_cache: List[np.ndarray] = []  # NEW: Cache embeddings
        
        # Load existing index if available
        if persist_dir and os.path.exists(persist_dir):
            self.load(persist_dir)
    
    def _create_index(self, index_type: str, metric: str) -> faiss.Index:
        """
        Create FAISS index with appropriate metric
        
        Args:
            index_type: Type of index (flat, ivf, hnsw)
            metric: Similarity metric (cosine, l2, ip)
            
        Returns:
            FAISS index
        """
        # For cosine similarity, use Inner Product with normalized vectors
        use_ip = (metric == "cosine" or metric == "ip")
        
        if index_type == "flat":
            if use_ip:
                index = faiss.IndexFlatIP(self.embedding_dimension)
            else:
                index = faiss.IndexFlatL2(self.embedding_dimension)
                
        elif index_type == "ivf":
            nlist = 100  # number of clusters
            if use_ip:
                quantizer = faiss.IndexFlatIP(self.embedding_dimension)
                index = faiss.IndexIVFFlat(quantizer, self.embedding_dimension, nlist, faiss.METRIC_INNER_PRODUCT)
            else:
                quantizer = faiss.IndexFlatL2(self.embedding_dimension)
                index = faiss.IndexIVFFlat(quantizer, self.embedding_dimension, nlist, faiss.METRIC_L2)
            index.nprobe = 10  # search 10 clusters
            
        elif index_type == "hnsw":
            if use_ip:
                index = faiss.IndexHNSWFlat(self.embedding_dimension, 32, faiss.METRIC_INNER_PRODUCT)
            else:
                index = faiss.IndexHNSWFlat(self.embedding_dimension, 32)
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 128
            
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        print(f"Created {index_type.upper()} index with {metric} metric")
        return index
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Normalize embeddings for cosine similarity
        
        Args:
            embeddings: Input embeddings
            
        Returns:
            Normalized embeddings
        """
        if self.similarity_metric == "cosine":
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1  # avoid division by zero
            return embeddings / norms
        return embeddings
    
    def add_documents(
        self,
        chunks: List[str],
        embeddings: np.ndarray,
        metadata: List[Dict],
        chunk_ids: List[str]
    ):
        """
        Add documents to the vector store
        
        Args:
            chunks: List of text chunks
            embeddings: Numpy array of embeddings
            metadata: List of metadata dicts
            chunk_ids: List of chunk IDs
        """
        if len(chunks) != len(embeddings) != len(metadata) != len(chunk_ids):
            raise ValueError("All inputs must have the same length")
        
        # Normalize embeddings if using cosine similarity
        embeddings = self._normalize_embeddings(embeddings)
        embeddings = embeddings.astype('float32')
        
        # Train index if needed (for IVF)
        if self.index_type == "ivf" and not self.index.is_trained:
            print("Training IVF index...")
            self.index.train(embeddings)
            print("Training complete")
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        # Store chunks, metadata, and embeddings cache
        self.chunks.extend(chunks)
        self.metadata.extend(metadata)
        self.chunk_ids.extend(chunk_ids)
        self.embeddings_cache.extend(embeddings)  # NEW: Cache for re-ranking
        
        print(f"✓ Added {len(chunks)} chunks. Total: {len(self.chunks)}")
    
    def _convert_distance_to_score(self, distance: float) -> float:
        """
        Convert FAISS distance to similarity score (0-1)
        
        Args:
            distance: Distance from FAISS
            
        Returns:
            Similarity score between 0 and 1
        """
        if self.similarity_metric in ["cosine", "ip"]:
            # For IP/cosine with normalized vectors, distance is already similarity in [-1, 1]
            # Map to [0, 1]
            return float((distance + 1) / 2)
        else:
            # For L2, convert using exponential decay
            return float(np.exp(-distance))
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        similarity_threshold: Optional[float] = None,
        return_scores_breakdown: bool = False  # NEW: return detailed scores
    ) -> List[Dict]:
        """
        Search for similar chunks with optimized similarity scoring
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score (optional)
            return_scores_breakdown: Return detailed scoring info
            
        Returns:
            List of dicts with chunk, metadata, score, and chunk_id
        """
        if len(self.chunks) == 0:
            return []
        
        # Normalize query if using cosine
        query_embedding = self._normalize_embeddings(query_embedding.reshape(1, -1))
        
        # Ensure query is 2D and float32
        query_embedding = query_embedding.astype('float32')
        
        # Search with more candidates for re-ranking
        search_k = min(top_k * 3, len(self.chunks))
        distances, indices = self.index.search(query_embedding, search_k)
        
        # Prepare results with similarity scores
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.chunks) and idx >= 0:  # Valid index
                # Convert distance to similarity score
                similarity = self._convert_distance_to_score(distance)
                
                # Apply similarity threshold
                if similarity_threshold is not None and similarity < similarity_threshold:
                    continue
                
                result = {
                    'chunk': self.chunks[idx],
                    'metadata': self.metadata[idx],
                    'chunk_id': self.chunk_ids[idx],
                    'score': similarity,
                    '_index': int(idx)  # for re-ranking
                }
                
                results.append(result)
        
        # Re-rank results with additional factors
        results = self._rerank_results(query_embedding[0], results, top_k, return_scores_breakdown)
        
        # Remove internal fields
        for res in results:
            res.pop('_index', None)
        
        return results
    
    def _rerank_results(
        self,
        query_embedding: np.ndarray,
        results: List[Dict],
        top_k: int,
        return_breakdown: bool = False
    ) -> List[Dict]:
        """
        Re-rank results using multiple factors
        
        Args:
            query_embedding: Query embedding
            results: Initial results from FAISS
            top_k: Number of results to return
            return_breakdown: Include score breakdown
            
        Returns:
            Re-ranked results
        """
        if len(results) == 0:
            return []
        
        # Extract cached embeddings for results
        result_embeddings = np.array([self.embeddings_cache[r['_index']] for r in results])
        
        # Recompute exact cosine similarity
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        result_norms = result_embeddings / (np.linalg.norm(result_embeddings, axis=1, keepdims=True) + 1e-8)
        exact_similarities = np.dot(result_norms, query_norm)
        
        # Score each result
        for i, res in enumerate(results):
            # 1. Semantic similarity (exact cosine)
            semantic_score = float((exact_similarities[i] + 1) / 2)
            
            # 2. Chunk length score (prefer moderate length)
            chunk_len = len(res['chunk'].split())
            optimal_len = 150
            length_score = 1 - min(abs(chunk_len - optimal_len) / optimal_len, 1)
            
            # 3. Metadata boost (if available)
            metadata_score = res['metadata'].get('importance', 1.0)
            
            # 4. Diversity score (penalize similarity to previous results)
            diversity_score = 1.0
            if i > 0:
                for j in range(i):
                    prev_emb = result_embeddings[j]
                    curr_emb = result_embeddings[i]
                    sim = np.dot(prev_emb, curr_emb) / (
                        np.linalg.norm(prev_emb) * np.linalg.norm(curr_emb) + 1e-8
                    )
                    diversity_score *= (1 - 0.3 * max(float(sim), 0))
            
            # Combined score (weighted average)
            final_score = (
                0.6 * semantic_score +
                0.15 * length_score +
                0.15 * metadata_score +
                0.1 * diversity_score
            )
            
            # Update result
            res['final_score'] = float(final_score)
            
            if return_breakdown:
                res['score_breakdown'] = {
                    'semantic': float(semantic_score),
                    'length': float(length_score),
                    'metadata': float(metadata_score),
                    'diversity': float(diversity_score)
                }
            
            # Update main score to final score
            res['score'] = float(final_score)
        
        # Sort by final score
        results.sort(key=lambda x: x['final_score'], reverse=True)
        
        return results[:top_k]
    
    def search_with_mmr(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        lambda_param: float = 0.5,
        fetch_k: int = 20
    ) -> List[Dict]:
        """
        Maximal Marginal Relevance search for diversity
        
        Args:
            query_embedding: Query embedding
            top_k: Number of results
            lambda_param: Trade-off between relevance (1.0) and diversity (0.0)
            fetch_k: Number of candidates to fetch
            
        Returns:
            Diverse set of results
        """
        if len(self.chunks) == 0:
            return []
        
        # Normalize query
        query_embedding = self._normalize_embeddings(query_embedding.reshape(1, -1))[0]
        
        # Fetch candidates
        fetch_k = min(fetch_k, len(self.chunks))
        distances, indices = self.index.search(
            query_embedding.reshape(1, -1).astype('float32'), 
            fetch_k
        )
        
        # MMR algorithm
        selected = []
        candidates = list(indices[0])
        
        # Select first (most relevant)
        if candidates:
            selected.append(candidates.pop(0))
        
        # Iteratively select diverse results
        while len(selected) < top_k and candidates:
            best_score = -float('inf')
            best_idx = None
            best_pos = None
            
            for pos, idx in enumerate(candidates):
                if idx < 0 or idx >= len(self.embeddings_cache):
                    continue
                
                # Relevance to query
                relevance = np.dot(self.embeddings_cache[idx], query_embedding)
                
                # Max similarity to selected
                max_sim = max([
                    np.dot(self.embeddings_cache[idx], self.embeddings_cache[sel_idx])
                    for sel_idx in selected
                ])
                
                # MMR score
                mmr = lambda_param * relevance - (1 - lambda_param) * max_sim
                
                if mmr > best_score:
                    best_score = mmr
                    best_idx = idx
                    best_pos = pos
            
            if best_idx is not None:
                selected.append(best_idx)
                candidates.pop(best_pos)
        
        # Build results
        results = []
        for idx in selected:
            if idx < len(self.chunks):
                results.append({
                    'chunk': self.chunks[idx],
                    'metadata': self.metadata[idx],
                    'chunk_id': self.chunk_ids[idx],
                    'score': 1.0
                })
        
        return results
    
    def delete_document(self, doc_id: str) -> int:
        """
        Delete all chunks belonging to a document
        
        Args:
            doc_id: Document ID
            
        Returns:
            Number of chunks deleted
        """
        # Find indices to keep
        indices_to_keep = []
        chunks_to_keep = []
        metadata_to_keep = []
        chunk_ids_to_keep = []
        embeddings_to_keep = []
        
        for i, metadata in enumerate(self.metadata):
            if metadata.get('doc_id') != doc_id:
                indices_to_keep.append(i)
                chunks_to_keep.append(self.chunks[i])
                metadata_to_keep.append(self.metadata[i])
                chunk_ids_to_keep.append(self.chunk_ids[i])
                embeddings_to_keep.append(self.embeddings_cache[i])
        
        deleted_count = len(self.chunks) - len(chunks_to_keep)
        
        if deleted_count > 0:
            # Update storage
            self.chunks = chunks_to_keep
            self.metadata = metadata_to_keep
            self.chunk_ids = chunk_ids_to_keep
            self.embeddings_cache = embeddings_to_keep
            
            # Rebuild index
            self._rebuild_index()
        
        return deleted_count
    
    def _rebuild_index(self):
        """Rebuild the FAISS index from cached embeddings"""
        if len(self.embeddings_cache) == 0:
            print("⚠ No embeddings to rebuild")
            return
        
        # Create new index
        self.index = self._create_index(self.index_type, self.similarity_metric)
        
        # Train if needed
        embeddings_array = np.array(self.embeddings_cache).astype('float32')
        if self.index_type == "ivf" and not self.index.is_trained:
            print("Training index...")
            self.index.train(embeddings_array)
        
        # Add vectors
        self.index.add(embeddings_array)
        print(f"✓ Index rebuilt with {len(self.embeddings_cache)} vectors")
    
    def save(self, persist_dir: str):
        """
        Save the vector store to disk
        
        Args:
            persist_dir: Directory to save to
        """
        os.makedirs(persist_dir, exist_ok=True)
        
        # Save FAISS index
        index_path = os.path.join(persist_dir, "index.faiss")
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        metadata_path = os.path.join(persist_dir, "metadata.pkl")
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'chunks': self.chunks,
                'metadata': self.metadata,
                'chunk_ids': self.chunk_ids,
                'embeddings_cache': self.embeddings_cache,
                'embedding_dimension': self.embedding_dimension,
                'index_type': self.index_type,
                'similarity_metric': self.similarity_metric
            }, f)
        
        print(f"✓ Vector store saved to {persist_dir}")
    
    def load(self, persist_dir: str):
        """
        Load the vector store from disk
        
        Args:
            persist_dir: Directory to load from
        """
        # Load FAISS index
        index_path = os.path.join(persist_dir, "index.faiss")
        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
        
        # Load metadata
        metadata_path = os.path.join(persist_dir, "metadata.pkl")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'rb') as f:
                data = pickle.load(f)
                self.chunks = data['chunks']
                self.metadata = data['metadata']
                self.chunk_ids = data['chunk_ids']
                self.embeddings_cache = data.get('embeddings_cache', [])
                self.embedding_dimension = data['embedding_dimension']
                self.index_type = data['index_type']
                self.similarity_metric = data.get('similarity_metric', 'cosine')
            
            print(f"✓ Vector store loaded from {persist_dir}")
            print(f"  - {len(self.chunks)} chunks")
            print(f"  - Index: {self.index_type}")
            print(f"  - Metric: {self.similarity_metric}")
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        return {
            'num_chunks': len(self.chunks),
            'embedding_dimension': self.embedding_dimension,
            'index_type': self.index_type,
            'similarity_metric': self.similarity_metric,
            'index_size': self.index.ntotal,
            'has_embeddings_cache': len(self.embeddings_cache) > 0
        }