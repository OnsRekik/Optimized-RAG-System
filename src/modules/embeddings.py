""" I integrated optimized FAISS indexing.Instead of using a basic flat index
that performs an exhaustive search through all vectors, I implemented 3 types of indexes adapted to data size:

IndexIVFFlat for medium datasets (1K-100K docs)
IndexHNSW for large datasets (100K-1M docs)
IndexIVFPQ for very large volumes

The system automatically selects the best index based on the number of documents"""

import numpy as np
from typing import List, Union, Optional, Literal
from sentence_transformers import SentenceTransformer
import torch
import faiss


class EmbeddingModel:
    """Generate embeddings using sentence transformers with optimized FAISS indexing"""
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        index_type: Literal["flat", "ivf", "hnsw", "ivfpq"] = "auto"
    ):
        """
        Initialize embedding model with hybrid FAISS indexing
        
        Args:
            model_name: Name of the sentence transformer model
            device: Device to run on (cpu/cuda)
            batch_size: Batch size for encoding
            index_type: Type of FAISS index to use
                - "flat": Simple flat index (exact search, slow for large datasets)
                - "ivf": IVF index (faster, approximate)
                - "hnsw": HNSW index (excellent speed/precision tradeoff)
                - "ivfpq": IVF with Product Quantization (compressed, very fast)
                - "auto": Automatically choose based on dataset size
        """
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.index_type = index_type
        
        # Load model
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        
        # Move to device if CUDA is available
        if device == "cuda" and torch.cuda.is_available():
            self.model = self.model.to(device)
        elif device == "cuda":
            print("CUDA not available, using CPU")
            self.device = "cpu"
        
        # Cache for embeddings
        self._embedding_cache = {}
        
        # FAISS index (will be created when needed)
        self.faiss_index = None
        self.index_metadata = {
            "num_vectors": 0,
            "dimension": self.get_embedding_dimension(),
            "index_type": None
        }
    
    def _create_faiss_index(
        self, 
        dimension: int, 
        num_vectors: int,
        index_type: Optional[str] = None
    ) -> faiss.Index:
        """
        Create optimized FAISS index based on dataset size
        
        Args:
            dimension: Embedding dimension
            num_vectors: Number of vectors to index
            index_type: Force specific index type (optional)
            
        Returns:
            FAISS index
        """
        if index_type is None:
            index_type = self.index_type
        
        # Auto-select index type based on dataset size
        if index_type == "auto":
            if num_vectors < 1000:
                index_type = "flat"
            elif num_vectors < 100000:
                index_type = "ivf"
            elif num_vectors < 1000000:
                index_type = "hnsw"
            else:
                index_type = "ivfpq"
        
        print(f"Creating FAISS index: {index_type.upper()} for {num_vectors} vectors")
        
        # Create index based on type
        if index_type == "flat":
            # Simple flat index - exact search
            index = faiss.IndexFlatL2(dimension)
            
        elif index_type == "ivf":
            # IVF (Inverted File Index) - approximate search
            # nlist: number of clusters (typically sqrt(N) to 4*sqrt(N))
            nlist = min(int(4 * np.sqrt(num_vectors)), num_vectors // 10)
            nlist = max(nlist, 10)  # At least 10 clusters
            
            quantizer = faiss.IndexFlatL2(dimension)
            index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)
            
            # Set search parameters (nprobe: number of clusters to search)
            index.nprobe = min(10, nlist)
            
            print(f"  └─ IVF with {nlist} clusters, nprobe={index.nprobe}")
            
        elif index_type == "hnsw":
            # HNSW (Hierarchical Navigable Small World) - excellent speed/precision
            # M: number of connections per layer (typically 16-64)
            M = 32
            index = faiss.IndexHNSWFlat(dimension, M)
            
            # efConstruction: controls index quality (higher = better but slower)
            index.hnsw.efConstruction = 200
            
            # efSearch: controls search quality (can be adjusted at search time)
            index.hnsw.efSearch = 128
            
            print(f"  └─ HNSW with M={M}, efConstruction=200, efSearch=128")
            
        elif index_type == "ivfpq":
            # IVF + Product Quantization - compressed index for large datasets
            nlist = min(int(4 * np.sqrt(num_vectors)), num_vectors // 10)
            nlist = max(nlist, 10)
            
            # m: number of subquantizers (must divide dimension evenly)
            # nbits: bits per subquantizer (typically 8)
            m = 8  # number of subquantizers
            nbits = 8
            
            quantizer = faiss.IndexFlatL2(dimension)
            index = faiss.IndexIVFPQ(quantizer, dimension, nlist, m, nbits)
            index.nprobe = min(10, nlist)
            
            print(f"  └─ IVFPQ with {nlist} clusters, m={m}, nbits={nbits}")
            
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        self.index_metadata["index_type"] = index_type
        return index
    
    def build_index(
        self, 
        embeddings: np.ndarray,
        index_type: Optional[str] = None,
        train_size: Optional[int] = None
    ):
        """
        Build FAISS index from embeddings
        
        Args:
            embeddings: Array of embeddings (n_samples, dimension)
            index_type: Override default index type
            train_size: Number of samples to use for training (for IVF/IVFPQ)
        """
        num_vectors = len(embeddings)
        dimension = embeddings.shape[1]
        
        # Create index
        self.faiss_index = self._create_faiss_index(dimension, num_vectors, index_type)
        
        # Train index if needed (IVF and IVFPQ require training)
        if isinstance(self.faiss_index, (faiss.IndexIVFFlat, faiss.IndexIVFPQ)):
            print("Training index...")
            
            # Use subset for training if dataset is large
            if train_size and train_size < num_vectors:
                train_indices = np.random.choice(num_vectors, train_size, replace=False)
                train_data = embeddings[train_indices]
            else:
                train_data = embeddings
            
            self.faiss_index.train(train_data.astype('float32'))
            print("Training complete")
        
        # Add vectors to index
        print(f"Adding {num_vectors} vectors to index...")
        self.faiss_index.add(embeddings.astype('float32'))
        
        self.index_metadata["num_vectors"] = num_vectors
        self.index_metadata["dimension"] = dimension
        
        print(f"✓ Index built successfully: {num_vectors} vectors indexed")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5,
        nprobe: Optional[int] = None,
        ef_search: Optional[int] = None
    ) -> tuple:
        """
        Search for similar vectors in FAISS index
        
        Args:
            query_embedding: Query embedding vector
            k: Number of nearest neighbors to return
            nprobe: Number of clusters to search (for IVF indices)
            ef_search: Search parameter for HNSW
            
        Returns:
            Tuple of (distances, indices)
        """
        if self.faiss_index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Adjust search parameters if provided
        if nprobe and isinstance(self.faiss_index, (faiss.IndexIVFFlat, faiss.IndexIVFPQ)):
            self.faiss_index.nprobe = nprobe
        
        if ef_search and isinstance(self.faiss_index, faiss.IndexHNSWFlat):
            self.faiss_index.hnsw.efSearch = ef_search
        
        # Ensure query is 2D array
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Search
        distances, indices = self.faiss_index.search(
            query_embedding.astype('float32'), 
            k
        )
        
        return distances, indices
    
    def add_vectors(self, new_embeddings: np.ndarray):
        """
        Add new vectors to existing index (incremental indexing)
        
        Args:
            new_embeddings: New embeddings to add
        """
        if self.faiss_index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # For IVF indices, may need to retrain if adding many vectors
        if isinstance(self.faiss_index, (faiss.IndexIVFFlat, faiss.IndexIVFPQ)):
            current_size = self.index_metadata["num_vectors"]
            new_size = current_size + len(new_embeddings)
            
            # If index grows significantly, consider rebuilding
            if new_size > current_size * 1.5:
                print("⚠ Index size increased significantly. Consider rebuilding for optimal performance.")
        
        self.faiss_index.add(new_embeddings.astype('float32'))
        self.index_metadata["num_vectors"] += len(new_embeddings)
        
        print(f"✓ Added {len(new_embeddings)} vectors. Total: {self.index_metadata['num_vectors']}")
    
    def save_index(self, path: str):
        """Save FAISS index to disk"""
        if self.faiss_index is None:
            raise ValueError("No index to save")
        
        faiss.write_index(self.faiss_index, path)
        print(f"✓ Index saved to {path}")
    
    def load_index(self, path: str):
        """Load FAISS index from disk"""
        self.faiss_index = faiss.read_index(path)
        
        # Update metadata
        self.index_metadata["num_vectors"] = self.faiss_index.ntotal
        
        # Detect index type
        if isinstance(self.faiss_index, faiss.IndexFlatL2):
            self.index_metadata["index_type"] = "flat"
        elif isinstance(self.faiss_index, faiss.IndexIVFFlat):
            self.index_metadata["index_type"] = "ivf"
        elif isinstance(self.faiss_index, faiss.IndexHNSWFlat):
            self.index_metadata["index_type"] = "hnsw"
        elif isinstance(self.faiss_index, faiss.IndexIVFPQ):
            self.index_metadata["index_type"] = "ivfpq"
        
        print(f"✓ Index loaded: {self.index_metadata['index_type'].upper()} with {self.index_metadata['num_vectors']} vectors")
    
    def get_index_stats(self) -> dict:
        """Get statistics about the current index"""
        return {
            "index_type": self.index_metadata["index_type"],
            "num_vectors": self.index_metadata["num_vectors"],
            "dimension": self.index_metadata["dimension"],
            "is_trained": self.faiss_index.is_trained if self.faiss_index else None,
            "cache_size": len(self._embedding_cache)
        }
    
    # Original methods (preserved for compatibility)
    
    def embed(
        self,
        texts: Union[str, List[str]],
        use_cache: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for text(s)
        
        Args:
            texts: Single text or list of texts
            use_cache: Whether to use cached embeddings
            
        Returns:
            Numpy array of embeddings
        """
        # Convert single text to list
        if isinstance(texts, str):
            texts = [texts]
            single_input = True
        else:
            single_input = False
        
        # Check cache
        if use_cache:
            uncached_texts = []
            cached_embeddings = []
            cached_indices = []
            
            for i, text in enumerate(texts):
                if text in self._embedding_cache:
                    cached_embeddings.append(self._embedding_cache[text])
                    cached_indices.append(i)
                else:
                    uncached_texts.append(text)
            
            # If all texts are cached, return cached embeddings
            if not uncached_texts:
                embeddings = np.array(cached_embeddings)
                return embeddings[0] if single_input else embeddings
        else:
            uncached_texts = texts
            cached_embeddings = []
            cached_indices = []
        
        # Generate embeddings for uncached texts
        if uncached_texts:
            new_embeddings = self.model.encode(
                uncached_texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            
            # Cache new embeddings
            if use_cache:
                for text, embedding in zip(uncached_texts, new_embeddings):
                    self._embedding_cache[text] = embedding
        else:
            new_embeddings = np.array([])
        
        # Combine cached and new embeddings in correct order
        if cached_embeddings:
            all_embeddings = np.zeros((len(texts), new_embeddings.shape[1] if len(new_embeddings) > 0 else len(cached_embeddings[0])))
            
            # Place cached embeddings
            for i, embedding in zip(cached_indices, cached_embeddings):
                all_embeddings[i] = embedding
            
            # Place new embeddings
            uncached_idx = 0
            for i in range(len(texts)):
                if i not in cached_indices:
                    all_embeddings[i] = new_embeddings[uncached_idx]
                    uncached_idx += 1
            
            embeddings = all_embeddings
        else:
            embeddings = new_embeddings
        
        # Return single embedding if single input
        return embeddings[0] if single_input else embeddings
    
    def embed_batch(
        self,
        texts: List[str],
        batch_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Generate embeddings in batches
        
        Args:
            texts: List of texts
            batch_size: Override default batch size
            
        Returns:
            Numpy array of embeddings
        """
        batch_size = batch_size or self.batch_size
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        return self.model.get_sentence_embedding_dimension()
    
    def clear_cache(self):
        """Clear the embedding cache"""
        self._embedding_cache.clear()
    
    def cache_size(self) -> int:
        """Get the number of cached embeddings"""
        return len(self._embedding_cache)