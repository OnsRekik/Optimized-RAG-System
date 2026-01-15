"""I optimized the generation module across three key aspects:
1. Smart context management with lexical re-ranking and intelligent truncation that preserves relevant sentences.
2. Advanced prompt engineering using three strategies: Basic, Detailed (with source citations), 
and Chain-of-Thought for complex questions.
3. Automated confidence scoring (0-1) based on source relevance, answer length, and uncertainty markers 
to alert users when answers may be unreliable."""

from typing import List, Dict, Optional, Literal
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
import torch
import re


class OptimizedAnswerGenerator:
    """Generate answers using LLMs with optimized prompting and context management"""
    
    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        max_length: int = 512,
        temperature: float = 0.7,
        use_openai: bool = False,
        openai_api_key: Optional[str] = None,
        prompt_strategy: Literal["basic", "detailed", "chain_of_thought"] = "detailed"
    ):
        """
        Initialize optimized answer generator
        
        Args:
            model_name: Name of the LLM model
            max_length: Maximum length of generated answer
            temperature: Temperature for generation (0.0-1.0)
            use_openai: Whether to use OpenAI API
            openai_api_key: OpenAI API key
            prompt_strategy: Prompting strategy (basic, detailed, chain_of_thought)
        """
        self.model_name = model_name
        self.max_length = max_length
        self.temperature = temperature
        self.use_openai = use_openai
        self.prompt_strategy = prompt_strategy
        
        if use_openai:
            if not openai_api_key:
                raise ValueError("OpenAI API key required when use_openai=True")
            
            try:
                import openai
                self.openai = openai
                self.openai.api_key = openai_api_key
                print("✓ Using OpenAI API for generation")
            except ImportError:
                raise ImportError(
                    "openai package required for OpenAI support. "
                    "Install it with: pip install openai"
                )
        else:
            # Load local model
            print(f"Loading generation model: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Determine model type (seq2seq vs causal LM)
            if "t5" in model_name.lower() or "flan" in model_name.lower():
                self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
                self.model_type = "seq2seq"
            else:
                self.model = AutoModelForCausalLM.from_pretrained(model_name)
                self.model_type = "causal"
            
            # Move to GPU if available
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = self.model.to(self.device)
            print(f"✓ Model loaded on {self.device} (type: {self.model_type})")
    
    def generate(
        self,
        query: str,
        context_chunks: List[Dict],
        max_context_length: int = 2000,
        include_scores: bool = True,
        rerank_context: bool = True
    ) -> Dict:
        """
        Generate answer based on query and retrieved context with optimization
        
        Args:
            query: User query
            context_chunks: List of retrieved chunks with metadata
            max_context_length: Maximum length of context to use
            include_scores: Include relevance scores in sources
            rerank_context: Re-rank context by relevance before generation
            
        Returns:
            Dict with answer, sources, and metadata
        """
        if not context_chunks:
            return self._generate_without_context(query)
        
        # Re-rank context if needed (already done in retrieval, but can refine)
        if rerank_context:
            context_chunks = self._rerank_by_query_overlap(query, context_chunks)
        
        # Format context with intelligent chunking
        context = self._format_context_optimized(
            context_chunks, 
            max_context_length,
            query
        )
        
        # Create optimized prompt based on strategy
        prompt = self._create_optimized_prompt(query, context, context_chunks)
        
        # Generate answer
        if self.use_openai:
            answer = self._generate_openai(prompt, context_chunks)
        else:
            answer = self._generate_local(prompt)
        
        # Post-process answer
        answer = self._post_process_answer(answer, query)
        
        # Prepare comprehensive response
        response = {
            'answer': answer,
            'query': query,
            'num_sources': len(context_chunks),
            'confidence': self._estimate_confidence(answer, context_chunks),
            'sources': self._format_sources(context_chunks, include_scores)
        }
        
        return response
    
    def _rerank_by_query_overlap(
        self,
        query: str,
        chunks: List[Dict]
    ) -> List[Dict]:
        """
        Re-rank chunks by lexical overlap with query (boost relevant chunks)
        
        Args:
            query: User query
            chunks: List of chunks
            
        Returns:
            Re-ranked chunks
        """
        query_words = set(query.lower().split())
        
        for chunk in chunks:
            chunk_words = set(chunk['chunk'].lower().split())
            overlap = len(query_words & chunk_words)
            
            # Boost score based on overlap
            original_score = chunk.get('score', 0.5)
            overlap_boost = min(overlap * 0.05, 0.2)  # Max 20% boost
            chunk['adjusted_score'] = min(original_score + overlap_boost, 1.0)
        
        # Sort by adjusted score
        chunks.sort(key=lambda x: x.get('adjusted_score', x.get('score', 0)), reverse=True)
        
        return chunks
    
    def _format_context_optimized(
        self,
        chunks: List[Dict],
        max_length: int,
        query: str
    ) -> str:
        """
        Intelligently format context with query-aware truncation
        
        Args:
            chunks: List of chunk dicts
            max_length: Maximum context length
            query: User query (for smart truncation)
            
        Returns:
            Formatted context string
        """
        context_parts = []
        current_length = 0
        query_words = set(query.lower().split())
        
        for i, chunk in enumerate(chunks):
            chunk_text = chunk['chunk']
            
            # If we're running out of space, truncate intelligently
            if current_length + len(chunk_text) > max_length:
                remaining = max_length - current_length
                
                if remaining > 100:  # Only include if significant space left
                    # Try to keep sentences with query terms
                    truncated = self._smart_truncate(chunk_text, remaining, query_words)
                    if truncated:
                        score = chunk.get('score', 0.0)
                        context_parts.append(
                            f"[Source {i+1}] (relevance: {score:.2f})\n{truncated}"
                        )
                break
            
            # Include full chunk
            score = chunk.get('score', 0.0)
            context_parts.append(
                f"[Source {i+1}] (relevance: {score:.2f})\n{chunk_text}"
            )
            current_length += len(chunk_text)
        
        return "\n\n".join(context_parts)
    
    def _smart_truncate(
        self,
        text: str,
        max_length: int,
        query_words: set
    ) -> str:
        """
        Truncate text while preserving sentences with query terms
        
        Args:
            text: Text to truncate
            max_length: Maximum length
            query_words: Set of query words
            
        Returns:
            Truncated text
        """
        sentences = re.split(r'[.!?]+', text)
        result = []
        current_len = 0
        
        # Prioritize sentences with query words
        scored_sentences = []
        for sent in sentences:
            if not sent.strip():
                continue
            sent_words = set(sent.lower().split())
            overlap = len(query_words & sent_words)
            scored_sentences.append((sent.strip(), overlap))
        
        # Sort by overlap (descending)
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        
        # Build truncated text
        for sent, _ in scored_sentences:
            if current_len + len(sent) + 2 <= max_length:
                result.append(sent)
                current_len += len(sent) + 2
            else:
                break
        
        return ". ".join(result) + "." if result else text[:max_length]
    
    def _create_optimized_prompt(
        self,
        query: str,
        context: str,
        chunks: List[Dict]
    ) -> str:
        """
        Create optimized prompt based on strategy
        
        Args:
            query: User query
            context: Formatted context
            chunks: Original chunks (for metadata)
            
        Returns:
            Optimized prompt
        """
        if self.prompt_strategy == "basic":
            return self._create_basic_prompt(query, context)
        elif self.prompt_strategy == "detailed":
            return self._create_detailed_prompt(query, context, chunks)
        elif self.prompt_strategy == "chain_of_thought":
            return self._create_cot_prompt(query, context)
        else:
            return self._create_basic_prompt(query, context)
    
    def _create_basic_prompt(self, query: str, context: str) -> str:
        """Basic prompt template"""
        if not context:
            return f"Question: {query}\n\nAnswer:"
        
        return f"""Answer the question based on the context below.

Context:
{context}

Question: {query}

Answer:"""
    
    def _create_detailed_prompt(
        self,
        query: str,
        context: str,
        chunks: List[Dict]
    ) -> str:
        """Detailed prompt with instructions"""
        avg_score = sum(c.get('score', 0) for c in chunks) / len(chunks) if chunks else 0
        
        return f"""You are a helpful AI assistant. Answer the question based on the provided context sources.

Instructions:
- Provide a clear, concise answer based on the context
- If the context doesn't contain the answer, say "I cannot find this information in the provided sources"
- Cite relevant source numbers [Source X] when making claims
- Be factual and avoid speculation

Context (average relevance: {avg_score:.2f}):
{context}

Question: {query}

Answer:"""
    
    def _create_cot_prompt(self, query: str, context: str) -> str:
        """Chain-of-thought prompt for reasoning"""
        return f"""Answer the question step by step based on the context.

Context:
{context}

Question: {query}

Let's approach this systematically:
1. First, identify the relevant information in the context
2. Then, reason through the answer
3. Finally, provide a clear conclusion

Answer:"""
    
    def _generate_local(self, prompt: str) -> str:
        """
        Generate answer using local model with optimized parameters
        
        Args:
            prompt: Input prompt
            
        Returns:
            Generated answer
        """
        # Tokenize with appropriate settings
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=1024,
            truncation=True,
            padding=True
        ).to(self.device)
        
        # Adjust generation parameters based on temperature
        do_sample = self.temperature > 0.0
        
        # Generate with optimized parameters
        with torch.no_grad():
            if self.model_type == "seq2seq":
                outputs = self.model.generate(
                    **inputs,
                    max_length=self.max_length,
                    temperature=self.temperature if do_sample else 1.0,
                    do_sample=do_sample,
                    top_p=0.9,
                    top_k=50,
                    num_beams=4 if not do_sample else 1,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                    num_return_sequences=1
                )
            else:  # causal LM
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_length,
                    temperature=self.temperature if do_sample else 1.0,
                    do_sample=do_sample,
                    top_p=0.9,
                    top_k=50,
                    pad_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1
                )
        
        # Decode
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # For causal models, remove the prompt from output
        if self.model_type == "causal":
            answer = answer[len(prompt):].strip()
        
        return answer.strip()
    
    def _generate_openai(
        self,
        prompt: str,
        chunks: List[Dict]
    ) -> str:
        """
        Generate answer using OpenAI API with optimized settings
        
        Args:
            prompt: Input prompt
            chunks: Context chunks (for adaptive model selection)
            
        Returns:
            Generated answer
        """
        try:
            # Select model based on complexity
            avg_score = sum(c.get('score', 0) for c in chunks) / len(chunks) if chunks else 0
            
            # Use better model if context relevance is low
            model = "gpt-4" if avg_score < 0.6 else "gpt-3.5-turbo"
            
            response = self.openai.ChatCompletion.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based on provided context. Be concise and cite sources when possible."
                    },
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.max_length,
                temperature=self.temperature,
                top_p=0.9,
                frequency_penalty=0.3,  # Reduce repetition
                presence_penalty=0.1
            )
            
            answer = response.choices[0].message.content
            return answer.strip()
        
        except Exception as e:
            return f"Error generating answer: {str(e)}"
    
    def _post_process_answer(self, answer: str, query: str) -> str:
        """
        Post-process generated answer for quality
        
        Args:
            answer: Raw generated answer
            query: Original query
            
        Returns:
            Cleaned answer
        """
        # Remove common artifacts
        answer = answer.strip()
        
        # Remove "Answer:" prefix if present
        if answer.lower().startswith("answer:"):
            answer = answer[7:].strip()
        
        # Remove incomplete sentences at the end
        if answer and not answer[-1] in '.!?':
            last_punct = max(
                answer.rfind('.'),
                answer.rfind('!'),
                answer.rfind('?')
            )
            if last_punct > len(answer) * 0.5:  # Only if more than 50% complete
                answer = answer[:last_punct + 1]
        
        # Capitalize first letter
        if answer and answer[0].islower():
            answer = answer[0].upper() + answer[1:]
        
        return answer
    
    def _estimate_confidence(
        self,
        answer: str,
        chunks: List[Dict]
    ) -> float:
        """
        Estimate confidence in the generated answer
        
        Args:
            answer: Generated answer
            chunks: Context chunks used
            
        Returns:
            Confidence score (0-1)
        """
        if not chunks:
            return 0.3  # Low confidence without context
        
        # Factor 1: Average chunk relevance
        avg_relevance = sum(c.get('score', 0) for c in chunks) / len(chunks)
        
        # Factor 2: Answer length (too short or too long = less confident)
        answer_len = len(answer.split())
        if answer_len < 10:
            length_factor = 0.7
        elif answer_len > 200:
            length_factor = 0.8
        else:
            length_factor = 1.0
        
        # Factor 3: Presence of uncertainty markers
        uncertainty_markers = [
            "i cannot find", "i don't know", "unclear", "uncertain",
            "not specified", "not mentioned", "cannot determine"
        ]
        has_uncertainty = any(marker in answer.lower() for marker in uncertainty_markers)
        uncertainty_factor = 0.5 if has_uncertainty else 1.0
        
        # Combined confidence
        confidence = avg_relevance * length_factor * uncertainty_factor
        
        return min(max(confidence, 0.0), 1.0)
    
    def _format_sources(
        self,
        chunks: List[Dict],
        include_scores: bool
    ) -> List[Dict]:
        """
        Format source information for response
        
        Args:
            chunks: Retrieved chunks
            include_scores: Include relevance scores
            
        Returns:
            Formatted sources list
        """
        sources = []
        for i, chunk in enumerate(chunks):
            source = {
                'source_id': i + 1,
                'chunk_id': chunk['chunk_id'],
                'text_preview': chunk['chunk'][:200] + '...' if len(chunk['chunk']) > 200 else chunk['chunk'],
                'metadata': chunk['metadata']
            }
            
            if include_scores:
                source['relevance_score'] = round(chunk.get('score', 0.0), 3)
                if 'score_breakdown' in chunk:
                    source['score_breakdown'] = chunk['score_breakdown']
            
            sources.append(source)
        
        return sources
    
    def _generate_without_context(self, query: str) -> Dict:
        """
        Generate answer when no context is available
        
        Args:
            query: User query
            
        Returns:
            Response dict
        """
        answer = "I apologize, but I couldn't find any relevant information in the knowledge base to answer your question. Please try rephrasing your question or provide more context."
        
        return {
            'answer': answer,
            'query': query,
            'num_sources': 0,
            'confidence': 0.0,
            'sources': []
        }
    
    def generate_with_followup(
        self,
        query: str,
        context_chunks: List[Dict],
        conversation_history: Optional[List[Dict]] = None
    ) -> Dict:
        """
        Generate answer with conversation context (for multi-turn)
        
        Args:
            query: Current query
            context_chunks: Retrieved chunks
            conversation_history: Previous Q&A pairs
            
        Returns:
            Response dict
        """
        # Build context with history
        if conversation_history:
            history_text = "\n".join([
                f"Previous Q: {turn['query']}\nPrevious A: {turn['answer']}"
                for turn in conversation_history[-2:]  # Last 2 turns
            ])
            context = self._format_context_optimized(context_chunks, 1500, query)
            context = f"{history_text}\n\n{context}"
        else:
            context = self._format_context_optimized(context_chunks, 2000, query)
        
        # Generate
        prompt = self._create_optimized_prompt(query, context, context_chunks)
        
        if self.use_openai:
            answer = self._generate_openai(prompt, context_chunks)
        else:
            answer = self._generate_local(prompt)
        
        answer = self._post_process_answer(answer, query)
        
        return {
            'answer': answer,
            'query': query,
            'num_sources': len(context_chunks),
            'confidence': self._estimate_confidence(answer, context_chunks),
            'sources': self._format_sources(context_chunks, True)
        }
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        return {
            'model_name': self.model_name,
            'model_type': self.model_type if not self.use_openai else 'openai',
            'device': self.device if not self.use_openai else 'api',
            'prompt_strategy': self.prompt_strategy,
            'max_length': self.max_length,
            'temperature': self.temperature
        }