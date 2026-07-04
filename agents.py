# ============================================================
# FILE: agents.py
# PURPOSE: Four specialized agents for Multi-Agent RAG system
#          1. Query Understanding Agent
#          2. Retrieval Agent
#          3. Answer Generation Agent (Gemma 2 9B fp32)
#          4. Verification Agent
# PHASE: 5 - Multi-Agent Orchestration
# ============================================================

import os
import re
import torch
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Compatibility shim for qdrant-client on some Python/protobuf combos where
# grpc enum wrappers do not support PEP 604 unions in annotations.
try:
    from google.protobuf.internal.enum_type_wrapper import EnumTypeWrapper
    EnumTypeWrapper.__or__ = lambda self, other: self
    EnumTypeWrapper.__ror__ = lambda self, other: self
except Exception:
    pass

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from transformers import AutoTokenizer, AutoModelForCausalLM

# ── Load Environment ─────────────────────────────────────────
load_dotenv()


def _clean_env_value(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    if isinstance(value, str):
        return value.split("#")[0].strip()
    return value


HF_TOKEN        = _clean_env_value("HF_TOKEN") or _clean_env_value("hf_token")
QDRANT_URL      = _clean_env_value("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY  = _clean_env_value("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "multi_agent_rag")

# ── Model Config ─────────────────────────────────────────────
EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5"
LLM_MODEL_NAME   = "google/gemma-2-9b-it"
TOP_K_CHUNKS     = 5              # Number of chunks to retrieve per query
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBED_DIMENSION  = 1024
MIN_TOP_RETRIEVAL_SCORE = 0.60
REFUSAL_PHRASES = (
    "could not find",
    "not in the context",
    "no information",
    "does not contain information",
    "does not mention",
    "not enough information",
    "not provided in the context",
)

# ── Device ───────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PAYLOAD_INDEX_FIELDS = ("subject", "source_file")


def ensure_qdrant_payload_indexes(client: QdrantClient):
    """Create the payload indexes used by retrieval and replace-mode updates."""
    from qdrant_client.http.models import PayloadSchemaType

    for field_name in PAYLOAD_INDEX_FIELDS:
        try:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
                wait=True
            )
        except Exception as exc:
            # Older Qdrant deployments may already have the index or return a
            # benign "already exists" error; operations still work in that case.
            print(f"   ⚠️  Payload index setup skipped for '{field_name}': {exc}")


def ensure_qdrant_collection(client: QdrantClient):
    """Create the retrieval collection and payload index when missing."""
    existing = {c.name for c in client.get_collections().collections}
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=EMBED_DIMENSION,
                distance=Distance.COSINE
            )
        )

    ensure_qdrant_payload_indexes(client)


# ============================================================
# MODEL LOADER: Load once, reuse across agents
# Call this in orchestrator.py to initialize all models
# ============================================================
def load_models():
    """
    Loads embedding model and LLM once.
    Returns (embed_model, llm_tokenizer, llm_model, qdrant_client)
    """
    print("\n" + "=" * 60)
    print("  Loading Models — Please wait...")
    print("=" * 60)

    # ── Embedding Model ──────────────────────────────────────
    print(f"\n📦 Loading embedding model: {EMBED_MODEL_NAME}")
    embed_model = SentenceTransformer(
        EMBED_MODEL_NAME,
        token=HF_TOKEN,
        device=DEVICE
    )
    print(f"   ✅ Embedding model ready on {DEVICE}")

    # ── Gemma 2 9B in bf16 ───────────────────────────────────
    # bf16 roughly halves VRAM usage vs fp32 (~18-20GB vs ~36GB+) with
    # negligible quality loss, and opens up much cheaper GPU tiers for
    # deployment (e.g. a single 24GB card instead of needing 40GB+).
    print(f"\n📦 Loading LLM: {LLM_MODEL_NAME} [bf16]")
    print(f"   This may take a few minutes on first load...")

    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL_NAME,
        token=HF_TOKEN
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    llm_model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        token=HF_TOKEN,
        dtype=torch.bfloat16,            # bf16 (also fixes the "torch_dtype is deprecated" warning)
        device_map="auto"                # Auto-distribute across available GPU(s)
    )
    llm_model.eval()                     # Set to inference mode
    print(f"   ✅ LLM ready!")

    # ── Qdrant Client ────────────────────────────────────────
    print(f"\n🔗 Connecting to Qdrant...")
    qdrant_client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY
    )
    ensure_qdrant_collection(qdrant_client)
    print(f"   ✅ Qdrant connected!")

    print("\n✅ All models loaded successfully!")
    print("=" * 60)

    return embed_model, tokenizer, llm_model, qdrant_client


# ============================================================
# AGENT 1: Query Understanding Agent
# PURPOSE: Understand the student query — detect subject,
#          question type, and rewrite for better retrieval
# ============================================================
class QueryUnderstandingAgent:
    """
    Analyzes the incoming student question.
    - Detects which subject it belongs to (DBMS, ML, OS)
    - Classifies question type (definition, explanation, comparison, etc.)
    - Rewrites query for better semantic search
    """

    SUBJECT_KEYWORDS = {
        "DBMS": [
            "database", "sql", "table", "query", "normalization",
            "transaction", "dbms", "relation", "schema", "index",
            "join", "primary key", "foreign key", "acid"
        ],
        "ML": [
            "machine learning", "model", "training", "algorithm",
            "neural network", "classification", "regression", "feature",
            "dataset", "accuracy", "overfitting", "gradient", "python",
            "supervised", "unsupervised", "clustering", "decision tree",
            "reinforcement learning", "q-learning", "q learning",
            "policy gradient", "reward", "markov decision process",
            "mdp", "value function", "actor-critic", "actor critic"
        ],
        "OS": [
            "operating system", "process", "thread", "memory",
            "scheduling", "deadlock", "semaphore", "kernel", "cpu",
            "paging", "segmentation", "file system", "interrupt",
            "virtual memory", "mutex", "concurrency", "ipc"
        ]
    }

    QUESTION_TYPES = {
        "definition"  : ["what is", "define", "what are", "meaning of"],
        "explanation" : ["explain", "how does", "describe", "elaborate"],
        "comparison"  : ["difference between", "compare", "vs", "versus"],
        "example"     : ["example", "give an example", "illustrate"],
        "procedure"   : ["how to", "steps", "process of", "procedure"],
        "reason"      : ["why", "reason", "cause", "purpose of"]
    }

    def run(self, query: str) -> dict:
        """
        Analyzes query and returns structured understanding.
        """
        query_lower = query.lower()

        # ── Detect Subject ───────────────────────────────────
        subject_scores = {}
        for subject, keywords in self.SUBJECT_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in query_lower)
            subject_scores[subject] = score

        detected_subject = max(subject_scores, key=subject_scores.get)
        # If no keywords matched, set to ALL (search across all subjects)
        if subject_scores[detected_subject] == 0:
            detected_subject = "ALL"

        # ── Detect Question Type ─────────────────────────────
        detected_type = "general"
        for qtype, patterns in self.QUESTION_TYPES.items():
            if any(p in query_lower for p in patterns):
                detected_type = qtype
                break

        # ── Rewrite Query for Better Retrieval ───────────────
        focus_topic = self._extract_focus_topic(query_lower)
        # Add subject context to improve embedding search
        if detected_type == "definition" and focus_topic:
            if detected_subject != "ALL":
                rewritten_query = f"{detected_subject} definition of {focus_topic}"
            else:
                rewritten_query = f"definition of {focus_topic}"
        elif detected_subject != "ALL":
            rewritten_query = f"{detected_subject} concept: {query}"
        else:
            rewritten_query = query

        result = {
            "original_query"  : query,
            "rewritten_query" : rewritten_query,
            "detected_subject": detected_subject,
            "question_type"   : detected_type,
            "subject_scores"  : subject_scores,
            "focus_topic"     : focus_topic
        }

        print(f"\n🧠 [Query Agent] Subject: {detected_subject} | Type: {detected_type}")
        print(f"   Rewritten: {rewritten_query}")

        return result

    def _extract_focus_topic(self, query_lower: str) -> str:
        topic = query_lower
        replacements = [
            "what is", "what are", "define", "explain", "describe",
            "meaning of", "difference between", "compare", "vs", "versus",
            "its types", "their types", "its type", "types of", "type of",
            "and its types", "and their types", "?"
        ]
        for phrase in replacements:
            topic = topic.replace(phrase, " ")
        topic = re.sub(r"\s+", " ", topic).strip(" .,:;!-")
        return topic


# ============================================================
# AGENT 2: Retrieval Agent
# PURPOSE: Fetch the most relevant chunks from Qdrant
#          using semantic similarity search
# ============================================================
class RetrievalAgent:
    """
    Retrieves top-K relevant chunks from Qdrant vector DB.
    Uses BAAI/bge-large-en-v1.5 embeddings for semantic search.
    Optionally filters by subject for focused retrieval.
    """

    def __init__(self, embed_model: SentenceTransformer, qdrant_client: QdrantClient):
        self.embed_model   = embed_model
        self.qdrant_client = qdrant_client

    def _query_terms(self, *values: str) -> list[str]:
        stop_words = {
            "what", "is", "are", "the", "a", "an", "and", "or", "of", "to",
            "in", "for", "with", "explain", "define", "meaning", "concept",
            "types", "type", "its", "their", "dbms", "ml", "os"
        }
        terms = []
        for value in values:
            for token in re.findall(r"[a-z0-9]+", value.lower()):
                if len(token) > 2 and token not in stop_words:
                    terms.append(token)
        return list(dict.fromkeys(terms))

    def _looks_like_noise(self, text: str) -> bool:
        text_lower = text.lower()
        noise_markers = [
            "contents", "review questions", "subject index", "references",
            "listing ", "http://", "www.", "chapter ", "figure ",
            "output of example", "index ", "in proc.", "transactions on",
        ]
        marker_hits = sum(marker in text_lower for marker in noise_markers)
        return marker_hits >= 2

    def _definition_bonus(self, text: str, query_terms: list[str], question_type: str) -> float:
        if question_type != "definition":
            return 0.0

        text_lower = text.lower()
        bonus = 0.0
        if any(term in text_lower for term in query_terms):
            bonus += 0.05
        definition_markers = [
            " is ", " refers to ", " is called ", " is defined as ",
            " can be defined as ", " means "
        ]
        if any(marker in text_lower for marker in definition_markers):
            bonus += 0.06
        return bonus

    def _rerank_chunks(
        self,
        chunks: list[dict],
        original_query: str,
        rewritten_query: str,
        question_type: str,
        top_k: int
    ) -> list[dict]:
        query_terms = self._query_terms(original_query, rewritten_query)
        ranked = []

        for chunk in chunks:
            text = chunk["text"]
            text_lower = text.lower()
            lexical_hits = sum(term in text_lower for term in query_terms)
            score = float(chunk["score"])
            score += min(lexical_hits, 4) * 0.035
            score += self._definition_bonus(text, query_terms, question_type)
            if self._looks_like_noise(text):
                score -= 0.15
            ranked.append((score, lexical_hits, chunk))

        ranked.sort(key=lambda item: (item[0], item[1], item[2]["score"]), reverse=True)
        reranked = []
        for adjusted_score, _, chunk in ranked[:top_k]:
            updated = dict(chunk)
            # Bonuses can push the adjusted score above the raw cosine range;
            # clamp so downstream confidence math (which assumes 0-1 inputs)
            # can never report a confidence over 1.0.
            updated["score"] = round(min(adjusted_score, 1.0), 4)
            reranked.append(updated)
        return reranked

    def run(self, query_result: dict, top_k: int = TOP_K_CHUNKS) -> dict:
        """
        Retrieves relevant chunks based on query understanding result.
        """
        rewritten_query  = query_result["rewritten_query"]
        original_query   = query_result["original_query"]
        detected_subject = query_result["detected_subject"]
        question_type    = query_result.get("question_type", "general")
        candidate_limit  = max(top_k * 3, 12)

        # ── Embed the query ──────────────────────────────────
        query_embedding = self.embed_model.encode(
            BGE_QUERY_PREFIX + rewritten_query,
            normalize_embeddings=True
        )

        # ── Build subject filter if subject detected ─────────
        search_filter = None
        if detected_subject != "ALL":
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="subject",
                        match=MatchValue(value=detected_subject)
                    )
                ]
            )

        # ── Search Qdrant ────────────────────────────────────
        # Newer qdrant-client versions use query_points(); keep a fallback
        # for older versions that still expose search().
        if hasattr(self.qdrant_client, "query_points"):
            results = self.qdrant_client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_embedding.tolist(),
                query_filter=search_filter,
                limit=candidate_limit,
                with_payload=True
            ).points
        else:
            results = self.qdrant_client.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_embedding.tolist(),
                query_filter=search_filter,
                limit=candidate_limit,
                with_payload=True
            )

        # ── Format retrieved chunks ──────────────────────────
        retrieved_chunks = []
        for r in results:
            retrieved_chunks.append({
                "chunk_id"   : r.payload["chunk_id"],
                "subject"    : r.payload["subject"],
                "source_file": r.payload["source_file"],
                "page_range" : r.payload["page_range"],
                "text"       : r.payload["text"],
                "score"      : round(r.score, 4)
            })

        retrieved_chunks = self._rerank_chunks(
            retrieved_chunks,
            original_query=original_query,
            rewritten_query=rewritten_query,
            question_type=question_type,
            top_k=top_k
        )

        print(f"\n🔍 [Retrieval Agent] Retrieved {len(retrieved_chunks)} chunks")
        for i, c in enumerate(retrieved_chunks):
            print(f"   [{i+1}] Score: {c['score']} | {c['subject']} | Pages {c['page_range']}")

        return {
            "query"           : query_result["original_query"],
            "retrieved_chunks": retrieved_chunks,
            "detected_subject": detected_subject
        }


# ============================================================
# AGENT 3: Answer Generation Agent
# PURPOSE: Generate a grounded answer using Gemma 2 9B
#          strictly from the retrieved chunks (no hallucination)
# ============================================================
class AnswerGenerationAgent:
    """
    Generates answers using Gemma 2 9B in fp32.
    Strictly uses retrieved chunks as context.
    Designed to prevent hallucination with explicit prompting.
    """

    def __init__(self, tokenizer, llm_model):
        self.tokenizer = tokenizer
        self.llm_model = llm_model

    def _build_prompt(self, query: str, chunks: list[dict]) -> str:
        """
        Builds a structured prompt for Gemma 2 9B.
        Uses clear instructions to prevent hallucination.
        """
        # Build context from retrieved chunks
        context_parts = []
        for i, chunk in enumerate(chunks):
            context_parts.append(
                f"[Source {i+1} | {chunk['subject']} | "
                f"{chunk['source_file']} | Pages {chunk['page_range']}]\n"
                f"{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""<start_of_turn>user
You are an expert academic assistant for college students studying DBMS, Machine Learning, and Operating Systems.

STRICT INSTRUCTIONS:
- Answer ONLY using the provided context below
- Do NOT use any outside knowledge
- If the answer is not in the context, say "I could not find this in the provided textbook content"
- Be clear, structured and student-friendly
- Cite which source(s) you used in your answer

CONTEXT FROM TEXTBOOKS:
{context}

STUDENT QUESTION:
{query}
<end_of_turn>
        <start_of_turn>model
        """
        return prompt

    def _build_fallback_prompt(
        self,
        query: str,
        detected_subject: str = "ALL",
        question_type: str = "general"
    ) -> str:
        return f"""<start_of_turn>user
You are an expert academic assistant for college students.

The uploaded textbook excerpts were not sufficient to answer this question reliably.
Answer using your general knowledge instead.

STRICT INSTRUCTIONS:
- Be accurate, clear, and student-friendly
- Give a direct answer first
- If the question asks for types, list the major types briefly
- Do not mention uploaded textbooks
- Do not claim to have cited sources

SUBJECT:
{detected_subject}

QUESTION TYPE:
{question_type}

STUDENT QUESTION:
{query}
<end_of_turn>
<start_of_turn>model
"""

    def _generate_text(self, prompt: str, max_new_tokens: int = 512) -> str:
        import time
        print(f"   ⏳ Tokenizing prompt...")
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096
        ).to(DEVICE)
        print(f"   ⏳ Prompt has {inputs['input_ids'].shape[1]} tokens. Starting generation (max {max_new_tokens} new tokens)...")

        start = time.time()
        with torch.no_grad():
            outputs = self.llm_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.2,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id
            )
        elapsed = time.time() - start
        print(f"   ⏳ Generation finished in {elapsed:.1f}s")

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def _looks_like_refusal(self, answer: str) -> bool:
        answer_lower = answer.lower()
        return any(phrase in answer_lower for phrase in REFUSAL_PHRASES)

    def run(self, retrieval_result: dict) -> dict:
        """
        Generates answer from retrieved chunks using Gemma 2 9B.
        """
        query  = retrieval_result["query"]
        chunks = retrieval_result["retrieved_chunks"]
        detected_subject = retrieval_result.get("detected_subject", "ALL")
        question_type = retrieval_result.get("question_type", "general")

        print(f"\n✍️  [Answer Agent] Received query: '{query}' | {len(chunks)} chunks retrieved")

        if not chunks:
            answer = self._generate_text(
                self._build_fallback_prompt(query, detected_subject, question_type),
                max_new_tokens=384
            )
            return {
                "query"      : query,
                "answer"     : answer,
                "chunks"     : [],
                "confidence" : None,
                "answer_mode": "fallback"
            }

        top_score = max(chunk["score"] for chunk in chunks)
        if top_score < MIN_TOP_RETRIEVAL_SCORE:
            answer = self._generate_text(
                self._build_fallback_prompt(query, detected_subject, question_type),
                max_new_tokens=384
            )
            return {
                "query"      : query,
                "answer"     : answer,
                "chunks"     : [],
                "confidence" : None,
                "answer_mode": "fallback"
            }

        # ── Build prompt ─────────────────────────────────────
        prompt = self._build_prompt(query, chunks)

        # ── Generate ─────────────────────────────────────────
        print(f"\n✍️  [Answer Agent] Generating answer with {LLM_MODEL_NAME}...")
        answer = self._generate_text(prompt)

        answer_mode = "grounded"
        if self._looks_like_refusal(answer):
            print(f"   ↪ Grounded answer preview: {answer[:180]}")
            print("   ↪ Grounded answer refused; switching to general LLM fallback.")
            answer = self._generate_text(
                self._build_fallback_prompt(query, detected_subject, question_type),
                max_new_tokens=384
            )
            chunks = []
            answer_mode = "fallback"

        print(f"   ✅ Answer generated ({len(answer.split())} words)")

        return {
            "query"      : query,
            "answer"     : answer,
            "chunks"     : chunks,
            "confidence" : None,    # Will be set by Verification Agent
            "answer_mode": answer_mode
        }


# ============================================================
# AGENT 4: Verification Agent
# PURPOSE: Check answer quality and assign confidence score
#          based on chunk relevance and answer grounding
# ============================================================
class VerificationAgent:
    """
    Verifies the generated answer quality.
    - Checks if answer is grounded in retrieved chunks
    - Assigns confidence score (0.0 - 1.0)
    - Flags potential hallucinations
    """

    def run(self, generation_result: dict) -> dict:
        """
        Verifies answer and returns final result with confidence.
        """
        answer = generation_result["answer"]
        chunks = generation_result["chunks"]
        query  = generation_result["query"]
        answer_mode = generation_result.get("answer_mode", "grounded")

        if not chunks or not answer:
            if answer_mode == "fallback" and answer:
                return {
                    "query"      : query,
                    "answer"     : answer,
                    "chunks"     : [],
                    "confidence" : 0.45,
                    "verdict"    : "MODEL_FALLBACK",
                    "sources"    : [],
                    "answer_mode": answer_mode
                }
            return {**generation_result, "confidence": 0.0, "verdict": "NO_CONTENT"}

        # ── Score 1: Retrieval score average ─────────────────
        avg_retrieval_score = sum(c["score"] for c in chunks) / len(chunks)

        # ── Score 2: Keyword overlap between answer & chunks ─
        answer_words = set(answer.lower().split())
        chunk_words  = set(" ".join(c["text"] for c in chunks).lower().split())
        # Remove common stop words for better signal
        stop_words   = {"the", "a", "an", "is", "it", "in", "of", "to", "and", "or", "for"}
        answer_words -= stop_words
        chunk_words  -= stop_words

        if answer_words:
            overlap_score = len(answer_words & chunk_words) / len(answer_words)
        else:
            overlap_score = 0.0

        # ── Score 3: Check if answer is not a refusal ────────
        is_refusal      = any(p in answer.lower() for p in REFUSAL_PHRASES)
        content_score   = 0.0 if is_refusal else 1.0

        # ── Final Confidence Score (weighted) ────────────────
        confidence = round(
            min(
                1.0,
                (avg_retrieval_score * 0.4) +
                (overlap_score       * 0.4) +
                (content_score       * 0.2)
            ),
            3
        )

        # ── Verdict ──────────────────────────────────────────
        if confidence >= 0.7:
            verdict = "HIGH_CONFIDENCE"
        elif confidence >= 0.5:
            verdict = "MEDIUM_CONFIDENCE"
        elif is_refusal:
            verdict = "NOT_FOUND"
        else:
            verdict = "LOW_CONFIDENCE"

        print(f"\n✅ [Verification Agent]")
        print(f"   Retrieval Score : {avg_retrieval_score:.3f}")
        print(f"   Overlap Score   : {overlap_score:.3f}")
        print(f"   Confidence      : {confidence:.3f} | {verdict}")

        return {
            "query"      : query,
            "answer"     : answer,
            "chunks"     : chunks,
            "confidence" : confidence,
            "verdict"    : verdict,
            "sources"    : [
                {
                    "subject"    : c["subject"],
                    "source_file": c["source_file"],
                    "page_range" : c["page_range"],
                    "score"      : c["score"]
                }
                for c in chunks
            ],
            "answer_mode": answer_mode
        }