"""PostgreSQL connection and schema setup for the insurance RAG pipeline.

Initializes the `pgvector` extension and creates three tables:
- `chunks`: Stores policy text, metadata, a vector embedding (EMBED_DIM dims), and a
  generated Norwegian `tsvector` (stemmed keywords). Uses two indexes for
  hybrid search (keyword search + semantic search + their ranking):
    - GIN (Generalized Inverted Index): Maps each Norwegian word to the chunk
      IDs containing it for fast exact/keyword matching.
    - HNSW (Hierarchical Navigable Small World): Graph-based approximate nearest
      neighbor index for fast semantic similarity search over vector embeddings.
- `eval_logs`: Stores evaluation runs: citations, retrieved pages, latency, token counts, and LLM-judge scores.
- `user_feedback`: Stores thumbs-up/down ratings; `source` is `real` (API) or `simulated`.
- `api_usage`: Paid API requests per day, for the daily limit of the deployed API (step 17).
"""

import os
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from src.llm import EMBED_DIM

load_dotenv()

def get_conn():
    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
    try:
        register_vector(conn)
    except Exception:
        conn.close()
        raise
    return conn

def init_schema():
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.execute(f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id SERIAL PRIMARY KEY,
            doc_name TEXT NOT NULL,
            page_number INT NOT NULL,
            chunk_index INT NOT NULL,
            content TEXT NOT NULL,
            content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('norwegian', content)) STORED,
            embedding vector({EMBED_DIM}) NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (content_tsv);
        CREATE INDEX IF NOT EXISTS idx_chunks_vec ON chunks USING hnsw (embedding vector_cosine_ops);

        CREATE TABLE IF NOT EXISTS eval_logs (
            id SERIAL PRIMARY KEY,
            created_at TIMESTAMPTZ DEFAULT now(),
            pipeline_version TEXT NOT NULL,
            question TEXT NOT NULL,
            expected_source TEXT,
            answer TEXT NOT NULL,
            citations JSONB,
            faithfulness_score FLOAT,
            relevance_score FLOAT,
            judge_reason TEXT,
            latency_ms INT
        );

        CREATE TABLE IF NOT EXISTS user_feedback (
            id SERIAL PRIMARY KEY,
            created_at TIMESTAMPTZ DEFAULT now(),
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            rating INT NOT NULL CHECK (rating IN (-1, 1)),
            comment TEXT
        );

        -- Step 17: paid API requests per day (/ask, /ask/agent), checked against DAILY_LIMIT.
        CREATE TABLE IF NOT EXISTS api_usage (
            day DATE PRIMARY KEY,
            requests INT NOT NULL
        );
        -- Added later, so older databases get these through ALTER.
        ALTER TABLE eval_logs
            ADD COLUMN IF NOT EXISTS retrieved JSONB,
            ADD COLUMN IF NOT EXISTS retrieval_hit BOOLEAN,
            ADD COLUMN IF NOT EXISTS input_tokens INT,
            ADD COLUMN IF NOT EXISTS output_tokens INT;
        ALTER TABLE chunks
            ADD COLUMN IF NOT EXISTS sources JSONB NOT NULL DEFAULT '[]',
            ADD COLUMN IF NOT EXISTS context TEXT;  -- step 7; NULL means search sees the content alone
        -- Existing user_feedback rows count as real.
        ALTER TABLE user_feedback
            ADD COLUMN IF NOT EXISTS source TEXT NOT NULL DEFAULT 'real'
            CHECK (source IN ('real', 'simulated'));
        """)
    print("Schema initialized.")

if __name__ == "__main__":
    init_schema()