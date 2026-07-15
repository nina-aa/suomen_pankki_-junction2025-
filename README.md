# RAG Pipeline for Liquidity Risk Regulation Analysis

A Retrieval-Augmented Generation (RAG) pipeline that semantically searches financial regulations and uses an LLM to surface **contradictions** and **overlaps** in liquidity risk requirements — the kind of cross-document inconsistency that's easy to miss when reading regulations one at a time.

**Stack:** LangChain · FAISS (vector search) · OpenAI `text-embedding-3-small` embeddings · Google Gemini 2.5 Flash (LLM analysis)

## How it works

1. **Define the query.** Gemini writes a short definition of "liquidity risk" (mentioning LCR, NSFR, liquid assets, etc.) to use as the search query — this avoids having to hand-write keyword lists.
2. **Load and chunk source documents.** All JSON files in `EN1/` (regulation text, pre-split into `pages` → `paragraphs`) are loaded and split into ~500-character chunks with `langchain`'s `RecursiveCharacterTextSplitter`.
3. **Embed and index.** Each chunk is embedded with OpenAI's `text-embedding-3-small` and stored in a FAISS vector index.
4. **Retrieve.** The liquidity risk definition from step 1 is used to search the index; the top matching chunks (above a similarity threshold) are kept.
5. **Analyze.** The retrieved chunks are sent to Gemini 2.5 Flash, which is asked to extract concrete requirements, and flag contradictions or overlaps between the different source documents.
6. **Output.** Requirements, contradictions, overlaps, a summary, and the retrieved chunks (with sources/pages/similarity scores) are written to `liquidity_risk_analysis.json`.

See [`example_output.json`](example_output.json) for a real run's output — no need to clone or run anything to see what this has produced.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-openai-api-key-here
GOOGLE_API_KEY=your-google-api-key-here
```

Replace the placeholder values with your actual API keys.

## Usage

Run the pipeline:
```bash
python rag_pipeline.py
```

## Configuration

You can adjust these parameters in `rag_pipeline.py`:
- `SIMILARITY_THRESHOLD`: Minimum similarity score for chunks (default: 0.7)
- `TOP_K`: Number of top chunks to retrieve (default: 7)
- `CHUNK_SIZE`: Size of text chunks (default: 500)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 100)

## Output

The pipeline generates:
- Console output with the liquidity risk definition, retrieved chunks, and analysis
- `liquidity_risk_analysis.json`: Structured JSON file with contradictions, overlaps, and summary

