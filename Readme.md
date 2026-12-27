On-Device Academic & Enterprise Document Assistant (qwen2.5:3b + Local RAG)

A 100% offline, privacy-first Question-Answering assistant built with a 3.09B parameter small language model (qwen2.5:3b) via Ollama, sentence-transformers, and FAISS. Designed for air-gapped university campuses (Coding Pro) and on-device enterprise workflows (PlantoOS / Medhara)—zero cloud APIs, zero data leakage, and verifiable page-level citations for every answer.

Quick Start (Run Locally in Under 10 Minutes)


1. Prerequisites

• Python 3.10+
• Ollama installed locally

2. Pull the Local Model (<4B Parameters) & Install Dependencies

bash
ollama pull qwen2.5:3b
git clone https://github.com/Ajayvir518/planto-ondevice-rag-assistant
cd planto-ondevice-rag-assistant
pip install -r requirements.txt
Use code with caution.

3. Run the Interactive Assistant

Ensure aicte_aids_curriculum.pdf (157 pages) is in the root directory, then run:
bash
python assistant.py
Use code with caution.

4. Reproduce the 25-Question Evaluation & Ablation Study

bash
python evaluate.py
Use code with caution.
This exports evaluation_results.csv (all 50 runs) and ablation_summary.csv.

Architecture Overview

1. PDF Ingestion & Page Metadata (PyMuPDF): Extracts text page-by-page across the 157-page AICTE B.Tech AI & Data Science Model Curriculum, tagging each chunk with its exact source page number.
2. Local Dense Retrieval (all-MiniLM-L6-v2 + FAISS): Encodes chunks into 384-dimensional normalized vectors and performs fast local inner-product similarity search (top_k=3).
3. Grounded Generation (Ollama / qwen2.5:3b): Runs locally at temperature=0.1, synthesizing answers strictly from retrieved snippets and printing [Page X] citations alongside raw source passages.

Evaluation & Ablation Results (25-Question Benchmark)

Tested across 25 hand-crafted questions: 10 Easy (single-page lookups), 10 Hard (multi-page synthesis & table comparisons), and 5 Out-of-Scope traps (not in document).

Configuration	Accuracy (%)	Avg Response Time (s)	Peak Python RAM (MB)	Hallucinations (Out of 5)
Baseline (chunk_size=350, standard prompt)
	72.0% (18/25)	6.68s (1.92s warm)	674.7 MB	1 / 5
Experiment 2 (chunk_size=650, strict refusal prompt)
	64.0% (16/25)	1.88s	766.9 MB	0 / 5

Evaluation & Ablation Results (25-Question Benchmark)Export to Sheets
Note: Ollama model weights (qwen2.5:3b, ~1.9 GB) run in a separate local background process (~2.1 GB VRAM/RAM footprint) alongside the ~675–767 MB Python retrieval process.

Key Ablation Takeaway (Precision vs. Recall Trade-off)

• Zero Hallucinations Achieved: Switching to a strict refusal prompt eliminated the baseline hallucination on Q24 (where the baseline guessed an internship stipend not present in the PDF), dropping hallucinations from 20% (1/5) to 0% (0/5) and cutting average latency to 1.88s.
• Over-Refusal Side Effect: Larger chunks (650 chars) diluted dense embedding similarity on compact table rows (causing Q4, Q10, and Q20 to miss the top-3 retrieval window and trigger strict refusal).

Top 3 Failure Modes & What I Would Fix Next

1. Failure Mode 1: Dense Embedding Dilution on Compact Tables (Q2, Q6, Q9)
	• What happened: Queries asking for exact course codes (PC208, PC305) or committee member names (Prof. Anil D. Sahasrabudhe) occasionally missed the top_k=3 retrieval cutoff because short table rows share low semantic overlap with natural-language questions.
	• Next Fix: Implement Hybrid Retrieval (BM25 lexical search + FAISS dense vectors) with Reciprocal Rank Fusion (RRF) so exact course codes and proper nouns match deterministically.
2. Failure Mode 2: Multi-Page Table Synthesis (Q11, Q14)
	• What happened: Comparing Semester III (p. 25) vs. Semester VIII (p. 27) weekly hours and credits required stitching two distant tables; top_k=3 retrieved one semester table while missing the other.
	• Next Fix: Add table-aware markdown parsing (pdfplumber / PyMuPDF table extraction) and increase retrieval to top_k=6 with a lightweight local cross-encoder reranker.
3. Failure Mode 3: Cold-Start Latency Spike (Q1 = 107.9s vs. 1.88s Warm)
	• What happened: The first query incurred model weight loading overhead into system RAM before inference began.
	• Next Fix: Pre-warm the qwen2.5:3b model context at startup (keep_alive ping) so user-facing queries consistently stay under 2 seconds—matching PlantoOS's instant-boot runtime experience.
