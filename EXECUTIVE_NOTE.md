Executive Note: On-Device Document Assistant & Campus AI Scoring

Candidate: Ajayvir Singh | Role: AI and Data Science Intern | City: Ludhiana

1. Tools Used & Where

• Ollama (qwen2.5:3b — 3.09B parameters): Local LLM inference engine running 100% offline on laptop CPU/RAM with zero cloud APIs or external network calls.
• PyMuPDF (fitz): Deterministic PDF text extraction preserving page-level metadata so every retrieved chunk maps back to an exact page number.
• sentence-transformers (all-MiniLM-L6-v2) & FAISS: Local dense vector embeddings and cosine-similarity indexing for fast semantic retrieval over the 157-page AICTE B.Tech AI & Data Science curriculum.
• psutil & pandas: Real-time process memory (RAM) telemetry, per-query latency logging, and structured CSV benchmark generation.
• AI Assistance Disclosure: Used AI assistance (Gemini) to scaffold the FAISS indexing boilerplate, structure the 25-question evaluation benchmark, and refine documentation formatting. All Python scripts, chunking parameters, and ablation tests were executed, debugged, and verified locally on my machine.

2. Time Spent (~4.5 Hours Total)

• 1.5 Hours — Local RAG Pipeline & Citation Engine: Set up Ollama (qwen2.5:3b), built page-aware PDF chunking, and implemented strict grounding prompts with source passage citations.
• 1.5 Hours — 25-Question Evaluation & Ablation Run: Designed 10 easy, 10 hard, and 5 out-of-scope test queries; benchmarked baseline vs. improved chunking/prompting configurations; analyzed top failure modes.
• 1.0 Hour — Private University Scoring Model (Part C): Collected public NIRF, NAAC, intake, and curriculum data across 25 Indian private universities to rank institutional fit for Coding Pro.
• 0.5 Hours — Demo/Pitch Recording & Repository Packaging: Wrote the 10-minute setup README, recorded the 3-minute VC/CTO pitch + 1–2 minute intro video, and organized the public Google Drive folder.

3. Key Benchmark Snapshot (Part B Summary)

• Baseline (chunk_size=350, standard prompt): Accuracy 72.0 % | Avg Latency 6.68 s (1.92s warm) | Peak RAM 674.7 MB | Hallucinations 1/5
• Improved (chunk_size=650, strict refusal prompt): Accuracy 64.0 % | Avg Latency 1.88 s | Peak RAM 766.9 MB | Hallucinations 0/5

4. What I Would Build in Week One at Planto.ai / Reducate.ai

1. Deterministic Lineage & Refusal Guardrails for Medhara / PlantoOS: Integrate chunk-level source lineage and cosine-similarity confidence thresholds so on-device agents running under PlantoOS automatically refuse out-of-scope queries rather than hallucinating on sensitive enterprise or university documents.
2. Automated Local Model Regression Harness: Build a lightweight CI benchmark suite that profiles latency, peak RAM footprint, and retrieval recall across <4B quantized models on standard campus and enterprise laptops before deployment.
3. Turnkey Campus Knowledge Packs for Coding Pro & Vani: Package pre-indexed, offline-ready institutional templates (AICTE/university syllabi, exam rubrics, placement prep banks, and academic FAQs) so universities can deploy private on-device assistants without cloud latency or data leakage.