import time
import psutil
import os
import fitz  # PyMuPDF
import numpy as np
import faiss
import ollama
from sentence_transformers import SentenceTransformer

class LocalDocAssistant:
    def __init__(self, pdf_path: str, model_name: str = "qwen2.5:3b", chunk_size: int = 600, overlap: int = 100):
        self.pdf_path = pdf_path
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.chunks = []
        self.index = None

    def load_and_chunk(self):
        doc = fitz.open(self.pdf_path)
        assert len(doc) >= 40, f"Document has {len(doc)} pages; must be at least 40 pages."
        
        for page_num in range(len(doc)):
            text = doc[page_num].get_text("text").strip()
            if not text:
                continue
            start = 0
            while start < len(text):
                end = start + self.chunk_size
                snippet = text[start:end].replace("\n", " ").strip()
                if len(snippet) > 40:
                    self.chunks.append({
                        "page": page_num + 1,
                        "text": snippet
                    })
                start += (self.chunk_size - self.overlap)

        embeddings = self.embedder.encode([c["text"] for c in self.chunks], convert_to_numpy=True)
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        print(f"[Indexed] {len(doc)} pages -> {len(self.chunks)} chunks (chunk_size={self.chunk_size})")

    def ask(self, question: str, top_k: int = 3, strict_grounding: bool = True):
        start_time = time.time()
        q_emb = self.embedder.encode([question], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        scores, indices = self.index.search(q_emb, top_k)

        retrieved = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1:
                retrieved.append({
                    "page": self.chunks[idx]["page"],
                    "score": float(score),
                    "text": self.chunks[idx]["text"]
                })

        context_block = "\n\n".join(
            [f"[Page {r['page']}]: {r['text']}" for r in retrieved]
        )

        if strict_grounding:
            system_prompt = (
                "You are an on-device academic assistant. Answer the question using ONLY the provided context. "
                "Always cite the exact [Page X] number for every fact. "
                "If the answer is not explicitly present in the context, reply strictly with: "
                "'Not found in the provided document.'"
            )
        else:
            system_prompt = "Answer the question using the provided context and cite the page number."

        response = ollama.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"}
            ],
            options={"temperature": 0.1}
        )

        latency = round(time.time() - start_time, 2)
        ram_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)

        return {
            "answer": response["message"]["content"].strip(),
            "sources": retrieved,
            "latency_sec": latency,
            "python_ram_mb": ram_mb
        }

if __name__ == "__main__":
    bot = LocalDocAssistant("aicte_aids_curriculum.pdf", model_name="qwen2.5:3b", chunk_size=600)
    bot.load_and_chunk()
    print("\nLocal On-Device Assistant Ready! Type 'exit' to quit.\n")
    while True:
        q = input("Ask > ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        res = bot.ask(q)
        print(f"\nAnswer:\n{res['answer']}\n")
        print("Retrieved Passages:")
        for s in res["sources"]:
            print(f"  - Page {s['page']} (sim={s['score']:.2f}): \"{s['text'][:140]}...\"")
        print(f"[Metrics] Time: {res['latency_sec']}s | Process RAM: {res['python_ram_mb']} MB\n" + "-"*60)
