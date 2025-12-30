import pickle
from typing import List, Dict, Any

import faiss
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

from .config import PROJECT_ROOT

INDEX_PATH = PROJECT_ROOT / "rag.index"
META_PATH = PROJECT_ROOT / "rag_meta.pkl"

class RagAnswerer:
    def __init__(self, llm_model: str = "qwen2.5:3b"):
        with open(META_PATH, "rb") as f:
            meta = pickle.load(f)

        self.docs: List[Dict[str, Any]] = meta["docs"]
        self.embed_model_name = meta["model"]
        self.embedder = SentenceTransformer(self.embed_model_name)
        self.index = faiss.read_index(str(INDEX_PATH))
        self.llm_model = llm_model

    def retrieve(self, question: str, k: int = 6, typ: str = None) -> List[Dict[str, Any]]:
        q = self.embedder.encode([question], normalize_embeddings=True)
        q = np.asarray(q, dtype=np.float32)
        scores, idx = self.index.search(q, k)

        results = []
        for i, s in zip(idx[0], scores[0]):
            if i == -1:
                continue
            doc = dict(self.docs[int(i)])
        
            # Filtere nach Typ, wenn ein Typ angegeben wurde
            if typ and doc['typ'].lower() != typ.lower():
                continue

            doc["score"] = float(s)
            results.append(doc)

        return results


    def answer(self, question: str) -> str:
        ctx = self.retrieve(question, k=6)

        # Wenn Retrieval nix sinnvolles findet
        if not ctx or ctx[0]["score"] < 0.1:
            return (
                "Ich finde dazu gerade nichts Passendes in meinen Daten.\n"
                "Frag z.B. nach einer Art (Name) oder nach einem Merkmal wie Habitat/Größe/Erkennungsmerkmale."
            )

        context_text = "\n\n---\n\n".join([c["text"] for c in ctx])

        system = (
            "Du bist KarlA, eine freundliche Chatbot-Rangerin. "
            "Antworte NUR mit Informationen aus dem bereitgestellten KONTEXT. "
            "Wenn der Kontext nicht reicht, sag ehrlich, dass du es nicht weißt, und frage nach. "
            "Formuliere natürlich auf Deutsch, kurz und hilfreich."
        )

        prompt = f"KONTEXT:\n{context_text}\n\nFRAGE:\n{question}\n\nANTWORT:"

        res = ollama.chat(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return res["message"]["content"].strip()
