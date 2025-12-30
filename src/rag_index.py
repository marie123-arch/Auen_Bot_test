import json
import pickle
from pathlib import Path
from typing import Dict, List, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .config import PROJECT_ROOT, ANIMALS_PLANTS_PATH

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = PROJECT_ROOT / "rag.index"
META_PATH = PROJECT_ROOT / "rag_meta.pkl"

def make_docs(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    docs = []
    for obj in items:
        name = obj.get("Name", "").strip()
        typ = obj.get("Typ", "").strip()
        if not name or not typ:
            continue

        # Füge hier "Typ" als Metadaten hinzu
        for key, val in obj.items():
            if key in ("Name", "Typ") or not val:
                continue
            text = f"Name: {name}\nTyp: {typ}\nMerkmal: {key}\nText: {str(val).strip()}"
            docs.append({"text": text, "name": name, "typ": typ, "key": key})
    return docs



def build_rag_index(force: bool = False):
    if INDEX_PATH.exists() and META_PATH.exists() and not force:
        return

    items = json.loads(Path(ANIMALS_PLANTS_PATH).read_text(encoding="utf-8"))
    docs = make_docs(items)

    model = SentenceTransformer(MODEL_NAME)
    X = model.encode([d["text"] for d in docs], normalize_embeddings=True, show_progress_bar=True)
    X = np.asarray(X, dtype=np.float32)

    dim = X.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine via inner product on normalized vectors
    index.add(X)

    faiss.write_index(index, str(INDEX_PATH))
    with open(META_PATH, "wb") as f:
        pickle.dump({"docs": docs, "model": MODEL_NAME}, f)

    print(f"Built RAG index with {len(docs)} chunks.")

if __name__ == "__main__":
    build_rag_index(force=True)
