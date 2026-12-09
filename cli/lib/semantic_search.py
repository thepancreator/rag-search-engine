from sentence_transformers import SentenceTransformer

def verify_model():
    s_search = SemanticSearch()
    print(f"Model loaded: {s_search.model}")
    print(f"Max sequence length: {s_search.model.max_seq_length}")

class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)

    def generate_embedding(self, text:str):
        if not text.replace(" ", ""):
            raise ValueError("Empty string")

        return self.model.encode([text])[0]

def embed_text(text:str):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")
