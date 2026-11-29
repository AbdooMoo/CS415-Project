import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    google_api_key: str
    gemini_chat_model: str
    gemini_structurer_model: str
    gemini_judge_model: str
    gemini_embedding_model: str
    mongodb_uri: str
    mongodb_db_name: str
    mongodb_specs_collection: str
    mongodb_vectors_collection: str
    mongodb_vector_index_name: str


def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY", "").strip(),
        gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash").strip(),
        gemini_structurer_model=os.getenv("GEMINI_STRUCTURER_MODEL", "gemini-2.5-flash").strip(),
        gemini_judge_model=os.getenv("GEMINI_JUDGE_MODEL", "gemini-2.5-flash").strip(),
        gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip(),
        mongodb_uri=os.getenv("MONGODB_URI", "").strip(),
        mongodb_db_name=os.getenv("MONGODB_DB_NAME", "youi").strip(),
        mongodb_specs_collection=os.getenv("MONGODB_SPECS_COLLECTION", "design_specs").strip(),
        mongodb_vectors_collection=os.getenv("MONGODB_VECTORS_COLLECTION", "design_specs_vectors").strip(),
        mongodb_vector_index_name=os.getenv("MONGODB_VECTOR_INDEX_NAME", "youi_spec_vector_index").strip(),
    )
