# Create a vector store called "Financial Statements"
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path
from typing import List

load_dotenv()

current_dir = Path(__file__).parent

def create_vector_store(name: str, file_paths: list[str]) -> str:
    client = OpenAI()
    vector_store = client.vector_stores.create(name=name)

    try:
        # Upload files to the vector store using the proper SDK method
        for file_path in file_paths:
            with open(file_path, "rb") as file_stream:
                # Use upload_and_poll to upload file and wait for processing
                file_result = client.vector_stores.files.upload_and_poll(
                    vector_store_id=vector_store.id,
                    file=file_stream
                )
                print(f"Uploaded file: {file_path}, status: {file_result.status}")
        
        print(f"Vector store created: {vector_store.name} ({vector_store.id})")
        
    except Exception as e:
        print(f"Error creating vector store: {e}")
        raise
    
    return vector_store.id

def find_vector_store(name: str) -> str:
    client = OpenAI()
    vector_stores = client.vector_stores.list()
    for vector_store in vector_stores:
        if vector_store.name == name:
            return vector_store.id
    return None


def get_vector_store_id(name: str) -> str:
    vector_store_id = find_vector_store(name)
    if vector_store_id is None:
        print(f"Vector store '{name}' does not exist, creating...")
        vector_store_id = create_vector_store(name, [str(current_dir / "policy.pdf")])
    else:
        print(f"Vector store '{name}' already exists with ID: {vector_store_id}")

    return vector_store_id

def search_queries(queries: List[str], collection_name: str) -> List[str]:
    """Search the vector store with combined queries."""
    client = OpenAI()
    vector_store_id = get_vector_store_id(collection_name)
    
    # Combine all queries into one search
    combined_query = " ".join(queries)
    
    try:
        results = client.vector_stores.search(
            vector_store_id=vector_store_id,
            query=combined_query
        )
        
        # Just extract text from results
        texts = []
        for item in results.data:
            for content in item.content:
                if content.type == 'text':
                    texts.append(content.text)
        
        return texts[:3] if texts else ["No relevant policy documents found."]
    except Exception as e:
        print(f"Search error: {e}")
        return ["No relevant policy documents found."]

if __name__ == "__main__":
    results = search_queries(["multi-destination travel expense policy", "fare approval guidelines"], "policy_documents")
    print(results)