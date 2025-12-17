import time
from fastapi import FastAPI
import chromadb
from sentence_transformers import SentenceTransformer

app = FastAPI()

# --- ১. সেটআপ অংশ (সবার আগে থাকতে হবে) ---

# Embedding Model লোড করা
print("Loading Model... (Please wait)")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model Loaded!")

def get_embedding(text):
    # টেক্সটকে ভেক্টর লিস্টে কনভার্ট করা
    input = text
    output = model.encode(input)
    print(f"input: {input} => output: {output}")  # শুধু প্রথম ৫টি ভ্যালু দেখাচ্ছে
    return model.encode(text).tolist()

# Vector Database (ChromaDB) সেটআপ
client = chromadb.Client()

# ফিক্স: 'get_or_create_collection' ব্যবহার করুন যাতে রিলোড করলে এরর না দেয়
collection = client.get_or_create_collection(name="semantic_cache")

# ডামি ডাটাবেস
product_db = {
    "laptop": "MacBook Pro M3 - Price: $1600",
    "phone": "iPhone 15 - Price: $999",
    "watch": "Apple Watch Series 9 - Price: $399"
}

# --- ২. API Endpoints ---

@app.get("/search")
async def search_product(query: str):
    start_time = time.time()
    print(f"Searching for: {query}")
    
    # ১. বর্তমান কোয়েরির ভেক্টর তৈরি
    query_vector = get_embedding(query)

    # ২. ভেক্টর ডাটাবেসে সার্চ করা
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=1
    )

    # ৩. সিমিলারিটি চেক করা (Semantic Cache Hit)
    if results['distances'] and results['distances'][0]:
        distance = results['distances'][0][0]
        print(f"Distance from cache: {distance}")
        # থ্রেশহোল্ড ০.৫ এর কম হলে ক্যাশ হিট
        if distance < 0.5: 
            cached_response = results['documents'][0][0]
            print(f"Cache Hit! Distance: {distance}")
            return {
                "source": "CACHE (Semantic Hit)",
                "response": cached_response,
                "time_taken": time.time() - start_time
            }

    # ৪. যদি ক্যাশে না থাকে (Cache Miss) - আসল প্রসেসিং
    response_text = "Sorry, product not found."
    found_product = False
    
    for key, value in product_db.items():
        if key in query.lower():
            response_text = value
            found_product = True
            break
            
    # ৫. নতুন রেজাল্ট ক্যাশে সেভ করা (শুধুমাত্র যদি প্রোডাক্ট পাওয়া যায়)
    if found_product:
        print("Adding to Cache...")
        collection.add(
            documents=[response_text],
            embeddings=[query_vector],
            metadatas=[{"query": query}],
            ids=[query + "_" + str(time.time())] # ইউনিক ID নিশ্চিত করতে টাইমস্ট্যাম্প যোগ করলাম
        )

    return {
        "source": "BACKEND DB (Processed)",
        "response": response_text,
        "time_taken": time.time() - start_time
    }