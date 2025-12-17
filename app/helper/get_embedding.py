from sentence_transformers import SentenceTransformer


# ১. Embedding Model লোড করা (ফ্রি এবং ওপেন সোর্স)
# এটি টেক্সটকে ভেক্টরে কনভার্ট করবে
model = SentenceTransformer('all-MiniLM-L6-v2')

def get_embedding(text):
    # টেক্সটকে ভেক্টর লিস্টে কনভার্ট করা
    return model.encode(text).tolist()