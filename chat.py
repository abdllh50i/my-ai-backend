import json
import random
import torch
import subprocess
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import NeuralNet
from nltk_utils import tokenize, bag_of_words

from sentence_transformers import SentenceTransformer
import numpy as np

# ==========================
# إعدادات عامة
# ==========================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

INTENTS_PATH = "data/intents.json"
MODEL_PATH = "data.pth"
RAG_INDEX_PATH = "data/rag_index.json"

# تحميل intents
with open(INTENTS_PATH, "r", encoding="utf-8") as f:
  intents = json.load(f)

# تحميل بيانات الموديل
data = torch.load(MODEL_PATH, map_location=device)
input_size = data["input_size"]
hidden_size = data["hidden_size"]
output_size = data["output_size"]
all_words = data["all_words"]
tags = data["tags"]
model_state = data["model_state"]

# إنشاء الموديل
model = NeuralNet(input_size, hidden_size, output_size).to(device)
model.load_state_dict(model_state)
model.eval()

print("✅ Model loaded from", MODEL_PATH)

# ==========================
# دوال مساعدة
# ==========================

def contains_arabic(text: str) -> bool:
    for ch in text:
        if '\u0600' <= ch <= '\u06FF' or '\u0750' <= ch <= '\u077F':
            return True
    return False


def reload_model():
    """
    يعيد تحميل الموديل بعد إعادة التدريب
    """
    global model, input_size, hidden_size, output_size, all_words, tags, model_state, intents

    print("🔁 Reloading model and intents...")

    with open(INTENTS_PATH, "r", encoding="utf-8") as f:
        intents = json.load(f)

    data = torch.load(MODEL_PATH, map_location=device)
    input_size = data["input_size"]
    hidden_size = data["hidden_size"]
    output_size = data["output_size"]
    all_words = data["all_words"]
    tags = data["tags"]
    model_state = data["model_state"]

    new_model = NeuralNet(input_size, hidden_size, output_size).to(device)
    new_model.load_state_dict(model_state)
    new_model.eval()
    model = new_model

    print("✅ Model reloaded.")


# ==========================
# RAG (البحث في المعرفة)
# ==========================

rag_entries = []
rag_embeddings = None
rag_model = None


def load_rag():
    global rag_entries, rag_embeddings, rag_model

    if not os.path.exists(RAG_INDEX_PATH):
        print("⚠️ RAG index not found, skipping RAG.")
        rag_entries = []
        rag_embeddings = None
        rag_model = None
        return

    with open(RAG_INDEX_PATH, "r", encoding="utf-8") as f:
        rag_entries = json.load(f)

    if not rag_entries:
        print("⚠️ RAG index empty.")
        rag_entries = []
        rag_embeddings = None
        rag_model = None
        return

    rag_embeddings_arr = []
    for e in rag_entries:
        emb = e.get("embedding")
        if emb is not None:
            rag_embeddings_arr.append(emb)

    if not rag_embeddings_arr:
        print("⚠️ No embeddings inside RAG index.")
        rag_entries = []
        rag_embeddings = None
        rag_model = None
        return

    rag_embeddings_arr = np.array(rag_embeddings_arr)
    rag_embeddings_arr = rag_embeddings_arr / (np.linalg.norm(rag_embeddings_arr, axis=1, keepdims=True) + 1e-10)

    rag_embeddings = rag_embeddings_arr
    rag_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    print(f"✅ RAG loaded with {len(rag_entries)} entries.")


def rebuild_rag_if_possible():
    """
    يحاول إعادة بناء RAG index من intents.json إذا فيه موديل sentence-transformers
    (اختياري – لو ما تبي خلي RAG index جاهز من build_rag_index.py)
    """
    global rag_entries, rag_embeddings, rag_model

    # لو ما عندنا sentence-transformers، نتجاهل
    try:
        model_local = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    except Exception as e:
        print("⚠️ Cannot rebuild RAG index automatically:", e)
        return

    entries = []
    for intent in intents.get("intents", []):
        tag = intent.get("tag")
        patterns = intent.get("patterns", [])
        responses = intent.get("responses", [])
        for p in patterns:
            text = p.strip()
            if not text:
                continue
            emb = model_local.encode(text)
            entries.append({
                "text": text,
                "tag": tag,
                "responses": responses,
                "embedding": emb.tolist()
            })

    if not entries:
        print("⚠️ No entries to build RAG index.")
        return

    with open(RAG_INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False)

    print(f"✅ RAG index rebuilt with {len(entries)} entries.")
    load_rag()


def rag_search(query: str, threshold: float = 0.6):
    """
    يرجّع أفضل جواب من قاعدة RAG أو None لو ما فيه شيء مناسب
    """
    if rag_model is None or rag_embeddings is None or not rag_entries:
        return None

    q_emb = rag_model.encode(query)
    q_emb = np.array(q_emb)
    q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-10)

    sims = rag_embeddings.dot(q_emb)
    best_idx = int(np.argmax(sims))
    best_sim = float(sims[best_idx])

    if best_sim < threshold:
        return None

    entry = rag_entries[best_idx]
    responses = entry.get("responses", [])

    if contains_arabic(query):
        arabic_responses = [r for r in responses if contains_arabic(r)]
        if arabic_responses:
            return random.choice(arabic_responses)
    else:
        english_responses = [r for r in responses if not contains_arabic(r)]
        if english_responses:
            return random.choice(english_responses)

    if responses:
        return random.choice(responses)

    return None


# حمل RAG عند التشغيل
load_rag()

# ==========================
# منطق الرد الأساسي + التعليم
# ==========================

def get_response(msg: str):
    sentence = msg
    tokens = tokenize(sentence)
    X = bag_of_words(tokens, all_words)
    X = torch.from_numpy(X).to(device)

    output = model(X.unsqueeze(0))
    _, predicted = torch.max(output, dim=1)
    tag = tags[predicted.item()]

    probs = torch.softmax(output, dim=1)
    prob = probs[0][predicted.item()]

    chosen_intent = None
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            chosen_intent = intent
            break

    if chosen_intent is not None:
        input_tokens = set(tokens)
        max_overlap = 0

        for p in chosen_intent["patterns"]:
            p_tokens = set(tokenize(p))
            overlap = len(input_tokens & p_tokens)
            if overlap > max_overlap:
                max_overlap = overlap

        # شرط: ثقة عالية + تشابه مع واحد من الـ patterns
        if prob.item() > 0.85 and max_overlap > 0:
            responses = chosen_intent["responses"]

            if contains_arabic(sentence):
                arabic_responses = [r for r in responses if contains_arabic(r)]
                if arabic_responses:
                    return random.choice(arabic_responses), False
            else:
                english_responses = [r for r in responses if not contains_arabic(r)]
                if english_responses:
                    return random.choice(english_responses), False

            return random.choice(responses), False

    # لو ما مر من فلتر التصنيف → جرّب RAG
    rag_ans = rag_search(sentence)
    if rag_ans is not None:
        return rag_ans, False

    # لو لا التصنيف ولا RAG فهم → نروح لوضع التعليم
    if contains_arabic(sentence):
        return "ما فهمتك بالضبط، وش المفروض يكون ردي على هذي الرسالة؟ ✨", True
    else:
        return "I didn't understand that. What should I reply to this message? ✨", True


def add_example_and_retrain(question: str, answer: str):
    """
    يضيف سؤال/جواب جديد إلى intents.json ويعيد تدريب الموديل
    """
    print("➕ Adding new training example and retraining...")

    with open(INTENTS_PATH, "r", encoding="utf-8") as f:
        data_intents = json.load(f)

    existing_tags = {intent["tag"] for intent in data_intents.get("intents", [])}
    idx = 1
    while True:
        new_tag = f"user_{idx}"
        if new_tag not in existing_tags:
            break
        idx += 1

    new_intent = {
        "tag": new_tag,
        "patterns": [question],
        "responses": [answer]
    }

    data_intents["intents"].append(new_intent)

    with open(INTENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(data_intents, f, ensure_ascii=False, indent=2)

    print("💾 New intent saved. Now training...")

    result = subprocess.run(["python", "train.py"])
    if result.returncode != 0:
        print("❌ Training failed.")
        return False

    print("✅ Training complete. Reloading model and RAG...")
    reload_model()
    rebuild_rag_if_possible()

    return True


# ==========================
# FastAPI
# ==========================

class Message(BaseModel):
    message: str


class TeachRequest(BaseModel):
    question: str
    answer: str


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # عدلها لو حاب تقفلها
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/predict")
def predict(msg: Message):
    user_text = msg.message
    answer, need_teach = get_response(user_text)
    return {
        "answer": answer,
        "need_teach": need_teach,
        "original": user_text,
    }


@app.post("/teach")
def teach(req: TeachRequest):
    ok = add_example_and_retrain(req.question, req.answer)
    if not ok:
        return {
            "message": "صار خطأ أثناء التدريب، جرّب مرة ثانية لاحقًا."
        }

    if contains_arabic(req.question) or contains_arabic(req.answer):
        return {
            "message": "تم حفظ الرد وتعليم النموذج على هذه الرسالة ✅"
        }
    else:
        return {
            "message": "Saved and trained on this new example successfully ✅"
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("chat:app", host="0.0.0.0", port=8000, reload=True)
