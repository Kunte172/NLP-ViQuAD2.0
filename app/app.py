import streamlit as st
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, AutoModelForSeq2SeqLM, T5Tokenizer
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import time

st.set_page_config(page_title="Hệ thống Hỏi Đáp", layout="wide")

@st.cache_resource
def load_models():
    bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    bert_model = AutoModelForQuestionAnswering.from_pretrained("models/finetuned/mbert-viquad-final")
    
    vit5_tokenizer = T5Tokenizer.from_pretrained("VietAI/vit5-base")
    vit5_model = AutoModelForSeq2SeqLM.from_pretrained("models/finetuned/vit5-viquad-final")
    
    embedder = SentenceTransformer("keepitreal/vietnamese-sbert")
    return bert_tokenizer, bert_model, vit5_tokenizer, vit5_model, embedder

@st.cache_data
def load_corpus(_embedder):
    dataset = load_from_disk("data/raw/viquad2.0")
    
    train_contexts = list(dataset["train"]["context"])
    val_contexts = list(dataset["validation"]["context"])
    contexts = list(set(train_contexts + val_contexts))
    
    embeddings = _embedder.encode(contexts, normalize_embeddings=True, convert_to_numpy=True)
    dimension = embeddings.shape[1] 

    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(embeddings)
    return contexts, faiss_index

bert_tokenizer, bert_model, vit5_tokenizer, vit5_model, embedder = load_models()
contexts, faiss_index = load_corpus(embedder)

# --- PHẦN GIAO DIỆN HEADER ---
st.title("HỆ THỐNG HỎI ĐÁP TIẾNG VIỆT TỰ ĐỘNG VIQUAD 2.0")
st.markdown("*Hệ thống sử dụng kiến trúc Retriever-Reader. Retriever: FAISS (Cosine). Reader: mBERT & ViT5.*")
st.divider()

question = st.text_input("Câu hỏi của bạn:", placeholder="Ví dụ: Ai là hiệu trưởng đầu tiên của đại học bách khoa Hà Nội?")

st.markdown("**Chọn Chế Độ Trả Lời (Reader Engine)**")
model_choice = st.radio(
    "Chọn mô hình:", 
    ("Chỉ chạy Extractive (mBERT)", "Chỉ chạy Generative (ViT5)"),
    horizontal=True,
    label_visibility="collapsed"
)

if st.button("Trả lời", type="primary", use_container_width=True) and question:
    start_time = time.time()
    
    with st.spinner('Đang tìm kiếm ngữ nghĩa và xử lý... (Quá trình Load dữ liệu lần đầu có thể mất 1-2 phút)'):
        # [NÂNG CẤP 4] Chuẩn hóa Vector câu hỏi để tương đồng với Vector DB
        question_vector = embedder.encode([question], normalize_embeddings=True, convert_to_numpy=True)
        distances, indices = faiss_index.search(question_vector, 3)
        
        top_contexts = [contexts[idx] for idx in indices[0]]
        best_context = top_contexts[0]
        
        # Điểm Cosine Similarity giờ sẽ là giá trị trực tiếp từ distances (Càng gần 1.0 càng chính xác)
        retriever_score = distances[0][0] 
        
        # 2. READER: Sinh câu trả lời
        answer = ""
        if model_choice == "Chỉ chạy Extractive (mBERT)":
            inputs = bert_tokenizer(question, best_context, return_tensors="pt", max_length=512, truncation="only_second")
            with torch.no_grad():
                outputs = bert_model(**inputs)
            start_idx = torch.argmax(outputs.start_logits)
            end_idx = torch.argmax(outputs.end_logits)
            
            if start_idx <= end_idx:
                answer_tokens = inputs.input_ids[0][start_idx: end_idx + 1]
                answer = bert_tokenizer.decode(answer_tokens, skip_special_tokens=True)
                if answer.strip() == "" or "[CLS]" in answer: answer = "Không tìm thấy câu trả lời chắc chắn."
            else:
                answer = "Không tìm thấy câu trả lời chắc chắn."
        else:
            input_text = f"question: {question} context: {best_context}"
            inputs = vit5_tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
            with torch.no_grad():
                outputs = vit5_model.generate(inputs.input_ids, max_length=128)
            answer = vit5_tokenizer.decode(outputs[0], skip_special_tokens=True)
            if answer.strip() == "": answer = "Không tìm thấy câu trả lời chắc chắn."

    end_time = time.time()
    latency = end_time - start_time

    # --- HIỂN THỊ KẾT QUẢ ---
    st.divider()
    col1, col2 = st.columns([2, 1], gap="large")

    with col1:
        st.subheader("Trích xuất câu trả lời")
        st.text_area("Câu trả lời (Answer)", value=answer, height=100, disabled=True)
        
        metric_col1, metric_col2 = st.columns(2)
        metric_col1.text_input("Độ tự tin ngữ cảnh (Cosine Score)", value=f"{retriever_score:.3f} / 1.0", disabled=True)
        metric_col2.text_input("Tốc độ phản hồi (Latency)", value=f"{latency:.2f}s", disabled=True)
        
        st.markdown("**Best Context (Ngữ cảnh chốt)**")
        if model_choice == "Chỉ chạy Extractive (mBERT)" and answer != "Không tìm thấy câu trả lời chắc chắn.":
            highlighted_context = best_context.replace(answer, f"<mark style='background-color: #ffeb3b; border-radius: 3px; padding: 0 2px; color: black;'><b>{answer}</b></mark>")
            st.markdown(f"<div style='background-color: #1e1e1e; padding: 15px; border-radius: 5px; color: #d4d4d4;'>{highlighted_context}</div>", unsafe_allow_html=True)
        else:
            st.info(best_context)

    with col2:
        st.subheader("Top Candidates (Debug)")
        for i in range(3):
            score = distances[0][i]
            with st.container(border=True):
                st.markdown(f"**Top {i+1}**")
                st.caption(f"Độ tương đồng (Cosine): {score:.3f}")
                snippet = top_contexts[i][:200] + "..." if len(top_contexts[i]) > 200 else top_contexts[i]
                st.write(snippet)