# NLP-ViQuAD2.0

Dự án Xử lý Ngôn ngữ Tự nhiên (NLP) xây dựng hệ thống Hỏi đáp (Question Answering) tiếng Việt dựa trên tập dữ liệu **UIT-ViQuAD2.0**. Dự án kết hợp huấn luyện mô hình trên Google Colab và triển khai giao diện ứng dụng (Streamlit) trên môi trường local (VS Code).

# Hướng dẫn cài đặt và sử dụng

# 1. Cài đặt môi trường ảo
Mở terminal trên VS Code và chạy file setup.py và cài đặt các thư viện cần thiết:

Set-ExecutionPolicy Unrestricted -Scope CurrentUser
python -m venv env_nlp
.\env_nlp\Scripts\activate
.\env_nlp\Scripts\python.exe -m pip install -r requirements.txt


# 2. Huấn luyện mô hình (Google Colab)
* Tải file `NLP_ViQuAD2.0.ipynb` lên Google Colab.
* Chạy các cell để cài đặt thư viện, tải dataset `taidng/UIT-ViQuAD2.0` và tiến hành fine-tune các mô hình (mBERT, ViT5,...).
* Mô hình sau khi train xong sẽ tự động được lưu vào Google Drive (`/content/drive/MyDrive/NLP_Project/models/finetuned/`).
* Có thể tải file đã finetuned có sẵn sau để tiết kiệm thời gian https://drive.google.com/drive/folders/1wK1F6FMHYTH6VB9WweCwsqtuy3zYYdTg?usp=sharing

### 3. Triển khai ứng dụng (Local)
* Tải các thư mục mô hình đã train từ Google Drive (ví dụ: `mbert-viquad-final`, `vit5-viquad-final`) và đặt vào đường dẫn `models/finetuned/` trong VS Code.
* Mở terminal và khởi chạy ứng dụng bằng lệnh:
.\env_nlp\Scripts\streamlit.exe run app/app.py

## Các mô hình sử dụng
* **mBERT** (Multilingual BERT)
* **ViT5**

Link github (branch fix): https://github.com/Kunte172/NLP-ViQuAD2.0/tree/fix-dependencies
