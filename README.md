# NLP-ViQuAD2.0

Dự án Xử lý Ngôn ngữ Tự nhiên (NLP) xây dựng hệ thống Hỏi đáp (Question Answering) tiếng Việt dựa trên tập dữ liệu **UIT-ViQuAD2.0**. Dự án kết hợp huấn luyện mô hình trên Google Colab và triển khai giao diện ứng dụng (Streamlit) trên môi trường local (VS Code).

## Cấu trúc dự án

\`\`\`text
NLP-VIQUAD2.0/
├── app/
│   └── app.py                 # File chạy giao diện ứng dụng (Streamlit)
├── data/                      # Thư mục chứa dữ liệu đầu vào
├── models/
│   └── finetuned/             # Thư mục chứa trọng số mô hình đã huấn luyện
│       ├── mbert-viquad-final/
│       └── vit5-viquad-final/
├── .gitignore
├── requirements.txt           # Danh sách các thư viện phụ thuộc
└── setup.py
\`\`\`

# Hướng dẫn cài đặt và sử dụng

# 1. Cài đặt môi trường (Local)
Mở terminal trên VS Code và chạy lệnh sau để cài đặt các thư viện cần thiết:
\`\`\`bash
pip install -r requirements.txt
\`\`\`

# 2. Huấn luyện mô hình (Google Colab)
* Tải file `NLP_ViQuAD2.0.ipynb` lên Google Colab.
* Chạy các cell để cài đặt thư viện, tải dataset `taidng/UIT-ViQuAD2.0` và tiến hành fine-tune các mô hình (mBERT, ViT5,...).
* Mô hình sau khi train xong sẽ tự động được lưu vào Google Drive (`/content/drive/MyDrive/NLP_Project/models/finetuned/`).
* Có thể tải file đã finetuned có sẵn sau để tiết kiệm thời gian https://drive.google.com/drive/folders/1wK1F6FMHYTH6VB9WweCwsqtuy3zYYdTg?usp=sharing

### 3. Triển khai ứng dụng (Local)
* Tải các thư mục mô hình đã train từ Google Drive (ví dụ: `mbert-viquad-final`, `vit5-viquad-final`) và đặt vào đường dẫn `models/finetuned/` trong VS Code.
* Mở terminal và khởi chạy ứng dụng bằng lệnh:
\`\`\`bash
streamlit run app/app.py
\`\`\`

## 📦 Các mô hình sử dụng
* **mBERT** (Multilingual BERT)
* **ViT5**
