import os
from datasets import load_dataset

def main():
    print("1. Đang khởi tạo cây thư mục...")
    folders = [
        "data/raw",
        "models/finetuned/mbert-viquad-final",
        "models/finetuned/vit5-viquad-final",
        "app"
    ]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"   + Đã tạo: {folder}")

    print("\n2. Đang tải dữ liệu UIT-ViQuAD2.0 (Dùng cho Vector DB)...")
    dataset = load_dataset("taidng/UIT-ViQuAD2.0")
    dataset.save_to_disk("data/raw/viquad2.0")
    
    print("\nHoàn tất! Hãy copy model từ Google Drive vào thư mục models/finetuned/ nhé.")

if __name__ == "__main__":
    main()