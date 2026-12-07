import joblib 
from preprocess import clean_text

print("Đang tải mô hình ... ")
model = joblib.load("intent_model.joblib")
print("Tải mô hình thành công !!")

LABEL_NAMES = {
    "hoi_gia": "Hỏi giá",
    "tinh_trang_don": "Hỏi tình trạng đơn",
    "doi_tra": "Đổi / trả hàng",
    "size_con_hang": "Hỏi size / còn hàng",
    "khac": "Khác (chào hỏi, cảm ơn,...)"
}

CONFIDENCE_THRESHOLD = 0.6

def predict_intent(question):
    cleaned = clean_text(question)

    probs = model.predict_proba([cleaned])[0]

    
    best_idx = probs.argmax()

    label = model.classes_[best_idx]

    confidence = probs[best_idx]

    return cleaned, label, confidence, probs

if __name__ == "__main__":
    print("\n======================================")
    print("       HỆ THỐNG PHÂN LOẠI Ý ĐỊNH")
    print("======================================")

    print("Nhập exit hoặc quit để thoát.")

    while True:
        question = input(
            "\nNhập câu hỏi: "
        ).strip()

        if question.lower() in ["exit", "quit"]:
            print("\nĐã thoát chương trình!!")
            break
        
        if not question:
            continue

        cleaned, label, confidence, probs = predict_intent(question)

        print("\n---------- KẾT QUẢ DỰ ĐOÁN ----------")

        print(f"Câu hỏi gốc: {question}")

        print(f"Câu sau tiền xử lý: {cleaned}")

        print(
            f"Ý định dự đoán: {LABEL_NAMES.get(label, label)}"
        )

        print(
            f"Độ tin cậy: {confidence * 100:.2f}%"
        )

        if confidence < CONFIDENCE_THRESHOLD:
            print(
                f"Cảnh báo độ tin cậy thấp (< {CONFIDENCE_THRESHOLD * 100:.0f}%), "
                "nên chuyển đến nhân viên tư vấn"
            )

        top2_indices = probs.argsort()[::-1][:2]
        print("\nTop 2 ý định có xác suất cao nhất:")
        for rank, idx in enumerate(top2_indices, start=1):
            cls_name = model.classes_[idx]
            display_name = LABEL_NAMES.get(cls_name, cls_name)
            print(f"{rank}. {display_name}: {probs[idx] * 100:.2f}%")

        print("\nXác suất các nhãn: ")

        for class_name, probability in zip(model.classes_, probs):
            display_name = LABEL_NAMES.get(
                class_name, class_name
            )
            print(
                f"- {display_name}: {probability * 100:.2f}%"
            )
        print("--------------------------------------") 