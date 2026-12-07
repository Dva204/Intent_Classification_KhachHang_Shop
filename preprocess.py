import re


#thay thế hàm viết tắt

ABBREVIATIONS = {
        "ko": "không",
        "mik": "mình",
        "dc": "được",
        "bn": "bao nhiêu",
        "nhiu": "nhiêu",
        "sp": "sản phẩm",
        "z": "vậy",
        "hong": "không",
        "k": "không",
        "đc": "được",
        "mk": "mình",
        "sz": "size",
        "b": "bạn",
        "r": "rồi"
    }


def clean_text(text):
    #chuyển về chữ thường
    text = str(text).lower()
    #thay mã đơn = token
    text = re.sub(r'\b[a-z]{2,3}\d{4,6}\b', 'ma_don', text) #chuyển thành dạng 2-3 chữ cái và 4-6 chữ số
    #hàm re.sub có dạng (pattern - quy luật cần tìm, replacement, string)
    #r''->khai báo chuỗi raw string
    #\b Ranh giới với từ
    #[a-z] chữ cái từ a-z
    #{lặp lại từ 2-3 lần}
    #\d 1 chữ số bất kỳ từ 0-9, lặp lại từ 4-6 lầ

    #Hai câu hỏi có cùng mục đích là kiểm tra tình trạng đơn hàng. Tuy nhiên, mã đơn hàng khác nhau.
    #Nếu giữ nguyên mã đơn hàng, mô hình có thể phải học rất nhiều mã khác nhau mà chúng không mang nhiều ý nghĩa trong việc xác định.
    #Do đó, chúng ta thay tất cả mã đơn hàng hợp lệ thành một token chung là ma_don.
    #Điều này giúp mô hình tập trung vào nội dung chính của câu hỏi thay vì những mã đơn hàng riêng biệt.


    #xóa dấu câu và ký tự đặc biệt
    text = re.sub(r'[^\w\s]', ' ', text)
    #^ : phủ định , \w: ký tự chữ, số hoặc dấu gạch dưới \s: ký tự khoảng trắng
    #[^\w\s] có nghĩa là tìm những ký tự không phải chữ cái, chữ số, dấu gạch dưới hoặc khoảng trắng.
    #Sau đó thay thế chúng bằng một khoảng trắng.

    words = text.split() #Hàm .split() có nhiệm vụ tách chuỗi thành một danh sách các từ dựa trên khoảng trắng.

    #VD : text = "shop còn hàng ko bạn"

    #words = text.split()
    #['shop', 'còn', 'hàng', 'ko', 'bạn']


    for i,word in enumerate(words): #enumerate(words) : lấy đồng thời i-vị trí index của từ, word-giá trị của từ tại vị trí đó
        if word == "m":
            if i == 0 or words[i - 1] != "size":
                words[i] = "mình"
        else:
            words[i] = ABBREVIATIONS.get(word, word)
    
    text = " ".join(words)

    return text


#Test hàm
if __name__ == "__main__":
    test_sentences = [
        "Cho minh hoi tinh trang don SP32365",
        "túi xách màu trắng còn hàng ko bạn?",
        "MD921822 giao den dau roi b?",
        "mik muốn hỏi giá sản phẩm này bao nhiu",
        "dép này còn size M k ạ?",
        "Ừm để mik hỏi lại ba mẹ r báo lại shop"
    ]

    for sentence in test_sentences:
        print("Gốc: ", sentence)
        print("Sau xử lý:", clean_text(sentence))
        print("-" * 50)