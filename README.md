Link: https://superstore-vy.streamlit.app/
# HƯỚNG DẪN CÀI ĐẶT VÀ SỬ DỤNG HỆ THỐNG

**Đề tài:** Phân tích các yếu tố ảnh hưởng đến doanh thu và lợi nhuận doanh nghiệp bán lẻ bằng Machine Learning.

# PHẦN I. HƯỚNG DẪN CÀI ĐẶT

## 1. Giới thiệu hệ thống

Hệ thống được xây dựng nhằm hỗ trợ phân tích tình hình kinh doanh, đánh giá các yếu tố ảnh hưởng đến doanh thu và lợi nhuận, dự đoán lợi nhuận và mô phỏng các kịch bản giảm giá trong lĩnh vực bán lẻ.

Ứng dụng sử dụng ngôn ngữ lập trình Python, giao diện Streamlit, mô hình học máy XGBoost và hệ quản trị cơ sở dữ liệu PostgreSQL để lưu trữ lịch sử dự đoán và kết quả mô phỏng.

## 2. Yêu cầu môi trường

| Thành phần | Yêu cầu |
|---|---|
| Hệ điều hành | Windows, macOS hoặc Linux |
| Ngôn ngữ lập trình | Python 3.12 |
| Công cụ lập trình | Visual Studio Code |
| Cơ sở dữ liệu | PostgreSQL |
| Công cụ quản trị cơ sở dữ liệu | pgAdmin 4 hoặc Neon Console |
| Giao diện ứng dụng | Streamlit |
| Trình duyệt | Google Chrome, Microsoft Edge hoặc Safari |
| Kết nối Internet | Cần thiết khi cài đặt thư viện hoặc sử dụng cơ sở dữ liệu trực tuyến |

## 3. Cấu trúc thư mục triển khai

```text
DoAn/
├── app/
│   ├── app3.py
│   ├── db.py
│   └── requirements.txt
├── data/
│   └── Sample - Superstore.csv
├── models/
│   └── best_model.pkl
└── .gitignore
```

Trong đó:

- `app3.py`: Chứa mã nguồn giao diện và các chức năng chính của hệ thống.
- `db.py`: Thực hiện kết nối và các thao tác lưu trữ, truy xuất dữ liệu từ PostgreSQL.
- `requirements.txt`: Danh sách các thư viện cần thiết để vận hành ứng dụng.
- `Sample - Superstore.csv`: Tập dữ liệu phục vụ phân tích doanh thu và lợi nhuận.
- `best_model.pkl`: Mô hình học máy đã được huấn luyện và lưu trữ.
- `.gitignore`: Khai báo các tập tin và thư mục không cần đưa lên hệ thống quản lý mã nguồn.

## 4. Các bước cài đặt hệ thống

### Bước 1: Tải mã nguồn

Tải mã nguồn từ thư mục bàn giao đồ án hoặc repository GitHub:

https://github.com/Vydangiu/DoAn

Trong trường hợp sử dụng Git, thực hiện lệnh:

```bash
git clone https://github.com/Vydangiu/DoAn.git
cd DoAn
```

Người cài đặt cần được cấp quyền truy cập nếu repository được thiết lập ở chế độ riêng tư.

Sau đó, mở thư mục dự án bằng Visual Studio Code.

### Bước 2: Tạo môi trường ảo Python

Mở Terminal trong Visual Studio Code và thực hiện lệnh:

```bash
python -m venv venv
```

Kích hoạt môi trường ảo.

Đối với Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Đối với macOS hoặc Linux:

```bash
source venv/bin/activate
```

Trên macOS hoặc Linux, có thể sử dụng `python3` thay cho `python` nếu cần.

### Bước 3: Cài đặt các thư viện

Thực hiện lệnh:

```bash
python -m pip install -r app/requirements.txt
```

Các thư viện chính được sử dụng trong hệ thống bao gồm:

| Thư viện | Phiên bản | Chức năng |
|---|---|---|
| Streamlit | 1.64.0 | Xây dựng giao diện ứng dụng |
| Pandas | 2.3.3 | Xử lý và phân tích dữ liệu |
| NumPy | 2.3.5 | Hỗ trợ tính toán |
| Plotly | 6.9.0 | Trực quan hóa dữ liệu |
| Scikit-learn | 1.9.1 | Hỗ trợ xử lý dữ liệu và học máy |
| XGBoost | 3.4.1 | Thực hiện dự đoán |
| Joblib | 1.6.0 | Đọc mô hình đã huấn luyện |
| Psycopg | 3.3.9 | Kết nối cơ sở dữ liệu PostgreSQL |

### Bước 4: Cài đặt và cấu hình cơ sở dữ liệu

Hệ thống hỗ trợ sử dụng PostgreSQL trên máy tính cá nhân hoặc PostgreSQL trực tuyến thông qua nền tảng Neon.

**Cách 1: Sử dụng PostgreSQL trên máy tính cá nhân**

1. Cài đặt PostgreSQL và pgAdmin 4.
2. Khởi động PostgreSQL.
3. Mở pgAdmin 4 và kết nối với máy chủ PostgreSQL.
4. Tạo cơ sở dữ liệu có tên `datn`.
5. Mở Query Tool của cơ sở dữ liệu vừa tạo.
6. Mở tập tin `datn_neon.sql` được cung cấp trong bộ tài liệu bàn giao.
7. Thực thi toàn bộ nội dung SQL để khởi tạo cấu trúc cơ sở dữ liệu.

**Cách 2: Sử dụng PostgreSQL trực tuyến trên Neon**

1. Truy cập https://neon.com/ và đăng nhập tài khoản.
2. Tạo một Project và cơ sở dữ liệu.
3. Mở SQL Editor.
4. Sao chép nội dung tập tin `datn_neon.sql` vào SQL Editor.
5. Thực thi câu lệnh SQL để tạo schema và các bảng.
6. Lấy chuỗi kết nối tại mục Connect.

Sau khi khởi tạo thành công, cơ sở dữ liệu bao gồm schema `retail` và ba bảng:

| Tên bảng | Chức năng |
|---|---|
| `prediction_history` | Lưu trữ lịch sử dự đoán lợi nhuận |
| `scenarios` | Lưu trữ thông tin kịch bản mô phỏng |
| `scenario_results` | Lưu trữ kết quả dự đoán tại từng mức giảm giá |

### Bước 5: Thiết lập kết nối cơ sở dữ liệu

Ứng dụng sử dụng biến môi trường `DATABASE_URL` để kết nối với PostgreSQL.

Đối với PostgreSQL trên máy tính cá nhân, chuỗi kết nối có dạng:

```text
postgresql://username:password@localhost:5432/datn
```

Đối với PostgreSQL trên Neon, sử dụng chuỗi kết nối được cung cấp tại mục Connect.

Thiết lập biến môi trường trên Windows PowerShell:

```powershell
$env:DATABASE_URL="CHUOI_KET_NOI"
```

Thiết lập biến môi trường trên macOS hoặc Linux:

```bash
export DATABASE_URL='CHUOI_KET_NOI'
```

Thay `CHUOI_KET_NOI` bằng thông tin kết nối thực tế.

Thông tin tài khoản và mật khẩu cơ sở dữ liệu không được lưu trực tiếp trong mã nguồn hoặc công khai trên GitHub.

### Bước 6: Khởi chạy ứng dụng

Tại thư mục gốc của dự án, thực hiện lệnh:

```bash
python -m streamlit run app/app3.py
```

Sau khi khởi chạy thành công, truy cập địa chỉ:

http://localhost:8501

Ứng dụng sẽ hiển thị giao diện chính và các chức năng tương ứng trên thanh điều hướng.

## 5. Triển khai ứng dụng trực tuyến

Ngoài phương thức cài đặt trên máy tính cá nhân, hệ thống có thể được triển khai trên Streamlit Community Cloud kết hợp với cơ sở dữ liệu PostgreSQL trên Neon.

Các bước thực hiện:

1. Đưa mã nguồn ứng dụng lên GitHub.
2. Truy cập https://share.streamlit.io/.
3. Đăng nhập và cấp quyền truy cập repository GitHub.
4. Tạo ứng dụng mới với các thông số:

| Thông số | Giá trị |
|---|---|
| Repository | Vydangiu/DoAn |
| Branch | main |
| Main file path | app/app3.py |
| Python version | 3.12 |

5. Trong mục Advanced settings, thiết lập Secrets:

```toml
DATABASE_URL = "CHUOI_KET_NOI_NEON"
```

6. Nhấn Deploy và chờ hệ thống hoàn tất quá trình triển khai.
7. Truy cập đường dẫn ứng dụng được Streamlit cung cấp.

Khi ứng dụng được triển khai thành công, người dùng có thể sử dụng hệ thống trực tiếp trên trình duyệt mà không cần cài đặt Python hoặc PostgreSQL trên thiết bị cá nhân.

# PHẦN II. HƯỚNG DẪN SỬ DỤNG

## 1. Giao diện chính

Sau khi truy cập hệ thống, người dùng có thể lựa chọn các chức năng thông qua thanh điều hướng bên trái giao diện.

Hệ thống bao gồm năm chức năng chính:

- Tổng quan kinh doanh.
- Phân tích doanh thu và lợi nhuận.
- Dự đoán lợi nhuận.
- Mô phỏng kịch bản giảm giá.
- Lịch sử dự đoán.

## 2. Chức năng Tổng quan kinh doanh

Chức năng này cung cấp cái nhìn tổng thể về tình hình hoạt động kinh doanh dựa trên tập dữ liệu Superstore.

**Các bước thực hiện:**

1. Chọn mục **Tổng quan kinh doanh** trên thanh điều hướng.
2. Quan sát các chỉ số tổng hợp về doanh thu, lợi nhuận và tình hình bán hàng.
3. Sử dụng các bộ lọc được cung cấp để lựa chọn phạm vi dữ liệu cần xem xét.
4. Quan sát các biểu đồ trực quan để đánh giá xu hướng và kết quả kinh doanh.

Thông qua chức năng này, người dùng có thể nhanh chóng nắm bắt tình hình hoạt động và nhận diện những vấn đề cần phân tích chuyên sâu.

## 3. Chức năng Phân tích doanh thu và lợi nhuận

Chức năng hỗ trợ phân tích sự khác biệt về doanh thu và lợi nhuận giữa các nhóm sản phẩm, phân khúc khách hàng, khu vực và các yếu tố kinh doanh liên quan.

**Các bước thực hiện:**

1. Chọn mục **Phân tích doanh thu & lợi nhuận**.
2. Lựa chọn phạm vi dữ liệu cần phân tích thông qua các bộ lọc.
3. Quan sát các biểu đồ và chỉ số thống kê.
4. So sánh kết quả kinh doanh giữa các nhóm đối tượng.
5. Đánh giá mối liên hệ giữa các yếu tố kinh doanh với doanh thu và lợi nhuận.

Kết quả phân tích hỗ trợ người dùng nhận diện các nhóm sản phẩm có hiệu quả kinh doanh tốt hoặc những trường hợp có doanh thu cao nhưng lợi nhuận thấp.

## 4. Chức năng Dự đoán lợi nhuận

Chức năng sử dụng mô hình XGBoost đã được huấn luyện để dự đoán tỷ suất lợi nhuận, từ đó tính toán lợi nhuận dự kiến của một giao dịch bán hàng.

**Các bước thực hiện:**

1. Chọn mục **Dự đoán lợi nhuận**.
2. Nhập hoặc lựa chọn các thông tin đầu vào của giao dịch, bao gồm:

| Thông tin | Ý nghĩa |
|---|---|
| Unit Price | Đơn giá sản phẩm trước giảm giá |
| Quantity | Số lượng sản phẩm |
| Discount | Tỷ lệ giảm giá |
| Category | Danh mục sản phẩm |
| Sub-Category | Danh mục sản phẩm con |
| Segment | Phân khúc khách hàng |
| Region | Khu vực kinh doanh |
| State | Bang |
| Ship Mode | Phương thức vận chuyển |
| Thông tin thời gian | Thông tin ngày đặt hàng và vận chuyển |

3. Nhấn nút thực hiện dự đoán.
4. Quan sát kết quả doanh thu tính toán, tỷ suất lợi nhuận dự đoán và lợi nhuận dự kiến.
5. Nhấn nút lưu kết quả nếu muốn lưu trữ thông tin vào cơ sở dữ liệu.

Doanh thu được tính theo công thức:

**Sales = Unit Price × Quantity × (1 − Discount)**

Lợi nhuận dự đoán được xác định theo công thức:

**Predicted Profit = Predicted Profit Margin × Sales**

Trong đó, Discount được biểu diễn dưới dạng tỷ lệ thập phân khi tính toán.

Kết quả dự đoán mang tính tham khảo và hỗ trợ ra quyết định, không phải giá trị lợi nhuận thực tế được bảo đảm.

## 5. Chức năng Mô phỏng kịch bản giảm giá

Chức năng cho phép người dùng đánh giá sự thay đổi của doanh thu và lợi nhuận dự kiến khi áp dụng các mức giảm giá khác nhau.

**Các bước thực hiện:**

1. Chọn mục **Mô phỏng kịch bản giảm giá**.
2. Thiết lập thông tin giao dịch cần mô phỏng.
3. Lựa chọn phạm vi giảm giá cần khảo sát.
4. Thực hiện mô phỏng.
5. Quan sát biểu đồ và kết quả dự đoán tương ứng với từng mức giảm giá.
6. So sánh các kịch bản để xác định mức giảm giá có lợi nhuận dự đoán phù hợp.
7. Lưu kịch bản mô phỏng vào cơ sở dữ liệu nếu cần.

Chức năng này hỗ trợ người dùng đánh giá các phương án giảm giá trước khi áp dụng vào hoạt động kinh doanh.

Trong quá trình mô phỏng, các yếu tố khác như đơn giá và số lượng sản phẩm được giữ cố định. Hệ thống chưa mô hình hóa sự thay đổi nhu cầu mua hàng khi mức giảm giá thay đổi. Do đó, kết quả mô phỏng không phản ánh đầy đủ mọi tác động của chính sách khuyến mãi trong thực tế.

## 6. Chức năng Lịch sử dự đoán

Chức năng cho phép người dùng truy xuất các kết quả dự đoán lợi nhuận và kịch bản mô phỏng đã được lưu trữ trong PostgreSQL.

**Các bước thực hiện:**

1. Chọn mục **Lịch sử dự đoán**.
2. Xem danh sách các kết quả dự đoán đã lưu.
3. Xem thông tin các kịch bản mô phỏng giảm giá.
4. Đối chiếu kết quả giữa các lần thực hiện.
5. Sử dụng chức năng xóa nếu không còn nhu cầu lưu trữ bản ghi.

Dữ liệu lịch sử được lưu trữ trong cơ sở dữ liệu nên vẫn có thể được truy xuất sau khi người dùng đóng và mở lại ứng dụng.

Đối với phiên bản trực tuyến, các lượt truy cập sử dụng chung cơ sở dữ liệu. Người dùng cần thận trọng khi thực hiện thao tác xóa dữ liệu.

# PHẦN III. XỬ LÝ MỘT SỐ LỖI THƯỜNG GẶP

| Lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| ModuleNotFoundError | Chưa cài đặt đầy đủ thư viện | Cài đặt lại từ requirements.txt |
| Không tìm thấy tập dữ liệu | Sai đường dẫn hoặc thiếu file CSV | Kiểm tra thư mục data |
| Không đọc được mô hình | Thiếu file mô hình hoặc không tương thích phiên bản thư viện | Kiểm tra best_model.pkl và phiên bản Python, thư viện |
| Không kết nối được PostgreSQL | Sai chuỗi kết nối hoặc máy chủ không hoạt động | Kiểm tra DATABASE_URL và trạng thái cơ sở dữ liệu |
| Không lưu được kết quả | Chưa cấu hình database hoặc chưa tạo bảng | Kiểm tra schema retail và ba bảng lưu trữ |
| Streamlit không tìm thấy repository | Chưa được cấp quyền truy cập GitHub hoặc sai đường dẫn | Kiểm tra quyền truy cập, repository, branch và main file path |
| Ứng dụng trực tuyến không hoạt động | Lỗi triển khai, thư viện hoặc cấu hình môi trường | Kiểm tra nhật ký triển khai trên Streamlit Cloud |

