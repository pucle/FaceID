# Giao diện quản trị (gui.py)

Thay cho gõ lệnh `manage.py`: thêm/sửa/xoá thành viên, đăng ký mặt bằng webcam, nhập ảnh, thử nhận diện, hiệu chỉnh — bằng chuột.
Dùng **cùng cơ sở dữ liệu `data/faceid.db`, cùng luật nhận/loại ảnh và cùng ngưỡng** với `manage.py` và `attendance_service.py`, nên dùng song song với CLI và với service đang chạy đều được
(service tự nạp lại gallery trong vài giây sau mỗi thay đổi).

## Chạy

| Hệ điều hành | Cách mở |
|---|---|
| Windows | bấm đúp `scripts\start_gui.bat` (không hiện cửa sổ đen) — hoặc `python gui.py` |
| Linux / macOS | `python gui.py` (Linux cần `sudo apt install python3-tk`) |

Không cần cài thêm thư viện so với `requirements.txt`. Lỗi bất ngờ được ghi vào `data/gui.log`.

## Các tab

**Thành viên** — danh sách có tìm kiếm (không cần gõ dấu), lọc và sắp xếp theo cột.
Đỏ = chưa có dữ liệu mặt (không được nhận diện) · Cam = dưới 8 ảnh · Xám = đã nghỉ.
Nháy đúp hoặc chuột phải để sửa/đăng ký/xoá. *Sửa MSSV* thì ảnh mẫu và lịch sử điểm danh đi theo; *Đã nghỉ* = khỏi nhận diện nhưng giữ dữ liệu.
*Xem / xoá ảnh mẫu*: lưới ảnh đã lưu của một người; chọn ảnh xấu (sai người, mờ, che mặt) rồi xoá hoặc tắt. Bản giả lập webcam được sinh lại từ các ảnh còn lại.

**Đăng ký mặt** — chọn người → *Bắt đầu chụp*. Làm theo hướng dẫn lớn trên màn hình: nhìn thẳng → quay một bên → quay bên kia → ngửa → cúi
(5 tư thế × 6 khung, mỗi tư thế tự bỏ qua sau 25 giây). Hình xem trước là ảnh gương; khung oval đổi màu theo trạng thái.
Chụp xong, ảnh đi qua đúng các lớp lọc của `enrollment.py` (đủ lớn, đủ rõ, nhất quán với chính người đó, không trùng người khác, không trùng ảnh cũ)
và hiện bảng kết quả từng ảnh kèm lý do bị loại. Ảnh mới **cộng dồn** vào ảnh cũ. Tab này tự tắt camera khi bạn chuyển sang tab khác.

**Nhập ảnh** — (1) thêm ảnh từ file cho một người; (2) nhập nhiều người từ thư mục `Họ Tên_MSSV_Ban\ảnh…` hoặc trực tiếp từ **file .zip xuất từ web thu thập Face ID**
(`dataset/<MSSV>/…` + `manifest.csv`; tên/ban lấy từ manifest). Mặc định bật *Chạy thử*: chỉ xem ảnh nào được nhận/loại, không để lại gì trong dữ liệu.

**Điểm danh thử** — bật camera để xem nhận diện trực tiếp với đúng ngưỡng hiện tại. **Không ghi điểm danh** vào cơ sở dữ liệu.

**Bảo trì** — nút cho các lệnh hay dùng, kết quả hiện trong khung log: kiểm tra hệ thống (`doctor`), hiệu chỉnh ngưỡng (xem đề xuất / áp dụng), tính lại embedding (sau khi đổi model),
sao lưu, tải model, đồng bộ thành viên và điểm danh với portal, xuất CSV.

**Cài đặt** — số thứ tự camera (có nút *Dò camera*), bộ xử lý (`cpu` / `cuda` / `directml` / `auto`), xem luật nhận diện hiện tại.

## Khác với CLI

* Đăng ký webcam lưu từng ảnh mà không gắn nhãn tư thế (giống `manage.py capture`).
* *Chạy thử* khi nhập thư mục **không tạo thành viên** (CLI `enroll-folder --dry-run` vẫn tạo).
* Cần ít nhất một người có ảnh mặt thì *Điểm danh thử* mới chạy.
* Các việc ít dùng vẫn nằm ở CLI: `import-seed`, `rebuild-gallery`, `bench`, `calibrate probes`, `list --weak`.
