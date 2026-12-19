# NAS Studio

Mở [index.html](index.html) trong Chrome hoặc Edge. Giữ `app.js`, `style.css` và `replay.js` cùng thư mục khi sao chép. Demo dùng HTML, CSS, SVG và JavaScript thuần, chạy trực tiếp qua `file://` và không gửi dữ liệu ra mạng.

![Giao diện phát lại](screen.png)

## Trình tự trình diễn

1. **Phát lại** mở ở lượt 20 để có sẵn điểm trên biểu đồ. Bấm **↺** rồi **Phát** để bắt đầu từ 0 và chạy hết 60 lượt đánh giá của cả 4 phương pháp. Thời gian phát biểu diễn thứ tự đánh giá, không phải thời gian huấn luyện.
2. Chọn thẻ thuật toán để xem kiến trúc hiện tại. Dùng ô chọn dưới biểu đồ để ẩn các phương pháp khác. Chọn điểm để tạm dừng và xem gene. Kéo xuống dưới để xem nhật ký tìm kiếm. Kỷ lục là mức tăng AUC tốt nhất của từng phương pháp kể cả lượt đầu.
3. **Thuật toán** mô phỏng và trình bày tính toán từng bước cho từng thế hệ (`Khởi tạo G0` và `Thế hệ 1–5`, hoặc `Đợt 1–6` với Random):
   - **NSGA-II**: sinh quần thể con $Q_g$ → hợp nhất $R_g = P_{g-1} \cup Q_g$ và phân tầng không bị áp đảo ($n_p$, $|S_p|$) → tính Crowding Distance theo từng mục tiêu ($d_{AUC}, d_{Params}, d_{MACs}$) → chọn lọc sinh tồn $P_g$ (10/20).
   - **SPEA2**: sinh $Q_g$ và hợp nhất $U_g = Q_g \cup A_{g-1}$ → tính sức mạnh $S(i)$ và Raw Fitness $R(i)$ → tính khoảng cách láng giềng thứ $k$, mật độ $D(i)$ và Fitness $F(i)$ → cập nhật kho lưu trữ $A_g$ (bổ sung hoặc cắt tỉa).
   - **MOEA/D**: thứ tự duyệt 10 bài toán con & điểm biên $(z^*, z^{nad})$ → tạo con và so sánh điểm Tchebycheff chuẩn hóa $g^{te}$ trên 4 láng giềng $B(i)$ (thay tối đa 2 vị trí) → bảng 10 bài toán con cuối thế hệ.
   - **Random**: lấy mẫu 10 kiến trúc độc lập → cập nhật Pareto tích lũy và Hypervolume.
   - Bên dưới phần mô phỏng thế hệ, chọn từng con (ví dụ NSGA-II #11 hoặc #51) và bấm **▶ Xem từng bước** để xem hai lần chọn bố mẹ, nguồn của 13 gene và các đột biến.
4. **Phần cứng** chọn AUC validation cao nhất thỏa cả ba điều kiện trên toàn bộ 60 lượt của mỗi phương pháp, độc lập với vị trí tua. Số tham số và MACs không đo độ trễ thực tế.
5. **Pareto & Test** luôn hiển thị front cuối theo validation của từng lượt chạy đầy đủ. Chọn thẻ hoặc bộ lọc để xem một phương pháp. Chuyển giữa validation và test để so cùng tập kiến trúc. CSV xuất các dòng đang lọc với chỉ số gốc và mã model.

Trong **Phát lại** hoặc **Pareto & Test**, chọn **3D** rồi giữ chuột trái và kéo ngang để xoay, kéo dọc để nghiêng. Có thể vuốt bằng một ngón tay trên màn hình cảm ứng. Khi đang phát, timeline tạm dừng trong lúc kéo và tự tiếp tục khi thả. Bấm một điểm để xem kiến trúc. Dùng **+**, **−** để thu phóng hoặc **Góc ban đầu** để đặt lại góc nhìn.

## Nguồn và kiểm tra

Quan hệ bố mẹ và bảng tính toán từng thế hệ là kết quả tái dựng chính xác, không được ghi trực tiếp trong log. `demo/lineage.py` dùng đúng thứ tự gọi bộ sinh số ngẫu nhiên của các lượt seed 42, toán tử gene và hàm chọn lọc trong `src/` cùng fitness validation đã lưu. Script kiểm tra từng kiến trúc khởi tạo, từng con và tập sống sót/kho lưu trữ của từng thế hệ, dừng ngay nếu có sai lệch.

Tất cả đường dẫn bên dưới tính từ `results/hardware_aware`. Đọc `<thư mục tìm kiếm>/seed_42/summary.json` theo thứ tự `evaluated`. Với từng phương pháp, đọc danh sách từ `test_eval/seed_42/<thư mục test>/summary.json` và ghép `<model>/seed_42/result.json` theo toàn bộ gene.

| Phương pháp | Thư mục tìm kiếm | Thư mục test | Lượt | Front cuối |
|---|---|---|---:|---:|
| NSGA-II | ga_search | ga | 60 | 5 |
| Random | random_search | random | 60 | 7 |
| MOEA/D | moead_search | moead | 60 | 10 |
| SPEA2 | spea2_search/spea2_batch64 | spea2_batch64 | 60 | 8 |

Một bộ gene có thể xuất hiện ở nhiều phương pháp với AUC khác nhau. Giữ riêng từng kết quả. Các giá trị test chỉ dùng mô tả sau khi chọn bằng validation. Mỗi phương pháp chỉ có một seed, nên chênh lệch không đủ để kết luận phương pháp nào luôn tốt hơn.

Pareto dùng đồng thời AUC cao, tham số thấp và MACs thấp. Hypervolume dùng AUC gốc cùng hai chi phí đảo chiều sau chuẩn hóa min-max theo biên lý thuyết của không gian ResNet, mốc (0, 0, 0) như `src/hardware_analysis.py`.

Từ thư mục gốc, chạy `python demo/prepare.py` nếu cần tạo lại `replay.js` bằng thư viện chuẩn Python. Script kiểm tra chi phí từng kiến trúc, AUC tốt nhất và số nghiệm từng bước, thành viên front cuối, tính toán từng thế hệ và đối chiếu test trước khi ghi. Chỉ dữ liệu tổng hợp được đóng gói. Không cần checkpoint hoặc dataset.

Kiểm thử giao diện tùy chọn bằng `node demo/check.cjs` với Node 22+ và Chrome. Có thể đặt biến môi trường `CHROME_BIN` trỏ tới trình duyệt Chromium. Bài kiểm tra mở trình duyệt ẩn với hồ sơ tạm.
