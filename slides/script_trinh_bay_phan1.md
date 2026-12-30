# Kịch bản thuyết trình (Trang bìa → Slide 9: Phương pháp 2 — NSGA-II)

- **Đề tài:** Tối ưu kiến trúc ResNet đa mục tiêu bằng thuật toán tiến hóa trên DermaMNIST
- **GVHD:** GS.TS. Huỳnh Thị Thanh Bình
- **Phạm vi:** Trang bìa → Slide 9 (*Phương pháp 2 — Thuật toán NSGA-II*)
- **Thời lượng dự kiến:** ~6 – 7 phút

> **Lưu ý đánh số:** Do Trang bìa đặt `noframenumbering`, số thứ tự dưới đây khớp đúng với số trang hiển thị trên góc slide (Trang bìa → Slide 1 → … → Slide 9).

---

## Trang bìa — Tối ưu kiến trúc ResNet đa mục tiêu bằng thuật toán tiến hóa trên DermaMNIST *(~20 giây)*

> Em xin kính chào cô và các bạn. Hôm nay nhóm em — gồm Vũ Hải Long, Trương Minh Trang và em là Nguyễn Nhật Trung — xin phép trình bày bài tập lớn môn Tính toán tiến hóa với đề tài: **Tối ưu kiến trúc ResNet đa mục tiêu bằng thuật toán tiến hóa trên tập dữ liệu DermaMNIST**.
>
> Trong đề tài này, nhóm em tập trung vào bài toán tìm kiếm kiến trúc 3 mục tiêu gồm AUC, số tham số và MACs, kết hợp tối ưu siêu tham số, mở rộng tìm kiếm hàm kích hoạt và cuối cùng kiểm chứng suy luận trực tiếp trên mô phỏng thiết bị biên.

---

## Slide 1 — Phân công công việc nhóm *(~25 giây)*

> Trước khi đi vào nội dung chính, em xin trình bày nhanh phân công công việc của nhóm:
> - **Em (Nguyễn Nhật Trung)** phụ trách tìm hiểu bài toán ban đầu, nghiên cứu nền tảng, triển khai thuật toán đối chứng Random Search và thuật toán NSGA-II cho bài toán 2 mục tiêu và 3 mục tiêu.
> - **Bạn Vũ Hải Long** phụ trách triển khai MOEA/D, xây dựng thực nghiệm tối ưu siêu tham số bằng GA và mô phỏng vi kiến trúc trên thiết bị biên bằng `gem5`.
> - **Bạn Trương Minh Trang** phụ trách triển khai SPEA2, mở rộng không gian tìm kiếm hàm kích hoạt 14 gene và tổng hợp báo cáo, slide.

---

## Slide 2 — Nội dung trình bày *(~20 giây)*

> Bài trình bày của nhóm em gồm 5 phần chính:
> 1. Đặt vấn đề và động lực nghiên cứu.
> 2. Phát biểu bài toán tìm kiếm kiến trúc 3 mục tiêu và 4 phương pháp so sánh.
> 3. Phân tích kết quả thực nghiệm trên tập Validation và Test.
> 4. Tối ưu siêu tham số hậu NAS và mở rộng hàm kích hoạt.
> 5. Kiểm chứng khả năng triển khai trên thiết bị biên bằng `gem5`.
>
> Sau đây em xin phép bắt đầu với **Phần 1: Đặt vấn đề và động lực nghiên cứu**.

---

## Slide 3 — Lý do chọn đề tài và bài toán DermaMNIST *(~45 giây)*

> Như cô có thể thấy trên hình, nhóm em lựa chọn bài toán phân loại 7 nhóm tổn thương da trên bộ dữ liệu **DermaMNIST** kích thước 64×64. Trong thực tế lâm sàng, nếu muốn tích hợp mô hình vào máy soi da cầm tay hoặc phòng khám tuyến cơ sở, hệ thống cần đồng thời 3 yếu tố: **chất lượng phân loại cao**, **dung lượng bộ nhớ nhỏ** và **độ trễ suy luận thấp**.
>
> Tuy nhiên, bài toán này có 2 thách thức lớn:
> - Thứ nhất, nếu dùng kiến trúc thủ công như **ResNet-18** trên ảnh 64×64, mô hình tiêu tốn tới **11,17 triệu tham số** và **2,22 tỷ phép nhân–cộng (MACs)** — quá dư thừa cho 7.007 ảnh huấn luyện, vừa dễ *overfitting*, vừa khó triển khai lên thiết bị nhúng.
> - Thứ hai, dữ liệu bị **mất cân bằng lớp rất nghiêm trọng**, tỉ lệ tới **58,7 : 1**: riêng lớp đa số NV đã chiếm gần 67%, trong khi các lớp hiếm như DF hay VASC chỉ hơn 1%. Vì vậy, nếu chỉ dùng Accuracy sẽ dễ bị đánh lừa; nhóm em sử dụng **Macro ROC AUC OvR** để đánh giá công bằng cho cả các lớp hiếm.

---

## Slide 4 — Nghiên cứu nền tảng và đề xuất hướng đi *(~50 giây)*

> Về nền tảng, nhóm em xuất phát từ bài báo năm 2021 *Convolutional Neural Network Optimization Using Modified NSGA-II* (cùng hướng tiếp cận với NSGA-Net), trong đó tối ưu CNN theo 2 mục tiêu là **Accuracy** và **Inference Time**.
>
> Tuy nhiên, khi triển khai thực tế, nhóm em gặp 2 vấn đề:
> - Một là nhóm chạy thực nghiệm phân tán trên **nhiều máy có cấu hình khác nhau**, khiến *Inference Time* đo trực tiếp bị dao động mạnh và không thể so sánh công bằng giữa các thuật toán.
> - Hai là như vừa nêu, *Accuracy* không phù hợp với tập dữ liệu lệch lớp 58,7 : 1.
>
> Từ đó, nhóm em đề xuất chuyển sang **bài toán NAS 3 mục tiêu độc lập phần cứng**:
> 1. Tối đa hóa **Validation Macro ROC AUC OvR** để đánh giá công bằng trên mọi lớp.
> 2. Tối thiểu hóa đồng thời **số tham số (Params)** và **số phép tính MACs** — vừa kiểm soát dung lượng bộ nhớ, vừa kiểm soát chi phí tính toán thực tế, tránh bẫy mô hình ít tham số nhưng lại chạy rất chậm.

---

## Slide 5 — Phát biểu bài toán NAS 3 mục tiêu (AUC, Params, MACs) *(~55 giây)*

> Chuyển sang **Phần 2**, trên slide là phát biểu toán học của bài toán tối ưu 3 mục tiêu: tìm kiến trúc $a$ trong không gian $\mathcal{A}$ sao cho đồng thời cực tiểu hóa sai số $1 - \mathrm{AUC}_{\mathrm{val}}$, số tham số $\mathrm{Params}$ và số phép tính $\mathrm{MACs}$.
>
> Điểm quan trọng nhất mà hình minh họa phía trên muốn nhấn mạnh là **tại sao phải tách riêng Params và MACs**:
> - *(Chỉ vào khối trái)* Ở **Stage 3**, feature map kích thước 16×16, một lớp Conv 5×5 với 128 kênh chỉ có **410 nghìn tham số**, nhưng tốn tới **104,9 triệu MACs**.
> - *(Chỉ vào khối phải)* Ngược lại ở **Stage 4**, feature map giảm xuống 8×8, một lớp Conv 3×3 với 256 kênh có tới **590 nghìn tham số** (nhiều hơn), nhưng chỉ tốn **37,7 triệu MACs** (ít hơn gần 3 lần).
>
> Nếu chỉ tối thiểu hóa tham số, thuật toán sẽ có xu hướng cắt kênh ở cuối và dồn kernel lớn lên đầu — kết quả là mô hình nhẹ file nhưng suy luận rất nặng. Đưa thêm **MACs** vào giúp tìm được một **mặt Pareto 3 chiều** gồm nhiều cấu hình đánh đổi khác nhau cho từng mức tài nguyên phần cứng.

---

## Slide 6 — Mã hóa kiến trúc 13 gene và không gian tìm kiếm *(~45 giây)*

> Để biểu diễn các kiến trúc ResNet cho thuật toán tiến hóa, nhóm em giữ cố định phần **Stem** đầu vào 3×3 và bộ phân loại **Classifier** ở cuối, còn phần thân mạng gồm 4 stage được mã hóa thành một **nhiễm sắc thể 13 gene rời rạc**:
> - 4 gene $b_1 \dots b_4$ quy định số lượng **BasicBlock** mỗi stage, nhận giá trị $\{1, 2, 3\}$.
> - 4 gene $c_1 \dots c_4$ quy định **số kênh** tăng dần theo từng stage (từ 16–64 ở stage 1 cho tới 128–512 ở stage 4).
> - 4 gene $k_1 \dots k_4$ chọn **kích thước kernel** là 3×3 hoặc 5×5.
> - Và 1 gene $d$ chọn tỷ lệ **Dropout** trước lớp tuyến tính cuối.
>
> Tổng cộng không gian tìm kiếm có **524.880 kiến trúc hợp lệ**, trải dài từ 308 nghìn đến hơn 48 triệu tham số — và **ResNet-18 baseline** chính là một điểm nằm trong không gian này.

---

## Slide 7 — Giao thức đánh giá chung và toán tử di truyền *(~50 giây)*

> Để đảm bảo so sánh hoàn toàn công bằng giữa cả 4 phương pháp tìm kiếm, nhóm em áp dụng một **giao thức đánh giá chung** như sơ đồ phía trên:
> - Tất cả các thuật toán đều dùng chung **ngân sách $B = 60$ kiến trúc duy nhất**, cố định `seed = 42`, tối ưu bằng Adam ($\text{lr} = 10^{-3}$), batch size 64.
> - Trong **pha tìm kiếm**, mỗi kiến trúc được huấn luyện nhanh **20 epoch** (proxy) để đo bộ 3 giá trị $(\mathrm{AUC}_{\mathrm{val}}, \mathrm{Params}, \mathrm{MACs})$.
> - Sau khi kết thúc tìm kiếm, **toàn bộ các kiến trúc trên mặt Pareto** sẽ được huấn luyện lại đầy đủ **60 epoch** rồi mới đánh giá trên tập Test tách biệt.
>
> Bên cạnh đó, cả 3 thuật toán tiến hóa đều dùng chung một bộ toán tử biến dị: **lai ghép đồng nhất** ($p_c = 0{,}8$), **đột biến rời rạc** ($p_m = 0{,}15$ trên từng gene), và đặc biệt có cơ chế **chuẩn hóa JSON kết hợp băm SHA-256** để khử trùng lặp — đảm bảo toàn bộ 60 lượt huấn luyện không bao giờ lãng phí vào cùng một kiến trúc.

---

## Slide 8 — Phương pháp 1 — Thuật toán Random Search (Đối chứng) *(~40 giây)*

> Phương pháp đầu tiên nhóm em triển khai là **Random Search** với vai trò **đối chứng (baseline tìm kiếm)**. Mục đích là kiểm chứng xem mặt Pareto tốt lên thực sự nhờ cơ chế chọn lọc tiến hóa, hay chỉ đơn thuần do lấy mẫu ngẫu nhiên trong không gian kiến trúc.
>
> Như sơ đồ cho thấy, ở mỗi lượt, Random Search lấy mẫu độc lập và phân bố đều trên từng gene trong 13 gene, kiểm tra khử trùng lặp bằng SHA-256 rồi huấn luyện proxy 20 epoch. Quá trình lặp đủ 60 kiến trúc khác nhau mà không dùng bất kỳ phản hồi chọn lọc nào, cuối cùng mới lọc ra tập không bị trội.
>
> Ưu điểm của Random Search là phủ đều không gian và không bị kẹt ở cực tiểu cục bộ, nhưng nhược điểm là không biết tập trung ngân sách vào vùng kiến trúc vừa nhẹ vừa chính xác.

---

## Slide 9 — Phương pháp 2 — Thuật toán NSGA-II (Phân tầng trội Pareto) *(~55 giây)*

> Phương pháp thứ hai là thuật toán tiến hóa đa mục tiêu kinh điển **NSGA-II**, hoạt động dựa trên phân tầng không trội Pareto và bảo toàn ưu tú. Với ngân sách $B = 60$, nhóm em thiết lập kích thước quần thể $N = 10$, tương ứng 1 quần thể khởi tạo và **5 thế hệ tiến hóa**:
> - Ở **Bước 1**, thuật toán dùng **Tournament Selection ($k = 3$)** để chọn cha mẹ: ưu tiên cá thể có hạng tầng Pareto $F_r$ nhỏ hơn; nếu đồng hạng thì ưu tiên cá thể có **Crowding Distance** lớn hơn để giữ đa dạng dọc theo biên mặt Pareto.
> - Ở **Bước 2**, áp dụng lai ghép đồng nhất ($p_c = 0{,}8$) và đột biến ($p_m = 0{,}15$) để sinh ra $N = 10$ cá thể con $Q_t$ chưa từng xuất hiện trong bộ nhớ đệm.
> - Ở **Bước 3**, gộp cha mẹ và con $P_t \cup Q_t$ gồm 20 cá thể, thực hiện phân tầng không trội 3 chiều rồi chọn 10 cá thể tốt nhất sang thế hệ tiếp theo. Cuối cùng, nhóm lọc mặt Pareto toàn cục trên toàn bộ 60 cá thể đã đánh giá.
>
> Tuy nhiên, nhóm em cũng lưu ý một đặc điểm rất quan trọng của NSGA-II: khi làm việc trong **không gian 3 mục tiêu với quần thể nhỏ $N = 10$**, đa số cá thể rất nhanh chóng không trội nhau và cùng rơi vào tầng $F_0$. Điều này làm giảm áp lực chọn lọc và buộc thuật toán phụ thuộc mạnh vào *Crowding Distance* — và lát nữa ở phần kết quả, chúng em sẽ chỉ rõ hiện tượng này ảnh hưởng như thế nào đến chất lượng mặt Pareto của NSGA-II.
>
> Tiếp theo, em xin nhường phần trình bày về **Phương pháp 3 — MOEA/D** và **Phương pháp 4 — SPEA2** cho bạn Long / bạn Trang ạ.

---

## Ghi chú nhỏ khi trình bày / hỏi đáp
- **Slide 5:** Nhớ chỉ tay vào 2 hộp màu cam/xanh của hình minh họa 16×16 vs 8×8 khi đọc số **410K params / 104,9M MACs** so với **590K params / 37,7M MACs**.
- **Nếu cô hỏi vì sao NSGA-II ra 100% kernel 5×5 ở Stage 1:** Quần thể nhỏ ($N = 10$) trong không gian 3 mục tiêu làm suy giảm áp lực chọn lọc (nhiều cá thể cùng tầng $F_0$), khiến gene $k_1 = 5$ từ vài cha mẹ ưu tú ban đầu (AUC cao hoặc Params thấp, bù MACs bằng cách hạ kênh stage 1 xuống 16) lan nhanh qua lai ghép và bị khóa vào cực tiểu cục bộ khi tỷ lệ đột biến mỗi gene chỉ là 15% trong 5 thế hệ. Ngược lại, MOEA/D và SPEA2 trên cùng ngân sách đã tránh được hiện tượng này và hội tụ đúng về 3×3 ở stage đầu.
