# Thí nghiệm tìm hàm kích hoạt

Thí nghiệm trên DermaMNIST 64×64, seed 42, CUDA, batch size 16 và 20 epoch mỗi mô hình. Trong không gian 14 gene, gene thứ 14 chọn một hàm kích hoạt dùng chung cho các residual block. Stem luôn dùng ReLU. Ba mục tiêu tìm kiếm là tăng validation macro AUC (one-vs-rest), giảm số tham số và giảm MACs.

## Đối chứng trên cùng ResNet-18

| Hàm kích hoạt | Validation AUC | Validation macro F1 |
| --- | ---: | ---: |
| ReLU | 0,936641 | 0,518913 |
| LeakyReLU | **0,938050** | 0,513700 |
| SiLU | 0,934009 | 0,525098 |
| GELU | 0,937866 | **0,530088** |

Macro F1 được tính tại epoch có validation AUC cao nhất của mỗi mô hình. Bốn mô hình cùng có 11.172.423 tham số và 2.221.673.984 MACs theo bộ đếm Conv2d/Linear. [Kết quả đối chứng](comparison/seed_42/summary.json)

## So sánh các lượt tìm kiếm

Mỗi lượt có 60 đánh giá kiến trúc. Bảng lấy mô hình có validation AUC cao nhất của mỗi lượt.

| Lượt tìm kiếm | Activation của mô hình đứng đầu | Validation AUC | Tham số | MACs |
| --- | --- | ---: | ---: | ---: |
| [GA 13 gene, ReLU cố định](ga_relu_control/seed_42/summary.json) | ReLU | 0,943320 | 1.375.623 | 635.176.704 |
| [GA 14 gene](ga_search/seed_42/summary.json) | LeakyReLU | 0,942102 | 902.119 | 897.975.168 |
| [Random Search 14 gene](random_search/seed_42/summary.json) | LeakyReLU | **0,943997** | 8.047.239 | 1.480.330.752 |

Trong nhóm dưới một triệu tham số, GA ReLU đạt AUC 0,942934 với 952.167 tham số và 187.041.536 MACs. So với mô hình cùng nhóm tốt nhất của GA 14 gene, AUC tăng 0,000832, số tham số tăng 50.048 và MACs giảm khoảng 79%. Khi xét đồng thời cả ba mục tiêu, nghiệm của GA ReLU lấn át 8/10 điểm Pareto của GA 14 gene. Một nghiệm lấn át khi đạt ít nhất ngang bằng ở cả ba mục tiêu và tốt hơn ở ít nhất một mục tiêu.

Đối chứng cố định kiến trúc cho thấy LeakyReLU có thể cải thiện validation AUC trên ResNet-18. Trong hai lượt GA cùng ngân sách, cấu hình ReLU cố định đạt kết quả tốt hơn tại seed 42 theo AUC cao nhất và độ bao phủ Pareto. Các kết quả này đánh giá trên tập validation của một seed.

Các đường dẫn `result` trong mỗi `summary.json` tính từ thư mục chứa tệp đó. Tệp đánh giá ghi kiến trúc, cấu hình, chỉ số và lịch sử 20 epoch của từng lượt. Thời gian trong summary của các lượt chạy tiếp từ cache tính cho tiến trình tiếp tục.
