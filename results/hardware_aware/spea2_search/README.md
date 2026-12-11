# SPEA2 tìm kiến trúc ResNet

SPEA2 và NSGA-II đối chứng cùng dùng 13 gene với ReLU cố định, DermaMNIST 64×64, seed 42, batch 16 và 60 kiến trúc × 20 epoch. Mục tiêu là tăng macro ROC AUC trên validation, giảm số tham số và giảm MACs. Mỗi lượt bắt đầu từ cùng 10 kiến trúc.

| Phương pháp | Cách chọn | Validation AUC | Tham số | MACs |
| --- | --- | ---: | ---: | ---: |
| SPEA2 | AUC cao nhất toàn lượt | **0,946454** | 8.991.111 | 2.521.564.032 |
| NSGA-II ReLU | AUC cao nhất toàn lượt | 0,943320 | 1.375.623 | 635.176.704 |
| SPEA2 | AUC cao nhất dưới 1 triệu tham số và 500 triệu MACs | 0,940622 | 669.991 | 486.933.376 |
| NSGA-II ReLU | AUC cao nhất dưới 1 triệu tham số và 500 triệu MACs | **0,942934** | 952.167 | 187.041.536 |

SPEA2 tìm được kiến trúc có AUC cao nhất toàn lượt. Trong giới hạn tài nguyên, NSGA-II đạt AUC cao hơn và dùng ít MACs hơn, còn SPEA2 tìm được kiến trúc có ít tham số hơn. Đây là kết quả validation ở seed 42.

[Dữ liệu SPEA2 batch 16](seed_42/summary.json) · [NSGA-II ReLU batch 16](../activation_search/ga_relu_control_batch16/seed_42/summary.json)

Lượt SPEA2 batch 64 còn cần chạy để so trực tiếp với NSGA-II ba mục tiêu và MOEA/D batch 64 của nhóm. [Lệnh chạy trong GUIDE](../../../GUIDE.md#12-spea2-tìm-kiến-trúc-resnet)
