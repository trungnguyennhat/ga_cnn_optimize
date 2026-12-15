# Thí nghiệm tìm hàm kích hoạt

Thí nghiệm trên DermaMNIST 64×64, seed 42, CUDA, batch size 16 và 20 epoch mỗi mô hình. Trong không gian 14 gene, gene thứ 14 chọn một hàm kích hoạt dùng chung cho các residual block. Stem luôn dùng ReLU. Ba mục tiêu tìm kiếm là tăng validation macro AUC (one-vs-rest), giảm số tham số và giảm MACs.

## Pipeline thí nghiệm

```mermaid
flowchart TD
    data["DermaMNIST 64×64 · train và validation"]
    fixed["Cố định ResNet-18 · thử 4 activation"]
    ga["GA 14 gene · chọn lọc, lai ghép, đột biến"]
    random["Random Search 14 gene · lấy mẫu ngẫu nhiên"]
    control["GA 13 gene · giữ ReLU cố định"]
    train["Dựng ResNet từ cá thể · train 20 epoch"]
    score["Lấy AUC validation tốt nhất · đếm tham số và MACs"]
    pareto["Xếp hạng Pareto · tối đa 60 đánh giá mỗi phương pháp"]
    report["So sánh AUC, tham số và MACs"]
    fixed_report["So sánh AUC và macro F1 với ReLU"]
    data --> fixed --> fixed_report
    data --> ga --> train
    data --> random --> train
    data --> control --> train
    train --> score --> pareto --> report
```

Mỗi cá thể mã hóa số block, số kênh và kích thước kernel cho bốn stage, cùng một giá trị dropout. Với 14 gene, cá thể có thêm lựa chọn activation. GA bắt đầu với quần thể 10 cá thể, dùng xếp hạng Pareto và crowding distance để chọn lọc qua các thế hệ. Random Search lấy mẫu các kiến trúc duy nhất trong cùng không gian 14 gene. Cả hai lượt GA và lượt Random Search hoàn thành đúng 60 đánh giá.

Nhánh ResNet-18 đo tác động của việc đổi activation khi giữ nguyên kiến trúc. Ba lượt tìm kiếm đo kết quả khi mỗi phương pháp được tự chọn kiến trúc. Ở bước tìm kiếm và đối chứng, mô hình học trên tập train và được chấm điểm trên tập validation. [Lệnh chạy trong GUIDE](../../../GUIDE.md#11-tìm-activation-cho-resnet)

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
| [GA 13 gene, ReLU cố định, batch 16](ga_relu_control_batch16/seed_42/summary.json) | ReLU | 0,943320 | 1.375.623 | 635.176.704 |
| [GA 14 gene](ga_search/seed_42/summary.json) | LeakyReLU | 0,942102 | 902.119 | 897.975.168 |
| [Random Search 14 gene](random_search/seed_42/summary.json) | LeakyReLU | **0,943997** | 8.047.239 | 1.480.330.752 |

Trong nhóm dưới một triệu tham số, GA ReLU đạt AUC 0,942934 với 952.167 tham số và 187.041.536 MACs. So với mô hình cùng nhóm tốt nhất của GA 14 gene, AUC tăng 0,000832, số tham số tăng 50.048 và MACs giảm khoảng 79%. Khi xét đồng thời cả ba mục tiêu, nghiệm của GA ReLU lấn át 8/10 điểm Pareto của GA 14 gene. Một nghiệm lấn át khi đạt ít nhất ngang bằng ở cả ba mục tiêu và tốt hơn ở ít nhất một mục tiêu.

Đối chứng cố định kiến trúc cho thấy LeakyReLU có thể cải thiện validation AUC trên ResNet-18. Trong hai lượt GA cùng ngân sách, cấu hình ReLU cố định đạt kết quả tốt hơn tại seed 42 theo AUC cao nhất và độ bao phủ Pareto. Các kết quả này đánh giá trên tập validation của một seed.

## Đánh giá trên tập test

Trong lượt GA 14 gene, kiến trúc LeakyReLU ở lượt 59 (`bc5580700c98`) có validation AUC cao nhất (0,942102), với 902.119 tham số và 897.975.168 MACs. Kiến trúc này được huấn luyện lại từ đầu trong 60 epoch, batch 64, seed 42, dùng Adam và StepLR với bước 20. Checkpoint ở epoch 36 có validation macro AUC cao nhất (0,943897) và được dùng để suy luận trên 2.005 ảnh test.

| Test macro AUC (OvR) | Accuracy | Macro precision | Macro recall | Macro F1 |
| ---: | ---: | ---: | ---: | ---: |
| **0,940398** | 78,45% | 0,629139 | 0,546240 | 0,573953 |

Bảng báo cáo một mô hình GA 14 gene được chọn bằng validation ở seed 42. [Kết quả và lịch sử huấn luyện](test_eval/ga_activation_bc5580700c98/seed_42/result.json) · [Checkpoint epoch 36](test_eval/ga_activation_bc5580700c98/seed_42/checkpoint.pt)

## Tái lập NSGA-II ReLU ở batch 64

Lượt batch 64 dùng NSGA-II ba mục tiêu, ReLU cố định, seed 42 và 60 kiến trúc × 20 epoch. Cả 60 kiến trúc, validation AUC, số tham số và MACs khớp với [lượt NSGA-II ba mục tiêu ban đầu](../ga_search/seed_42/summary.json).

| Cách chọn mô hình | Validation AUC | Tham số | MACs |
| --- | ---: | ---: | ---: |
| AUC cao nhất toàn lượt | 0,943528 | 1.216.231 | 605.422.464 |
| AUC cao nhất dưới 1 triệu tham số và 500 triệu MACs | 0,942163 | 895.255 | 238.748.544 |

Dùng bảng batch 64 làm mốc so sánh thuật toán với các lượt chạy cùng giao thức. Bảng thí nghiệm activation phía trên dùng batch 16 cho cả ba phương pháp. [Kết quả batch 64](ga_relu_control/seed_42/summary.json)

Các đường dẫn `result` trong mỗi `summary.json` tính từ thư mục chứa tệp đó. Tệp đánh giá ghi kiến trúc, cấu hình, chỉ số và lịch sử 20 epoch của từng lượt. Thời gian trong summary của các lượt chạy tiếp từ cache tính cho tiến trình tiếp tục.
