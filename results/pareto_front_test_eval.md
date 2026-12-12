# Tổng hợp test evaluation của các kiến trúc trên Pareto front

Tất cả kết quả dùng seed 42. Mã front là SHA-256 đầy đủ của JSON kiến trúc đã chuẩn hóa, theo quy ước của [src/test_eval.py](../src/test_eval.py). Mỗi mã dẫn tới JSON gốc có cấu hình huấn luyện, kiến trúc và các chỉ số test. Các dòng trong mỗi nhóm được sắp theo test macro AUC OvR giảm dần.

Cả ba cột AUC đều dùng macro OvR. Valid AUC (search) là điểm validation ghi khi tìm kiến trúc. Valid AUC (mô hình test) là điểm validation ghi trong kết quả của mô hình được đánh giá trên tập test.

## Pareto front theo kết quả test hardware-aware

Lọc theo ba mục tiêu: tối đa hóa Test macro AUC OvR, tối thiểu hóa số tham số và MACs. Một lượt test bị loại khi có lượt khác ít nhất ngang bằng ở cả ba mục tiêu và tốt hơn ở ít nhất một mục tiêu. AUC dùng giá trị đầy đủ trong JSON để lọc và hiển thị 6 chữ số thập phân.

Xét 40 lượt test hardware-aware ban đầu với seed 42, gồm 32 lượt của GA, MOEA/D, Random và Surrogate cùng 8 lượt của SPEA2 batch 64. Các bản lưu trùng theo vai trò chọn mẫu được tính một lần. Bảng gồm 11 điểm Pareto.

| Phương pháp | Mã kiến trúc / JSON | Test AUC ↑ | Tham số ↓ | MACs ↓ |
|---|---|---:|---:|---:|
| Random | [`a56a6f3b364c`](hardware_aware/test_eval/seed_42/random/random_pareto_a56a6f3b364c641baa50c91362a219dec9ba1bf31b8b50758bedd0a3ade9ed21/seed_42/result.json) | 0.942952 | 8,911,303 | 1,908,149,760 |
| SPEA2 batch 64 | [`24b42c394e39`](hardware_aware/test_eval/seed_42/spea2_batch64/spea2_pareto_24b42c394e39e8840f071552f7772ac18c33eb1d3e2fa83f039fab3fbaa40ff4/seed_42/result.json) | 0.942022 | 3,124,903 | 872,810,240 |
| Surrogate | [`48557b41a887`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_48557b41a887b64374d12248af7d425eb2d557b85d695bef43187a174e18efd1/seed_42/result.json) | 0.938815 | 1,222,151 | 1,794,900,864 |
| MOEA/D | [`c888593ab6df`](hardware_aware/test_eval/seed_42/moead/moead_pareto_c888593ab6dff9c1ded5bcea1341fbea2c0406630de6fd7f44ec2bbe222701f9/seed_42/result.json) | 0.938265 | 870,567 | 409,338,752 |
| MOEA/D | [`3e2b297a9363`](hardware_aware/test_eval/seed_42/moead/moead_pareto_3e2b297a93637481f074bc4cdef2c3e9de0d557094e787b861ffbde484120e42/seed_42/result.json) | 0.937929 | 796,583 | 333,841,280 |
| MOEA/D | [`53a00827992b`](hardware_aware/test_eval/seed_42/moead/moead_pareto_53a00827992b4371d7a5c50a664c68c0eb48ed8dbc1629212901d43e035b61a3/seed_42/result.json) | 0.936254 | 487,047 | 406,586,240 |
| GA | [`af7356ed6121`](hardware_aware/test_eval/seed_42/ga/ga_pareto_af7356ed6121a8ab091ff025ae561e3966d1c064c91931c6eb030293d8c5fa6c/seed_42/result.json) | 0.935971 | 895,255 | 238,748,544 |
| Surrogate | [`5ea3f3283079`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_5ea3f3283079bc64da567f4e389d2fb8cde638a2a1d9b573c935ad3ce3e9060b/seed_42/result.json) | 0.935504 | 427,799 | 175,833,984 |
| Surrogate | [`36550dda5a83`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_36550dda5a83a306fdba0713c711ffea9ce259f229677716445aba6d0b8a3f8a/seed_42/result.json) | 0.933159 | 365,031 | 166,069,120 |
| Surrogate | [`3fcf4d5deb06`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_3fcf4d5deb061d9e9a6f9f8eed767fb1b373a5be73041aa209b9565ffdaea3d4/seed_42/result.json) | 0.926997 | 728,919 | 161,153,920 |
| Surrogate | [`bf784b9afc60`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_bf784b9afc60e1fac2d80b3fd87ac6ef3c93167ee25dc02bee5f4a8a8e8641ae/seed_42/result.json) | 0.926825 | 308,439 | 64,684,928 |

## Hardware-aware

### GA (5)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`af7356ed6121a8ab091ff025ae561e3966d1c064c91931c6eb030293d8c5fa6c`](hardware_aware/test_eval/seed_42/ga/ga_pareto_af7356ed6121a8ab091ff025ae561e3966d1c064c91931c6eb030293d8c5fa6c/seed_42/result.json) | pareto_front | 0.942163 | 0.942878 | 0.935971 | 0.774065 | 0.561782 | 0.683998 | 0.537010 | 0.597821 | 895,255 | 238,748,544 | 21 | 2,1,3,1 / 16,32,64,128 / 5,5,3,5 / 0.2 |
| [`3f897c187d99e94cda96887f9afbee4f47779c78cd168e26444daf196c0d0d82`](hardware_aware/test_eval/seed_42/ga/ga_pareto_3f897c187d99e94cda96887f9afbee4f47779c78cd168e26444daf196c0d0d82/seed_42/result.json) | pareto_front | 0.933746 | 0.929571 | 0.927737 | 0.764090 | 0.504092 | 0.553716 | 0.476069 | 0.653330 | 847,127 | 363,529,088 | 16 | 3,1,2,2 / 16,64,64,128 / 5,5,3,3 / 0.1 |
| [`0d622eea793a915d2b80c96ea72a3675751d36d6493f011a4ea52ce34e497f43`](hardware_aware/test_eval/seed_42/ga/ga_pareto_0d622eea793a915d2b80c96ea72a3675751d36d6493f011a4ea52ce34e497f43/seed_42/result.json) | pareto_front | 0.931674 | 0.935351 | 0.927344 | 0.756608 | 0.482368 | 0.515275 | 0.464770 | 0.636800 | 862,871 | 233,505,664 | 12 | 2,1,1,2 / 16,32,128,128 / 5,5,3,3 / 0.2 |
| [`cab12a726f469f0c406dbb9568c0036cd937cb88f1269119219bcebfae88f06a`](hardware_aware/test_eval/seed_42/ga/ga_pareto_cab12a726f469f0c406dbb9568c0036cd937cb88f1269119219bcebfae88f06a/seed_42/result.json) | pareto_front | 0.939603 | 0.933023 | 0.926222 | 0.757606 | 0.510283 | 0.583009 | 0.507704 | 0.646123 | 740,199 | 524,682,112 | 17 | 2,1,1,2 / 32,32,64,128 / 5,5,3,3 / 0.2 |
| [`2575803a34cf66014a4e17da04b5790a87035cca2456141e058a027dafc319b5`](hardware_aware/test_eval/seed_42/ga/ga_pareto_2575803a34cf66014a4e17da04b5790a87035cca2456141e058a027dafc319b5/seed_42/result.json) | pareto_front | 0.943528 | 0.936090 | 0.923287 | 0.753117 | 0.508523 | 0.515395 | 0.509369 | 0.658121 | 1,216,231 | 605,422,464 | 12 | 2,1,2,2 / 32,32,128,128 / 5,3,3,3 / 0.1 |

### MOEA/D (10)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`c888593ab6dff9c1ded5bcea1341fbea2c0406630de6fd7f44ec2bbe222701f9`](hardware_aware/test_eval/seed_42/moead/moead_pareto_c888593ab6dff9c1ded5bcea1341fbea2c0406630de6fd7f44ec2bbe222701f9/seed_42/result.json) | pareto_front | 0.944751 | 0.942779 | 0.938265 | 0.789027 | 0.598549 | 0.645703 | 0.580279 | 0.598404 | 870,567 | 409,338,752 | 21 | 1,3,2,1 / 32,64,64,128 / 3,3,5,3 / 0.0 |
| [`3e2b297a93637481f074bc4cdef2c3e9de0d557094e787b861ffbde484120e42`](hardware_aware/test_eval/seed_42/moead/moead_pareto_3e2b297a93637481f074bc4cdef2c3e9de0d557094e787b861ffbde484120e42/seed_42/result.json) | pareto_front | 0.941277 | 0.941135 | 0.937929 | 0.788030 | 0.584335 | 0.678672 | 0.555139 | 0.592956 | 796,583 | 333,841,280 | 21 | 1,2,2,1 / 32,64,64,128 / 3,3,5,3 / 0.0 |
| [`53a00827992b4371d7a5c50a664c68c0eb48ed8dbc1629212901d43e035b61a3`](hardware_aware/test_eval/seed_42/moead/moead_pareto_53a00827992b4371d7a5c50a664c68c0eb48ed8dbc1629212901d43e035b61a3/seed_42/result.json) | pareto_front | 0.939618 | 0.933861 | 0.936254 | 0.775062 | 0.525977 | 0.552512 | 0.506021 | 0.601513 | 487,047 | 406,586,240 | 21 | 1,2,2,1 / 64,32,64,128 / 3,3,3,3 / 0.2 |
| [`3e8abf47008225873bbf81ffc99e7005a1a31a78b06ce8e312b65dd7e70330e2`](hardware_aware/test_eval/seed_42/moead/moead_pareto_3e8abf47008225873bbf81ffc99e7005a1a31a78b06ce8e312b65dd7e70330e2/seed_42/result.json) | pareto_front | 0.936295 | 0.931772 | 0.931546 | 0.775561 | 0.546470 | 0.690990 | 0.518203 | 0.619570 | 688,871 | 314,966,912 | 21 | 1,1,1,2 / 32,32,64,128 / 5,5,3,3 / 0.5 |
| [`0fe748e290a73f57436a0e3465324ad1ca6550572d4923106c2a1dd1eddfd934`](hardware_aware/test_eval/seed_42/moead/moead_pareto_0fe748e290a73f57436a0e3465324ad1ca6550572d4923106c2a1dd1eddfd934/seed_42/result.json) | pareto_front | 0.942218 | 0.937619 | 0.928040 | 0.759601 | 0.537542 | 0.605334 | 0.557906 | 0.644945 | 1,313,447 | 296,092,544 | 17 | 1,1,2,3 / 32,64,64,128 / 3,3,5,3 / 0.0 |
| [`cda754d575beea613f26560897c4a48ce39858ebc471d93bb623d89096f39cf1`](hardware_aware/test_eval/seed_42/moead/moead_pareto_cda754d575beea613f26560897c4a48ce39858ebc471d93bb623d89096f39cf1/seed_42/result.json) | pareto_front | 0.946080 | 0.938265 | 0.927611 | 0.773566 | 0.553642 | 0.609994 | 0.544849 | 0.645559 | 3,609,895 | 442,894,080 | 21 | 1,1,2,3 / 32,64,64,256 / 3,3,5,3 / 0.0 |
| [`2b6b1451941d4780605a78b1c11c8083426bd80ffc0b3ed017fcec0d3cf9ca2e`](hardware_aware/test_eval/seed_42/moead/moead_pareto_2b6b1451941d4780605a78b1c11c8083426bd80ffc0b3ed017fcec0d3cf9ca2e/seed_42/result.json) | pareto_front | 0.937106 | 0.936463 | 0.927449 | 0.759601 | 0.505253 | 0.533627 | 0.485103 | 0.627950 | 805,735 | 258,343,808 | 12 | 1,2,1,2 / 32,32,64,128 / 3,5,5,3 / 0.2 |
| [`765dd8c8911fb41749c1a59f546e1e244889bf3afcb0404bac8e72d742b0dda2`](hardware_aware/test_eval/seed_42/moead/moead_pareto_765dd8c8911fb41749c1a59f546e1e244889bf3afcb0404bac8e72d742b0dda2/seed_42/result.json) | pareto_front | 0.943285 | 0.936559 | 0.927113 | 0.762095 | 0.520992 | 0.646334 | 0.521531 | 0.641175 | 3,404,839 | 390,465,280 | 16 | 1,1,1,3 / 32,64,64,256 / 3,3,5,3 / 0.0 |
| [`657ef5ada0c97aac7fd29f3336b9c22ab86dc99ca4d1eb1e33cc97b1f4a64be0`](hardware_aware/test_eval/seed_42/moead/moead_pareto_657ef5ada0c97aac7fd29f3336b9c22ab86dc99ca4d1eb1e33cc97b1f4a64be0/seed_42/result.json) | pareto_front | 0.939716 | 0.935637 | 0.926073 | 0.763092 | 0.494527 | 0.712710 | 0.433125 | 0.644346 | 1,010,791 | 310,772,608 | 14 | 1,2,2,2 / 32,32,64,128 / 3,5,5,3 / 0.2 |
| [`231eb2eb3aac026d52053047779f86e44e548711be55002ae49a1e396ed5bff7`](hardware_aware/test_eval/seed_42/moead/moead_pareto_231eb2eb3aac026d52053047779f86e44e548711be55002ae49a1e396ed5bff7/seed_42/result.json) | pareto_front | 0.938191 | 0.935575 | 0.923630 | 0.771072 | 0.521519 | 0.562371 | 0.493982 | 0.626693 | 1,051,303 | 228,983,680 | 12 | 1,1,2,3 / 32,64,64,128 / 3,3,3,3 / 0.0 |

### Random (7)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`a56a6f3b364c641baa50c91362a219dec9ba1bf31b8b50758bedd0a3ade9ed21`](hardware_aware/test_eval/seed_42/random/random_pareto_a56a6f3b364c641baa50c91362a219dec9ba1bf31b8b50758bedd0a3ade9ed21/seed_42/result.json) | pareto_front | 0.943516 | 0.946865 | 0.942952 | 0.798504 | 0.605747 | 0.718481 | 0.581053 | 0.569794 | 8,911,303 | 1,908,149,760 | 22 | 2,1,3,1 / 64,128,64,512 / 3,5,5,5 / 0.1 |
| [`3373083139c889ea72391a9feacae249a7bd316dca1e1ce5acb5e6a7b4b3fe58`](hardware_aware/test_eval/seed_42/random/random_pareto_3373083139c889ea72391a9feacae249a7bd316dca1e1ce5acb5e6a7b4b3fe58/seed_42/result.json) | pareto_front | 0.943950 | 0.938023 | 0.940089 | 0.791022 | 0.586639 | 0.698069 | 0.561759 | 0.598418 | 5,820,743 | 2,828,796,800 | 22 | 2,1,3,2 / 64,64,256,128 / 5,5,3,5 / 0.1 |
| [`90960b49a75e61b493a2228473788d0ae39f9ef30c41e6d80a4c84918da51afd`](hardware_aware/test_eval/seed_42/random/random_pareto_90960b49a75e61b493a2228473788d0ae39f9ef30c41e6d80a4c84918da51afd/seed_42/result.json) | pareto_front | 0.943026 | 0.944191 | 0.937727 | 0.778554 | 0.544100 | 0.615695 | 0.532385 | 0.589085 | 1,686,215 | 2,025,587,584 | 21 | 2,3,3,3 / 64,64,64,128 / 5,3,3,3 / 0.0 |
| [`5b34256c20b4bdb840ef4a32a46d91f1db4afd49e8168127dbc2ae946cb7db82`](hardware_aware/test_eval/seed_42/random/random_pareto_5b34256c20b4bdb840ef4a32a46d91f1db4afd49e8168127dbc2ae946cb7db82/seed_42/result.json) | pareto_front | 0.942842 | 0.938392 | 0.937395 | 0.779052 | 0.559084 | 0.711531 | 0.522406 | 0.597737 | 3,496,407 | 1,581,975,296 | 16 | 2,2,1,1 / 16,128,64,256 / 5,5,3,5 / 0.2 |
| [`4ef80a59c6f16e9d488cc089f125eedae65b0681af7f57b263b204b02106bc96`](hardware_aware/test_eval/seed_42/random/random_pareto_4ef80a59c6f16e9d488cc089f125eedae65b0681af7f57b263b204b02106bc96/seed_42/result.json) | pareto_front | 0.941979 | 0.943270 | 0.933665 | 0.782544 | 0.549650 | 0.607218 | 0.528274 | 0.594584 | 666,007 | 325,780,352 | 26 | 1,3,3,1 / 16,64,64,128 / 5,3,3,3 / 0.3 |
| [`4c9602d5d32c0fa7ddad3d3ce155cdd425391158e06899494c1748da3ee8beba`](hardware_aware/test_eval/seed_42/random/random_pareto_4c9602d5d32c0fa7ddad3d3ce155cdd425391158e06899494c1748da3ee8beba/seed_42/result.json) | pareto_front | 0.942830 | 0.935242 | 0.930342 | 0.765087 | 0.549163 | 0.639323 | 0.529867 | 0.629390 | 1,139,031 | 266,011,520 | 17 | 1,2,3,2 / 16,32,64,128 / 5,3,5,3 / 0.2 |
| [`8123736608ab343afc88d492cfeaed536fdb1781520386be151f1abf790d2ecf`](hardware_aware/test_eval/seed_42/random/random_pareto_8123736608ab343afc88d492cfeaed536fdb1781520386be151f1abf790d2ecf/seed_42/result.json) | pareto_front | 0.933764 | 0.928844 | 0.922088 | 0.755611 | 0.479961 | 0.517395 | 0.465761 | 0.646063 | 1,012,887 | 226,165,632 | 17 | 2,2,2,3 / 16,32,64,128 / 5,3,3,3 / 0.3 |

### Surrogate (10)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`48557b41a887b64374d12248af7d425eb2d557b85d695bef43187a174e18efd1`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_48557b41a887b64374d12248af7d425eb2d557b85d695bef43187a174e18efd1/seed_42/result.json) | pareto_front | 0.941370 | 0.944506 | 0.938815 | 0.792020 | 0.570071 | 0.642189 | 0.547256 | 0.590558 | 1,222,151 | 1,794,900,864 | 26 | 2,1,1,1 / 64,32,64,128 / 5,3,5,5 / 0.3 |
| [`61bb1c77ab0d4304d5875534fd7c20b0339ed0ce80ce6b7dfe98bf4b33b2f52f`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_61bb1c77ab0d4304d5875534fd7c20b0339ed0ce80ce6b7dfe98bf4b33b2f52f/seed_42/result.json) | pareto_front | 0.943449 | 0.937196 | 0.935725 | 0.772569 | 0.562959 | 0.623913 | 0.545486 | 0.607160 | 9,265,767 | 946,210,560 | 21 | 3,1,3,3 / 32,32,64,256 / 3,3,5,5 / 0.0 |
| [`5ea3f3283079bc64da567f4e389d2fb8cde638a2a1d9b573c935ad3ce3e9060b`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_5ea3f3283079bc64da567f4e389d2fb8cde638a2a1d9b573c935ad3ce3e9060b/seed_42/result.json) | pareto_front | 0.939082 | 0.936993 | 0.935504 | 0.785037 | 0.554266 | 0.696932 | 0.529746 | 0.595404 | 427,799 | 175,833,984 | 21 | 2,1,1,1 / 16,32,64,128 / 5,3,5,3 / 0.3 |
| [`36550dda5a83a306fdba0713c711ffea9ce259f229677716445aba6d0b8a3f8a`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_36550dda5a83a306fdba0713c711ffea9ce259f229677716445aba6d0b8a3f8a/seed_42/result.json) | pareto_front | 0.937993 | 0.940147 | 0.933159 | 0.770075 | 0.517714 | 0.537289 | 0.502473 | 0.602216 | 365,031 | 166,069,120 | 21 | 1,3,1,1 / 32,32,64,128 / 3,3,3,3 / 0.3 |
| [`94683941994c3485805eacb82aebce9973c890a63465424efc7d6a5da993509e`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_94683941994c3485805eacb82aebce9973c890a63465424efc7d6a5da993509e/seed_42/result.json) | pareto_front | 0.943028 | 0.936832 | 0.930478 | 0.755112 | 0.487552 | 0.497408 | 0.493889 | 0.640190 | 3,760,743 | 593,889,024 | 16 | 3,1,3,3 / 32,32,64,256 / 3,3,5,3 / 0.0 |
| [`4ffd382e78f737ab12f8fd47319529dd0fb57541c531e0b80d13e1355e5103ee`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_4ffd382e78f737ab12f8fd47319529dd0fb57541c531e0b80d13e1355e5103ee/seed_42/result.json) | pareto_front | 0.940162 | 0.937283 | 0.928922 | 0.773067 | 0.522466 | 0.618232 | 0.496371 | 0.626632 | 2,375,015 | 352,716,544 | 13 | 1,3,2,2 / 32,32,64,256 / 3,3,5,3 / 0.2 |
| [`3fcf4d5deb061d9e9a6f9f8eed767fb1b373a5be73041aa209b9565ffdaea3d4`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_3fcf4d5deb061d9e9a6f9f8eed767fb1b373a5be73041aa209b9565ffdaea3d4/seed_42/result.json) | pareto_front | 0.936619 | 0.932054 | 0.926997 | 0.760599 | 0.522365 | 0.643450 | 0.513851 | 0.642014 | 728,919 | 161,153,920 | 13 | 1,2,1,2 / 16,32,64,128 / 5,3,5,3 / 0.3 |
| [`bf784b9afc60e1fac2d80b3fd87ac6ef3c93167ee25dc02bee5f4a8a8e8641ae`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_bf784b9afc60e1fac2d80b3fd87ac6ef3c93167ee25dc02bee5f4a8a8e8641ae/seed_42/result.json) | pareto_front | 0.936153 | 0.933502 | 0.926825 | 0.754613 | 0.453732 | 0.493961 | 0.446080 | 0.657697 | 308,439 | 64,684,928 | 19 | 1,1,1,1 / 16,32,64,128 / 3,3,3,3 / 0.5 |
| [`841e1042c921511c04b221a787784faf6aaf6129b4caa46cde129fdf842a1e72`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_841e1042c921511c04b221a787784faf6aaf6129b4caa46cde129fdf842a1e72/seed_42/result.json) | pareto_front | 0.942772 | 0.930642 | 0.926090 | 0.765087 | 0.509030 | 0.719223 | 0.476332 | 0.650856 | 1,496,967 | 562,824,064 | 13 | 1,3,1,1 / 64,32,128,128 / 3,3,5,5 / 0.3 |
| [`4c9602d5d32c0fa7ddad3d3ce155cdd425391158e06899494c1748da3ee8beba`](hardware_aware/test_eval/seed_42/surrogate/surrogate_pareto_4c9602d5d32c0fa7ddad3d3ce155cdd425391158e06899494c1748da3ee8beba/seed_42/result.json) | pareto_front | 0.939150 | 0.931904 | 0.922826 | 0.749626 | 0.493807 | 0.529905 | 0.473244 | 0.648622 | 1,139,031 | 266,011,520 | 12 | 1,2,3,2 / 16,32,64,128 / 5,3,5,3 / 0.2 |

### SPEA2 batch 64 (8)

Cả 8 kiến trúc từ [Pareto front của lượt search](hardware_aware/spea2_search/spea2_batch64/seed_42/summary.json) đã được đánh giá trên tập test.

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`24b42c394e39e8840f071552f7772ac18c33eb1d3e2fa83f039fab3fbaa40ff4`](hardware_aware/test_eval/seed_42/spea2_batch64/spea2_pareto_24b42c394e39e8840f071552f7772ac18c33eb1d3e2fa83f039fab3fbaa40ff4/seed_42/result.json) | pareto_front | 0.944601 | 0.947551 | 0.942022 | 0.785536 | 0.560543 | 0.649698 | 0.539471 | 0.568669 | 3,124,903 | 872,810,240 | 22 | 1,1,2,1 / 32,128,64,256 / 3,5,5,5 / 0.5 |
| [`79dfd468130322b79f7bcddffa2bc3e44f8b7b3309aeb80856a2be15ef713bf8`](hardware_aware/test_eval/seed_42/spea2_batch64/spea2_pareto_79dfd468130322b79f7bcddffa2bc3e44f8b7b3309aeb80856a2be15ef713bf8/seed_42/result.json) | pareto_front | 0.944709 | 0.939497 | 0.935779 | 0.788529 | 0.603914 | 0.662187 | 0.580890 | 0.619130 | 6,499,719 | 1,733,034,880 | 21 | 1,1,2,1 / 64,32,256,128 / 3,3,5,5 / 0.1 |
| [`e14ef080acbad0850bab5dad8dc210e063a12e7cdc2ea48bce313e9e7fdb0306`](hardware_aware/test_eval/seed_42/spea2_batch64/spea2_pareto_e14ef080acbad0850bab5dad8dc210e063a12e7cdc2ea48bce313e9e7fdb0306/seed_42/result.json) | pareto_front | 0.942459 | 0.940091 | 0.934900 | 0.779052 | 0.548530 | 0.693482 | 0.519092 | 0.614767 | 852,199 | 212,206,464 | 22 | 1,1,1,1 / 32,32,64,128 / 3,5,5,5 / 0.5 |
| [`5dab8cd2851de4818b769e72393b70738df957a491553ecaa39d024c692bd775`](hardware_aware/test_eval/seed_42/spea2_batch64/spea2_pareto_5dab8cd2851de4818b769e72393b70738df957a491553ecaa39d024c692bd775/seed_42/result.json) | pareto_front | 0.943701 | 0.940823 | 0.933985 | 0.789027 | 0.581256 | 0.680724 | 0.546865 | 0.603216 | 2,452,967 | 689,308,544 | 21 | 1,2,1,1 / 32,32,256,128 / 3,5,5,3 / 0.1 |
| [`baa1fc312c3eb06a9cafa1960834ebc32d6fb3dc35a4505d5dbcb281569fe7da`](hardware_aware/test_eval/seed_42/spea2_batch64/spea2_pareto_baa1fc312c3eb06a9cafa1960834ebc32d6fb3dc35a4505d5dbcb281569fe7da/seed_42/result.json) | pareto_front | 0.938482 | 0.937605 | 0.932231 | 0.762594 | 0.479782 | 0.502993 | 0.483971 | 0.617902 | 819,431 | 178,652,032 | 16 | 1,1,1,1 / 32,32,64,128 / 3,3,5,5 / 0.5 |
| [`7aa04117b2b0d526a3fb905e9548522bea6bfa625a8af771c510eae46c95834c`](hardware_aware/test_eval/seed_42/spea2_batch64/spea2_pareto_7aa04117b2b0d526a3fb905e9548522bea6bfa625a8af771c510eae46c95834c/seed_42/result.json) | pareto_front | 0.942673 | 0.942330 | 0.929467 | 0.771571 | 0.542439 | 0.685462 | 0.514577 | 0.617615 | 903,527 | 264,635,264 | 21 | 1,2,1,1 / 32,32,64,128 / 3,5,5,5 / 0.3 |
| [`841e1042c921511c04b221a787784faf6aaf6129b4caa46cde129fdf842a1e72`](hardware_aware/test_eval/seed_42/spea2_batch64/spea2_pareto_841e1042c921511c04b221a787784faf6aaf6129b4caa46cde129fdf842a1e72/seed_42/result.json) | pareto_front | 0.942772 | 0.930642 | 0.926090 | 0.765087 | 0.509030 | 0.719223 | 0.476332 | 0.650856 | 1,496,967 | 562,824,064 | 13 | 1,3,1,1 / 64,32,128,128 / 3,3,5,5 / 0.3 |
| [`51a60b71cba4e7722cc4141f2c76366162ac0e676633643d8a74766776242067`](hardware_aware/test_eval/seed_42/spea2_batch64/spea2_pareto_51a60b71cba4e7722cc4141f2c76366162ac0e676633643d8a74766776242067/seed_42/result.json) | pareto_front | 0.938300 | 0.933486 | 0.924029 | 0.742145 | 0.517813 | 0.565057 | 0.526547 | 0.673206 | 327,911 | 128,320,384 | 17 | 1,1,1,1 / 32,32,64,128 / 3,3,3,3 / 0.1 |

## Hardware-aware sau khi huấn luyện lại với siêu tham số GA

Thư mục kết quả hiện có các lượt huấn luyện lại cho GA, Random và Surrogate. MOEA/D có kết quả ở nhóm hardware-aware.

### GA (5)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`af7356ed6121a8ab091ff025ae561e3966d1c064c91931c6eb030293d8c5fa6c`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/ga/pareto_af7356ed6121a8ab091ff025ae561e3966d1c064c91931c6eb030293d8c5fa6c/seed_42/result.json) | pareto_front | 0.942163 | 0.937331 | 0.941075 | 0.774564 | 0.594942 | 0.605097 | 0.591711 | 0.596674 | 895,255 | 238,748,544 | 21 | 2,1,3,1 / 16,32,64,128 / 5,5,3,5 / 0.2 |
| [`cab12a726f469f0c406dbb9568c0036cd937cb88f1269119219bcebfae88f06a`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/ga/pareto_cab12a726f469f0c406dbb9568c0036cd937cb88f1269119219bcebfae88f06a/seed_42/result.json) | pareto_front | 0.939603 | 0.932988 | 0.928797 | 0.749626 | 0.560966 | 0.595550 | 0.568242 | 0.656556 | 740,199 | 524,682,112 | 13 | 2,1,1,2 / 32,32,64,128 / 5,5,3,3 / 0.2 |
| [`2575803a34cf66014a4e17da04b5790a87035cca2456141e058a027dafc319b5`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/ga/pareto_2575803a34cf66014a4e17da04b5790a87035cca2456141e058a027dafc319b5/seed_42/result.json) | pareto_front | 0.943528 | 0.933277 | 0.928668 | 0.746633 | 0.505184 | 0.493206 | 0.533690 | 0.653092 | 1,216,231 | 605,422,464 | 12 | 2,1,2,2 / 32,32,128,128 / 5,3,3,3 / 0.1 |
| [`3f897c187d99e94cda96887f9afbee4f47779c78cd168e26444daf196c0d0d82`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/ga/pareto_3f897c187d99e94cda96887f9afbee4f47779c78cd168e26444daf196c0d0d82/seed_42/result.json) | pareto_front | 0.933746 | 0.930692 | 0.925867 | 0.730175 | 0.525268 | 0.560801 | 0.541514 | 0.691272 | 847,127 | 363,529,088 | 13 | 3,1,2,2 / 16,64,64,128 / 5,5,3,3 / 0.1 |
| [`0d622eea793a915d2b80c96ea72a3675751d36d6493f011a4ea52ce34e497f43`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/ga/pareto_0d622eea793a915d2b80c96ea72a3675751d36d6493f011a4ea52ce34e497f43/seed_42/result.json) | pareto_front | 0.931674 | 0.924679 | 0.922332 | 0.729177 | 0.509702 | 0.573835 | 0.516573 | 0.709016 | 862,871 | 233,505,664 | 12 | 2,1,1,2 / 16,32,128,128 / 5,5,3,3 / 0.2 |

### Random (7)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`a56a6f3b364c641baa50c91362a219dec9ba1bf31b8b50758bedd0a3ade9ed21`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/random/pareto_a56a6f3b364c641baa50c91362a219dec9ba1bf31b8b50758bedd0a3ade9ed21/seed_42/result.json) | pareto_front | 0.943516 | 0.941280 | 0.943729 | 0.783541 | 0.599852 | 0.596285 | 0.606176 | 0.584607 | 8,911,303 | 1,908,149,760 | 22 | 2,1,3,1 / 64,128,64,512 / 3,5,5,5 / 0.1 |
| [`3373083139c889ea72391a9feacae249a7bd316dca1e1ce5acb5e6a7b4b3fe58`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/random/pareto_3373083139c889ea72391a9feacae249a7bd316dca1e1ce5acb5e6a7b4b3fe58/seed_42/result.json) | pareto_front | 0.943950 | 0.940721 | 0.942935 | 0.784040 | 0.598125 | 0.602172 | 0.604652 | 0.592401 | 5,820,743 | 2,828,796,800 | 21 | 2,1,3,2 / 64,64,256,128 / 5,5,3,5 / 0.1 |
| [`4ef80a59c6f16e9d488cc089f125eedae65b0681af7f57b263b204b02106bc96`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/random/pareto_4ef80a59c6f16e9d488cc089f125eedae65b0681af7f57b263b204b02106bc96/seed_42/result.json) | pareto_front | 0.941979 | 0.941913 | 0.941257 | 0.778554 | 0.572598 | 0.570110 | 0.582601 | 0.582804 | 666,007 | 325,780,352 | 26 | 1,3,3,1 / 16,64,64,128 / 5,3,3,3 / 0.3 |
| [`5b34256c20b4bdb840ef4a32a46d91f1db4afd49e8168127dbc2ae946cb7db82`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/random/pareto_5b34256c20b4bdb840ef4a32a46d91f1db4afd49e8168127dbc2ae946cb7db82/seed_42/result.json) | pareto_front | 0.942842 | 0.937473 | 0.939248 | 0.767581 | 0.567870 | 0.571617 | 0.568997 | 0.595458 | 3,496,407 | 1,581,975,296 | 21 | 2,2,1,1 / 16,128,64,256 / 5,5,3,5 / 0.2 |
| [`90960b49a75e61b493a2228473788d0ae39f9ef30c41e6d80a4c84918da51afd`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/random/pareto_90960b49a75e61b493a2228473788d0ae39f9ef30c41e6d80a4c84918da51afd/seed_42/result.json) | pareto_front | 0.943026 | 0.938883 | 0.938042 | 0.772569 | 0.584512 | 0.585837 | 0.588219 | 0.619301 | 1,686,215 | 2,025,587,584 | 21 | 2,3,3,3 / 64,64,64,128 / 5,3,3,3 / 0.0 |
| [`4c9602d5d32c0fa7ddad3d3ce155cdd425391158e06899494c1748da3ee8beba`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/random/pareto_4c9602d5d32c0fa7ddad3d3ce155cdd425391158e06899494c1748da3ee8beba/seed_42/result.json) | pareto_front | 0.942830 | 0.936866 | 0.932747 | 0.772569 | 0.592370 | 0.594545 | 0.592872 | 0.627937 | 1,139,031 | 266,011,520 | 21 | 1,2,3,2 / 16,32,64,128 / 5,3,5,3 / 0.2 |
| [`8123736608ab343afc88d492cfeaed536fdb1781520386be151f1abf790d2ecf`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/random/pareto_8123736608ab343afc88d492cfeaed536fdb1781520386be151f1abf790d2ecf/seed_42/result.json) | pareto_front | 0.933764 | 0.929151 | 0.918283 | 0.728180 | 0.487056 | 0.503304 | 0.526492 | 0.721893 | 1,012,887 | 226,165,632 | 11 | 2,2,2,3 / 16,32,64,128 / 5,3,3,3 / 0.3 |

### Surrogate (10)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`48557b41a887b64374d12248af7d425eb2d557b85d695bef43187a174e18efd1`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/surrogate/pareto_48557b41a887b64374d12248af7d425eb2d557b85d695bef43187a174e18efd1/seed_42/result.json) | pareto_front | 0.941370 | 0.941869 | 0.939946 | 0.773566 | 0.572173 | 0.570888 | 0.577535 | 0.601188 | 1,222,151 | 1,794,900,864 | 26 | 2,1,1,1 / 64,32,64,128 / 5,3,5,5 / 0.3 |
| [`5ea3f3283079bc64da567f4e389d2fb8cde638a2a1d9b573c935ad3ce3e9060b`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/surrogate/pareto_5ea3f3283079bc64da567f4e389d2fb8cde638a2a1d9b573c935ad3ce3e9060b/seed_42/result.json) | pareto_front | 0.939082 | 0.940530 | 0.939847 | 0.776060 | 0.585898 | 0.600489 | 0.580970 | 0.598814 | 427,799 | 175,833,984 | 25 | 2,1,1,1 / 16,32,64,128 / 5,3,5,3 / 0.3 |
| [`36550dda5a83a306fdba0713c711ffea9ce259f229677716445aba6d0b8a3f8a`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/surrogate/pareto_36550dda5a83a306fdba0713c711ffea9ce259f229677716445aba6d0b8a3f8a/seed_42/result.json) | pareto_front | 0.937993 | 0.941622 | 0.934285 | 0.770574 | 0.608361 | 0.620820 | 0.604072 | 0.605551 | 365,031 | 166,069,120 | 21 | 1,3,1,1 / 32,32,64,128 / 3,3,3,3 / 0.3 |
| [`4c9602d5d32c0fa7ddad3d3ce155cdd425391158e06899494c1748da3ee8beba`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/surrogate/pareto_4c9602d5d32c0fa7ddad3d3ce155cdd425391158e06899494c1748da3ee8beba/seed_42/result.json) | pareto_front | 0.939150 | 0.936866 | 0.932747 | 0.772569 | 0.592370 | 0.594545 | 0.592872 | 0.627937 | 1,139,031 | 266,011,520 | 21 | 1,2,3,2 / 16,32,64,128 / 5,3,5,3 / 0.2 |
| [`61bb1c77ab0d4304d5875534fd7c20b0339ed0ce80ce6b7dfe98bf4b33b2f52f`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/surrogate/pareto_61bb1c77ab0d4304d5875534fd7c20b0339ed0ce80ce6b7dfe98bf4b33b2f52f/seed_42/result.json) | pareto_front | 0.943449 | 0.934084 | 0.932026 | 0.759102 | 0.562729 | 0.643173 | 0.550813 | 0.619407 | 9,265,767 | 946,210,560 | 12 | 3,1,3,3 / 32,32,64,256 / 3,3,5,5 / 0.0 |
| [`4ffd382e78f737ab12f8fd47319529dd0fb57541c531e0b80d13e1355e5103ee`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/surrogate/pareto_4ffd382e78f737ab12f8fd47319529dd0fb57541c531e0b80d13e1355e5103ee/seed_42/result.json) | pareto_front | 0.940162 | 0.937144 | 0.928769 | 0.766085 | 0.554082 | 0.626166 | 0.528650 | 0.666656 | 2,375,015 | 352,716,544 | 16 | 1,3,2,2 / 32,32,64,256 / 3,3,5,3 / 0.2 |
| [`841e1042c921511c04b221a787784faf6aaf6129b4caa46cde129fdf842a1e72`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/surrogate/pareto_841e1042c921511c04b221a787784faf6aaf6129b4caa46cde129fdf842a1e72/seed_42/result.json) | pareto_front | 0.942772 | 0.932928 | 0.928364 | 0.771571 | 0.596651 | 0.625108 | 0.575564 | 0.662388 | 1,496,967 | 562,824,064 | 21 | 1,3,1,1 / 64,32,128,128 / 3,3,5,5 / 0.3 |
| [`3fcf4d5deb061d9e9a6f9f8eed767fb1b373a5be73041aa209b9565ffdaea3d4`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/surrogate/pareto_3fcf4d5deb061d9e9a6f9f8eed767fb1b373a5be73041aa209b9565ffdaea3d4/seed_42/result.json) | pareto_front | 0.936619 | 0.934166 | 0.927595 | 0.718703 | 0.552005 | 0.553478 | 0.583040 | 0.710849 | 728,919 | 161,153,920 | 16 | 1,2,1,2 / 16,32,64,128 / 5,3,5,3 / 0.3 |
| [`94683941994c3485805eacb82aebce9973c890a63465424efc7d6a5da993509e`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/surrogate/pareto_94683941994c3485805eacb82aebce9973c890a63465424efc7d6a5da993509e/seed_42/result.json) | pareto_front | 0.943028 | 0.930597 | 0.926334 | 0.743641 | 0.524013 | 0.520406 | 0.564291 | 0.720424 | 3,760,743 | 593,889,024 | 16 | 3,1,3,3 / 32,32,64,256 / 3,3,5,3 / 0.0 |
| [`bf784b9afc60e1fac2d80b3fd87ac6ef3c93167ee25dc02bee5f4a8a8e8641ae`](hardware_aware/test_eval_ga_hyperparam/seed_42/run_20261126_230147_788765/surrogate/pareto_bf784b9afc60e1fac2d80b3fd87ac6ef3c93167ee25dc02bee5f4a8a8e8641ae/seed_42/result.json) | pareto_front | 0.936153 | 0.932975 | 0.925694 | 0.741147 | 0.511435 | 0.506806 | 0.561961 | 0.685013 | 308,439 | 64,684,928 | 17 | 1,1,1,1 / 16,32,64,128 / 3,3,3,3 / 0.5 |

## Các lượt test hardware-aware lưu theo vai trò chọn mẫu

Các lượt chạy mang nhãn như best_auc, min_macs hoặc balanced_1 được lưu riêng. Một kiến trúc có thể xuất hiện nhiều lần với cùng mã.

### GA (3)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`0d622eea793a915d2b80c96ea72a3675751d36d6493f011a4ea52ce34e497f43`](hardware_aware/test_eval/seed_42/ga/ga_min_macs/seed_42/result.json) | ga_min_macs | 0.931674 | 0.935351 | 0.927344 | 0.756608 | 0.482368 | 0.515275 | 0.464770 | 0.636800 | 862,871 | 233,505,664 | 12 | 2,1,1,2 / 16,32,128,128 / 5,5,3,3 / 0.2 |
| [`cab12a726f469f0c406dbb9568c0036cd937cb88f1269119219bcebfae88f06a`](hardware_aware/test_eval/seed_42/ga/ga_min_parameters/seed_42/result.json) | ga_min_parameters | 0.939603 | 0.933023 | 0.926222 | 0.757606 | 0.510283 | 0.583009 | 0.507704 | 0.646123 | 740,199 | 524,682,112 | 17 | 2,1,1,2 / 32,32,64,128 / 5,5,3,3 / 0.2 |
| [`2575803a34cf66014a4e17da04b5790a87035cca2456141e058a027dafc319b5`](hardware_aware/test_eval/seed_42/ga/ga_best_auc/seed_42/result.json) | ga_best_auc | 0.943528 | 0.936090 | 0.923287 | 0.753117 | 0.508523 | 0.515395 | 0.509369 | 0.658121 | 1,216,231 | 605,422,464 | 12 | 2,1,2,2 / 32,32,128,128 / 5,3,3,3 / 0.1 |

### Random (3)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`3373083139c889ea72391a9feacae249a7bd316dca1e1ce5acb5e6a7b4b3fe58`](hardware_aware/test_eval/seed_42/random/random_best_auc/seed_42/result.json) | random_best_auc | 0.943950 | 0.938023 | 0.940089 | 0.791022 | 0.586639 | 0.698069 | 0.561759 | 0.598418 | 5,820,743 | 2,828,796,800 | 22 | 2,1,3,2 / 64,64,256,128 / 5,5,3,5 / 0.1 |
| [`4ef80a59c6f16e9d488cc089f125eedae65b0681af7f57b263b204b02106bc96`](hardware_aware/test_eval/seed_42/random/random_min_parameters/seed_42/result.json) | random_min_parameters | 0.941979 | 0.943270 | 0.933665 | 0.782544 | 0.549650 | 0.607218 | 0.528274 | 0.594584 | 666,007 | 325,780,352 | 26 | 1,3,3,1 / 16,64,64,128 / 5,3,3,3 / 0.3 |
| [`8123736608ab343afc88d492cfeaed536fdb1781520386be151f1abf790d2ecf`](hardware_aware/test_eval/seed_42/random/random_min_macs/seed_42/result.json) | random_min_macs | 0.933764 | 0.928844 | 0.922088 | 0.755611 | 0.479961 | 0.517395 | 0.465761 | 0.646063 | 1,012,887 | 226,165,632 | 17 | 2,2,2,3 / 16,32,64,128 / 5,3,3,3 / 0.3 |

### Surrogate (3)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`61bb1c77ab0d4304d5875534fd7c20b0339ed0ce80ce6b7dfe98bf4b33b2f52f`](hardware_aware/test_eval/seed_42/surrogate/surrogate_best_auc/seed_42/result.json) | surrogate_best_auc | 0.943449 | 0.937196 | 0.935725 | 0.772569 | 0.562959 | 0.623913 | 0.545486 | 0.607160 | 9,265,767 | 946,210,560 | 21 | 3,1,3,3 / 32,32,64,256 / 3,3,5,5 / 0.0 |
| [`bf784b9afc60e1fac2d80b3fd87ac6ef3c93167ee25dc02bee5f4a8a8e8641ae`](hardware_aware/test_eval/seed_42/surrogate/surrogate_min_parameters/seed_42/result.json) | surrogate_min_parameters | 0.936153 | 0.933502 | 0.926825 | 0.754613 | 0.453732 | 0.493961 | 0.446080 | 0.657697 | 308,439 | 64,684,928 | 19 | 1,1,1,1 / 16,32,64,128 / 3,3,3,3 / 0.5 |
| [`841e1042c921511c04b221a787784faf6aaf6129b4caa46cde129fdf842a1e72`](hardware_aware/test_eval/seed_42/surrogate/surrogate_balanced_1/seed_42/result.json) | surrogate_balanced_1 | 0.942772 | 0.930642 | 0.926090 | 0.765087 | 0.509030 | 0.719223 | 0.476332 | 0.650856 | 1,496,967 | 562,824,064 | 13 | 1,3,1,1 / 64,32,128,128 / 3,3,5,5 / 0.3 |

## Kết quả lưu trữ trước hardware-aware

Mỗi phương pháp có một kiến trúc đã test, được chọn theo validation macro AUC cao nhất. Mã được tính từ kiến trúc trong JSON gốc. Các front lưu trữ có 5 điểm GA, 4 điểm Random và 4 điểm Surrogate.

### GA (1)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`57aa4580ab5fd950c6834ae985c040c6a16f90f693774f3715d033f9168ec68b`](archive_before_hardware_aware_2026-11-25/test_eval/ga/seed_42/result.json) | maximum_validation_macro_auc_ovr | 0.944951 | 0.942466 | 0.936426 | 0.788030 | 0.591896 | 0.636629 | 0.567382 | 0.610942 | 2,768,199 | — | 21 | 1,1,2,2 / 64,64,64,256 / 5,5,5,3 / 0.2 |

### Random (1)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`3373083139c889ea72391a9feacae249a7bd316dca1e1ce5acb5e6a7b4b3fe58`](archive_before_hardware_aware_2026-11-25/test_eval/random/seed_42/result.json) | maximum_validation_macro_auc_ovr | 0.943950 | 0.938023 | 0.940089 | 0.791022 | 0.586639 | 0.698069 | 0.561759 | 0.598418 | 5,820,743 | — | 22 | 2,1,3,2 / 64,64,256,128 / 5,5,3,5 / 0.1 |

### Surrogate (1)

| Mã front / JSON gốc | Lượt test | Valid AUC (search) | Valid AUC (mô hình test) | Test AUC | Accuracy | Macro F1 | Macro precision | Macro recall | Loss | Tham số | MACs | Epoch tốt nhất | Kiến trúc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [`92a1786debd11e7d9b164f730c8d47cc856a87359f28b68b44183f9cbe18c667`](archive_before_hardware_aware_2026-11-25/surrogate_search/test_eval/seed_42/result.json) | maximum_validation_macro_auc_ovr | 0.943681 | 0.936620 | 0.926343 | 0.773067 | 0.541423 | 0.643006 | 0.511749 | 0.644258 | 444,775 | — | 21 | 1,2,1,1 / 32,32,64,128 / 3,3,5,3 / 0.2 |

Kiến trúc được ghi theo thứ tự stage blocks / stage channels / kernel sizes / dropout. Các chỉ số phân loại dùng thang 0–1. JSON của các lượt huấn luyện lại còn có recall theo từng lớp.

Baseline và các trial dò siêu tham số trên kiến trúc baseline nằm ngoài phạm vi Pareto front kiến trúc.
