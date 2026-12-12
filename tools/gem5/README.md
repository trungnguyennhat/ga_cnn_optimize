# Benchmark Pareto front trên gem5

## Các kiến trúc được chọn

Benchmark gồm 11 checkpoint seed 42 từ Pareto front ban đầu (2 Random, 5 Surrogate, 3 MOEA/D và 1 GA) và một checkpoint SPEA2 seed 42 từ lượt tìm kiếm batch size 64. Front ban đầu được lọc từ 32 lượt test hardware-aware sau khi gộp các bản lưu trùng. Ba mục tiêu là tối đa hóa test macro AUC OvR, tối thiểu hóa số tham số và tối thiểu hóa MACs. Một kiến trúc được giữ nếu không có kiến trúc khác ngang bằng hoặc tốt hơn ở cả ba mục tiêu và tốt hơn ở ít nhất một mục tiêu. [Báo cáo Pareto front](../../results/pareto_front_test_eval.md)
| Phương thức tìm kiếm | Mã kiến trúc | Test AUC ↑ | Tham số ↓ | MACs ↓ |
|---|---|---:|---:|---:|
| Random | `a56a6f3b364c` | 0,942952 | 8.911.303 | 1.908.149.760 |
| SPEA2 | `24b42c394e39` | 0,942022 | 3.124.903 | 872.810.240 |
| Random | `3373083139c8` | 0,940089 | 5.820.743 | 2.828.796.800 |
| Surrogate | `48557b41a887` | 0,938815 | 1.222.151 | 1.794.900.864 |
| MOEA/D | `c888593ab6df` | 0,938265 | 870.567 | 409.338.752 |
| MOEA/D | `3e2b297a9363` | 0,937929 | 796.583 | 333.841.280 |
| MOEA/D | `53a00827992b` | 0,936254 | 487.047 | 406.586.240 |
| GA | `af7356ed6121` | 0,935971 | 895.255 | 238.748.544 |
| Surrogate | `5ea3f3283079` | 0,935504 | 427.799 | 175.833.984 |
| Surrogate | `36550dda5a83` | 0,933159 | 365.031 | 166.069.120 |
| Surrogate | `3fcf4d5deb06` | 0,926997 | 728.919 | 161.153.920 |
| Surrogate | `bf784b9afc60` | 0,926825 | 308.439 | 64.684.928 |


## Cấu hình

gem5 v25.0.0.0 chạy chế độ ARM AArch64 Syscall Emulation, một nhân O3 ở 2,4 GHz, L1I/L1D 64 KiB, L2 512 KiB và 4 GiB DDR4-2400. Đây là cấu hình ARM tham chiếu Raspberry Pi 5. Raspberry Pi 5 thực tế dùng Cortex-A76, LPDDR4X-4267 và L3 dùng chung 2 MiB. [Thông số Raspberry Pi 5](https://www.raspberrypi.com/products/raspberry-pi-5/)

Bộ mô phỏng chạy trên Ubuntu 24.04 qua WSL2 theo hướng dẫn bên dưới. Cấu hình dùng DDR4 một kênh và hai cấp cache riêng của nhân. Chương trình suy luận được biên dịch chéo cho Armv8-A, liên kết tĩnh với ncnn 20250503 và chạy FP32 trên một luồng CPU. Mỗi mô hình nhận cùng một ảnh RGB DermaMNIST 64×64 đã chuẩn hóa, chỉ số 0 trong tập test. Chương trình đối chiếu 7 logit của ncnn với PyTorch trước khi ghi kết quả. [Cấu hình gem5](pi5_se.py) · [Script build](setup.sh) · [Chương trình suy luận](inference.cpp)

## Chuẩn bị

Trong PowerShell tại thư mục repo, dùng môi trường Python hiện có để export. Chỉ cài Ubuntu nếu máy chưa có distro WSL2.

```powershell
wsl --install -d Ubuntu-24.04
.\.venv\Scripts\python.exe -m src.gem5_benchmark export
```

Trong Ubuntu 24.04, cài các gói build. Nếu phiên Ubuntu đang chạy dưới tài khoản root thì bỏ `sudo`.

```bash
sudo apt-get update
sudo apt-get install -y build-essential git scons m4 zlib1g-dev python3-dev \
  python3-venv libprotobuf-dev protobuf-compiler libprotoc-dev \
  libgoogle-perftools-dev libboost-dev libhdf5-dev libcapstone-dev \
  libpng-dev libelf-dev pkg-config cmake g++-aarch64-linux-gnu
cd /mnt/c/Users/long3/Documents/ga_cnn_optimize
bash tools/gem5/setup.sh
```

Script lưu source và binary trong `~/edge-gem5` trên filesystem Linux. Cả hai script hỗ trợ `EDGE_GEM5_DIR` để chọn thư mục khác. Có thể giảm số tác vụ build bằng `EDGE_GEM5_JOBS=2 bash tools/gem5/setup.sh`. [Hướng dẫn build gem5](https://www.gem5.org/documentation/general_docs/building)

## Chạy

```bash
bash tools/gem5/run.sh --cpu atomic --limit 1
bash tools/gem5/run.sh --cpu o3
```

Lệnh đầu kiểm tra pipeline với model ít MACs nhất. Lệnh thứ hai chạy cả 11 model, tối đa ba tiến trình gem5 đồng thời trên máy chủ. Mỗi tiến trình vẫn mô phỏng một nhân ARM. Dùng `--jobs 1` để chạy tuần tự hoặc `--input-index N` ở cả bước export và bước run để chọn ảnh test khác.

## Kết quả mô phỏng O3

Độ trễ và số lệnh mô phỏng được đo trong một lần gọi ncnn `extract` sau khi mô hình và ảnh đã được nạp. Độ trễ tính bằng `1000 × simTicks / simFreq` từ khối thống kê ghi ngay sau lần gọi. Test AUC trong bảng là macro AUC OvR đã lưu từ lần đánh giá trên tập test. Mỗi mô hình có `benchmark.json` và `stats.txt` trong thư mục kết quả. [CSV tổng hợp](../../results/hardware_aware/test_eval_all_fronts/gem5_pi5/o3/0/summary.csv) · [Tài liệu m5ops](https://www.gem5.org/documentation/general_docs/m5ops/)

Bảng liệt kê 12 kiến trúc theo độ trễ tăng dần, gồm 11 mẫu từ Pareto front ban đầu và checkpoint SPEA2 bổ sung từ lượt tìm kiếm batch size 64. Mã SHA-256 được rút gọn còn 12 ký tự.

| Phương pháp | Mã kiến trúc | Độ trễ (ms) ↓ | Số lệnh | Test AUC ↑ | Tham số ↓ | MACs ↓ |
|---|---|---:|---:|---:|---:|---:|
| Surrogate | `bf784b9afc60` | 4,216 | 13.558.341 | 0,926825 | 308.439 | 64.684.928 |
| Surrogate | `3fcf4d5deb06` | 7,093 | 41.778.239 | 0,926997 | 728.919 | 161.153.920 |
| Surrogate | `5ea3f3283079` | 7,098 | 52.049.323 | 0,935504 | 427.799 | 175.833.984 |
| GA | `af7356ed6121` | 8,511 | 64.596.093 | 0,935971 | 895.255 | 238.748.544 |
| Surrogate | `36550dda5a83` | 8,808 | 26.440.707 | 0,933159 | 365.031 | 166.069.120 |
| MOEA/D | `3e2b297a9363` | 14,893 | 64.745.034 | 0,937929 | 796.583 | 333.841.280 |
| MOEA/D | `53a00827992b` | 16,422 | 48.569.601 | 0,936254 | 487.047 | 406.586.240 |
| MOEA/D | `c888593ab6df` | 17,603 | 72.376.269 | 0,938265 | 870.567 | 409.338.752 |
| SPEA2 | `24b42c394e39` | 34,239 | 252.120.266 | 0,942022 | 3.124.903 | 872.810.240 |
| Surrogate | `48557b41a887` | 56,251 | 539.816.711 | 0,938815 | 1.222.151 | 1.794.900.864 |
| Random | `a56a6f3b364c` | 70,458 | 449.325.431 | 0,942952 | 8.911.303 | 1.908.149.760 |
| Random | `3373083139c8` | 89,173 | 688.792.472 | 0,940089 | 5.820.743 | 2.828.796.800 |

## Kết quả CPU và DRAM mô phỏng O3

Kết quả của 12 kiến trúc trên một nhân ARM O3 và 4 GiB DDR4, theo thứ tự độ trễ tăng dần. Các bộ đếm được reset trước và ghi ngay sau một lần gọi ncnn `extract`. Độ trễ và số lệnh của cùng lần đo nằm trong bảng phía trên.

| Mã kiến trúc | Chu kỳ CPU | Chu kỳ CPU idle | Chu kỳ CPU không idle (%) | IPC | CPI | Đọc DRAM (MiB) | Ghi DRAM (MiB) | Băng thông đọc (MiB/s) | Băng thông ghi (MiB/s) | Mức sử dụng bus DRAM (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf784b9afc60` | 10.111.048 | 94.493 | 99,07 | 1,342 | 0,745 | 20,33 | 9,45 | 4.822,47 | 2.241,75 | 38,47 |
| `3fcf4d5deb06` | 17.009.674 | 112.917 | 99,34 | 2,456 | 0,407 | 27,84 | 9,69 | 3.924,43 | 1.365,99 | 28,83 |
| `5ea3f3283079` | 17.020.442 | 104.841 | 99,38 | 3,058 | 0,327 | 18,44 | 8,58 | 2.597,64 | 1.208,35 | 20,74 |
| `af7356ed6121` | 20.410.663 | 96.163 | 99,53 | 3,165 | 0,316 | 20,50 | 8,68 | 2.408,49 | 1.020,20 | 18,66 |
| `36550dda5a83` | 21.121.289 | 105.211 | 99,50 | 1,252 | 0,799 | 44,91 | 19,99 | 5.098,79 | 2.269,43 | 40,14 |
| `3e2b297a9363` | 35.714.485 | 112.614 | 99,68 | 1,813 | 0,552 | 72,66 | 24,17 | 4.879,04 | 1.622,72 | 35,40 |
| `53a00827992b` | 39.381.554 | 104.521 | 99,73 | 1,234 | 0,811 | 90,83 | 31,03 | 5.531,17 | 1.889,73 | 40,46 |
| `c888593ab6df` | 42.214.278 | 114.062 | 99,73 | 1,715 | 0,583 | 90,56 | 29,07 | 5.144,19 | 1.651,39 | 36,98 |
| `24b42c394e39` | 82.107.149 | 78.341 | 99,90 | 3,071 | 0,326 | 119,81 | 23,53 | 3.499,24 | 687,27 | 22,83 |
| `48557b41a887` | 134.893.327 | 82.318 | 99,94 | 4,002 | 0,250 | 119,12 | 24,19 | 2.117,69 | 430,02 | 13,90 |
| `a56a6f3b364c` | 168.963.293 | 82.683 | 99,95 | 2,659 | 0,376 | 282,88 | 57,39 | 4.014,84 | 814,60 | 26,33 |
| `3373083139c8` | 213.844.862 | 103.556 | 99,95 | 3,221 | 0,310 | 358,14 | 43,52 | 4.016,21 | 488,01 | 24,54 |

- **Chu kỳ CPU** là số chu kỳ của nhân ARM mô phỏng trong một lần `extract`. Với cùng xung nhịp 2,4 GHz, ít chu kỳ hơn tương ứng với thời gian suy luận ngắn hơn.
- **Chu kỳ CPU idle** đếm thời gian nhân ở trạng thái rỗi và gem5 không lập lịch cho nhân chạy. **Chu kỳ CPU không idle (%)** được tính bằng `100 × (1 − idleCycles / numCycles)`. Tỷ lệ này vẫn tính những chu kỳ pipeline bị stall, chẳng hạn khi chờ dữ liệu, nên có thể gần 100% ngay cả khi nhiều chu kỳ không hoàn tất lệnh nào.
- **IPC** là số lệnh kiến trúc hoàn tất trung bình mỗi chu kỳ. **CPI** là số chu kỳ trung bình trên mỗi lệnh. CPU O3 có thể hoàn tất nhiều lệnh trong một chu kỳ, nên IPC có thể lớn hơn 1 và CPI nhỏ hơn 1. IPC cao hơn vẫn có thể đi kèm độ trễ dài hơn nếu mô hình cần thực thi nhiều lệnh hơn.
- **Đọc DRAM và ghi DRAM (MiB)** là tổng lượng dữ liệu truyền theo mỗi chiều trong khoảng đo. Đọc lặp lại cùng một vùng nhớ vẫn làm tăng lưu lượng. Dung lượng RAM cấu hình là 4 GiB cho cả 12 mô hình. Mức RAM resident và đỉnh bộ nhớ cấp phát của từng mô hình chưa được đo.
- **Băng thông đọc và ghi (MiB/s)** là lưu lượng tương ứng chia cho thời gian mô phỏng của lần `extract`. **Mức sử dụng bus DRAM (%)** là tỷ lệ băng thông đọc và ghi cộng lại so với băng thông đỉnh lý thuyết của bus dữ liệu DRAM theo bộ đếm gem5.

Ví dụ, `bf784b9afc60` dùng khoảng 10,11 triệu chu kỳ và đạt 1,342 lệnh mỗi chu kỳ. Trong 4,216 ms mô phỏng, lượt suy luận đọc 20,33 MiB và ghi 9,45 MiB, tương ứng với băng thông trung bình khoảng 4.822 MiB/s khi đọc và 2.242 MiB/s khi ghi.

Với SPEA2 `24b42c394e39`, tỷ lệ miss trên tổng lượt truy cập L1D là 7,97% và L2 là 48,65%. DRAM phục vụ 1.960.636 burst đọc với tổng băng thông đọc và ghi là 4.389,87 MB/s theo đơn vị thập phân. [Thống kê SPEA2](../../results/hardware_aware/test_eval_all_fronts/gem5_pi5/o3/0/spea2/24b42c394e39e8840f071552f7772ac18c33eb1d3e2fa83f039fab3fbaa40ff4/stats.txt)

## Nhận xét

- Độ trễ trải từ 4,216 đến 89,173 ms. Surrogate `bf784b9afc60` nhanh nhất và có ít tham số, MACs và lệnh mô phỏng nhất. Random `a56a6f3b364c` đạt AUC cao nhất (0,942952) với độ trễ 70,458 ms.
- Trong nhóm dưới 10 ms, GA `af7356ed6121` có AUC cao nhất (0,935971). Surrogate `5ea3f3283079` giảm khoảng 16,6% độ trễ so với mẫu GA này, với AUC thấp hơn khoảng 0,000468 tính từ số liệu gốc. Ba mẫu MOEA/D nằm trong khoảng 14,893–17,603 ms và đạt AUC từ 0,936254 đến 0,938265.
- MACs và số lệnh có thể cho thứ hạng khác độ trễ. Surrogate `36550dda5a83` có ít MACs và ít lệnh hơn `5ea3f3283079` nhưng mất 8,808 ms so với 7,098 ms. Nếu chỉ xét AUC và độ trễ, Random `3373083139c8` kém hơn `a56a6f3b364c` ở cả hai mục tiêu. Mẫu này vẫn có mặt trên front ban đầu nhờ số tham số thấp hơn.
- SPEA2 `24b42c394e39` đạt AUC 0,942022 với độ trễ mô phỏng 34,239 ms.
- Kết quả phản ánh một lần suy luận trên cùng một ảnh và cấu hình O3 một nhân. Đo trên Raspberry Pi 5 thực tế sẽ cần một thí nghiệm riêng.
