# Benchmark Pareto front trên gem5

Benchmark dùng 11 checkpoint seed 42 trong mục “Pareto front theo kết quả test hardware-aware”. Mỗi model nhận cùng một ảnh test DermaMNIST 64×64 (mặc định ảnh số 0), với chuẩn hóa từ pipeline test. Chương trình kiểm tra 7 logit của ncnn FP32 với PyTorch trước khi ghi kết quả.

## Cấu hình

gem5 v25.0.0.0 chạy chế độ ARM AArch64 Syscall Emulation, một nhân O3 ở 2,4 GHz, L1I/L1D 64 KiB, L2 512 KiB và 4 GiB DDR4-2400. Đây là cấu hình ARM tham chiếu Raspberry Pi 5. Raspberry Pi 5 thực tế dùng Cortex-A76, LPDDR4X-4267 và L3 dùng chung 2 MiB. [Thông số Raspberry Pi 5](https://www.raspberrypi.com/products/raspberry-pi-5/)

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

Kết quả O3 nằm trong `results/hardware_aware/test_eval_all_fronts/gem5_pi5/o3/0/`. Mỗi model có `benchmark.json`, `simulator.log`, `conversion.log`, `stats.txt` và cấu hình gem5. `summary.csv` tổng hợp latency mô phỏng, số lệnh, test AUC đã lưu, số tham số và MACs. Latency bao gồm một lần gọi ncnn `extract` sau khi đã nạp model và input, tính bằng `1000 × simTicks / simFreq` từ block thống kê được dump tại cuối inference. [Tài liệu m5ops](https://www.gem5.org/documentation/general_docs/m5ops/)
