# Chạy SPEA2 trên Windows

Hướng dẫn dùng PowerShell và GPU NVIDIA. Lượt chính dùng **batch 64** để so trực tiếp với NSGA-II ba mục tiêu và MOEA/D của nhóm. SPEA2 tìm kiến trúc ResNet trong không gian 13 gene với ReLU cố định, tối đa hóa validation macro AUC và tối thiểu hóa số tham số, MACs.

## 1. Lấy code và kiểm tra GPU

Nếu chưa có repo, mở PowerShell ở ổ muốn lưu rồi chạy:

```powershell
git clone --branch spea2-search https://github.com/trungnguyennhat/ga_cnn_optimize.git
Set-Location ga_cnn_optimize
```

Nếu đã clone repo, mở PowerShell ở thư mục gốc của repo:

```powershell
git fetch origin
git switch spea2-search
git pull --ff-only
```

Dùng Python 3.12 để cài các phiên bản thư viện đã ghim trong repo. Nếu đã có môi trường đang chạy được repo bằng CUDA, có thể dùng Python của môi trường đó cho các lệnh tiếp theo.

```powershell
py -3.12 -m venv .venv
$python = Join-Path $PWD.Path '.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
nvidia-smi
& $python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.cuda.get_device_name(0))"
```

Lệnh kiểm tra cuối phải in tên GPU rồi kết thúc thành công. Nếu báo `CUDA is unavailable`, kiểm tra lại driver NVIDIA và đường dẫn Python đang dùng trước khi bắt đầu chạy.

## 2. Đặt dữ liệu

Nếu chưa có file, đoạn lệnh sau tải DermaMNIST 64×64 vào đúng vị trí. Nếu file đã có, nó chỉ kiểm tra checksum.

```powershell
$dataset = Join-Path $PWD.Path 'data\dermamnist_64.npz'
if (-not (Test-Path -LiteralPath $dataset)) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dataset) | Out-Null
    Invoke-WebRequest -Uri 'https://zenodo.org/records/10519652/files/dermamnist_64.npz?download=1' -OutFile $dataset
}
if ((Get-FileHash -Algorithm MD5 -LiteralPath $dataset).Hash -ne 'B70A2F5635C6199AEAA28C31D7202E1F') {
    throw 'Checksum DermaMNIST 64x64 khong khop. Kiem tra lai file NPZ.'
}
```

## 3. Chạy trên GPU

Chạy các lệnh từ thư mục gốc của repo. Kết quả được ghi ra thư mục `ga_cnn_runs` nằm cạnh repo, trên cùng ổ đĩa. Có thể đổi `$outputRoot` sang ổ còn trống nếu cần.

**Chạy thử** bằng 4 kiến trúc, 1 epoch mỗi kiến trúc, **batch 64** để kiểm tra cấu hình GPU sẽ dùng ở lượt chính.

```powershell
$python = Join-Path $PWD.Path '.venv\Scripts\python.exe'
$outputRoot = Join-Path (Split-Path -Parent $PWD.Path) 'ga_cnn_runs'
$smoke = Join-Path $outputRoot 'spea2_batch64_smoke'
& $python -m src.spea2_search.run_search --seed 42 --budget 4 --epochs 1 --population-size 2 --archive-size 2 --batch-size 64 --device cuda --output-dir $smoke
```

Khi có `seed_42/summary.json` và đủ 4 lượt, chạy **lượt chính**. Lượt này bắt đầu từ đầu và dùng cache riêng.

```powershell
$official = Join-Path $outputRoot 'spea2_batch64'
& $python -m src.spea2_search.run_search --seed 42 --budget 60 --epochs 20 --population-size 10 --archive-size 10 --batch-size 64 --device cuda --output-dir $official
```

Nếu phải dừng giữa chừng, chạy lại cùng lệnh và cùng thư mục output. Chương trình đọc lại các kiến trúc đã lưu và huấn luyện lại kiến trúc còn dang dở từ epoch 1. Nếu batch 64 báo hết VRAM, hãy đóng các tác vụ dùng GPU rồi thử lại. Nếu vẫn lỗi, dùng máy có thêm VRAM cho lượt so sánh chính. Kết quả batch 16 dùng cho đối chứng batch 16.

## 4. Đọc và gửi kết quả

Khi log báo `evaluation=60/60` và in đường dẫn `summary=`, mở file tổng hợp:

```powershell
$path = Join-Path $official 'seed_42\summary.json'
$summary = Get-Content -Raw -LiteralPath $path | ConvertFrom-Json
$summary.config | Select-Object seed, batch_size, epochs, budget, device
$summary.evaluated | Sort-Object val_macro_auc_ovr -Descending | Select-Object -First 1 evaluation, val_macro_auc_ovr, parameter_count, macs
$summary.best_compact | Select-Object evaluation, val_macro_auc_ovr, parameter_count, macs
```

- `pareto_front` là các kiến trúc không bị lấn át khi xét toàn bộ lượt chạy.
- `selection_archive` là tập SPEA2 dùng để chọn bố mẹ.
- `best_compact` là mô hình có AUC cao nhất trong nhóm dưới **1 triệu tham số và 500 triệu MACs**. Nếu nhóm này rỗng thì giá trị là `null`.

Gửi `summary.json` và thư mục `evaluations/` cho người tổng hợp. Các chỉ số trong lượt tìm kiếm đều đo trên tập validation. [Kết quả SPEA2 batch 16 đã có](results/hardware_aware/spea2_search/README.md) · [GUIDE của dự án](GUIDE.md)
