# Báo cáo Day 22 · Nhánh AV · Trần Duy Thành · 2A202603919

Môi trường: Python 3.11.9, numpy 2.4.6, scipy 1.17.1, máy Intel64 Family 6 Model 140 Stepping 1 (8 luồng, Windows). Lệnh đã chạy: `python run_all.py all`, `python run_all.py select`, `python run_all.py reliability`, `python verify.py --rerun`.

## 1. Giai đoạn gây nhiều lỗi nhất

Bảng FN theo giai đoạn và FP theo loại, tổng hợp trên seed 0–4 với pipeline mặc định (`grid 0.3 m`, `ground_dist 0.15 m`, `lshape`, lấy từ `results.json["failures"]`):

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
|---|---:|---:|---:|---:|---:|---:|
| easy | 0 | 2 | 0 | 40 | 105 | 2709 |
| hard | 0 | 4 | 20 | 124 | 213 | 4340 |

Nhận xét (vì sao precision thấp dù recall cao):
- **Giai đoạn gây nhiều FN nhất là `box_or_merge`**: chiếm `40/42` (`0.9524`) tổng FN ở mức `easy` và `124/148` (`0.8378`) ở mức `hard`. Kế đến ở mức `hard` là `size_filter` (`20/148`, chiếm `0.1351`), trong khi `FN ground = 0` ở cả hai mức vì mặt đường tổng hợp phẳng và RANSAC 300 vòng tìm mặt phẳng rất chính xác. Nguyên nhân chính của `box_or_merge` là các xe ở gần nhau bị gom chung vào một cụm lớn, hoặc xe ở xa/bị che khuất chỉ còn một góc bề mặt khiến tâm hộp L-shape lệch quá ngưỡng ghép cặp `2.0 m`.
- **Precision rất thấp dù Recall cao**: trên tập `easy` đạt `R = 0.8333` nhưng `P = 0.0694`; trên `hard` đạt `R = 0.7098` nhưng `P = 0.0737`. Lý do trực tiếp là **`FP clutter` áp đảo** (`2709/2814` ≈ `0.9627` ở `easy` và `4340/4553` ≈ `0.9532` ở `hard`). Pipeline hình học cổ điển không có phân loại ngữ nghĩa nên mọi cột đèn, cây, tường hoặc vật tĩnh không có nhãn nhưng lọt bộ lọc kích thước đều trở thành dương tính giả. Phần FP còn lại là `near_object` (`105` ở `easy`, `213` ở `hard`) do một xe bị tách thành nhiều cụm mảnh.

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Các dòng tiêu biểu từ `results.json["sweep"]["mean_over_seeds"]` (trung bình trên seed 0–4, trích từ 180 dòng `results/sweep.csv`):

| Mức | Thuật toán | `cluster_dist` (m) | `ground_dist` (m) | P | R | mean IoU | ms/frame |
|---|---|---:|---:|---:|---:|---:|---:|
| easy | grid | 0.3 | 0.08 | 0.0692 | 0.8303 | 0.6284 | 36.85 |
| easy | grid | 0.3 | 0.15 | 0.0691 | 0.8303 | 0.6281 | 35.16 |
| easy | grid | 0.3 | 0.30 | 0.0692 | 0.8303 | 0.6270 | 38.17 |
| easy | grid | 0.2 | 0.15 | 0.0462 | 0.8748 | 0.4114 | 39.77 |
| easy | grid | 0.5 | 0.15 | 0.0851 | 0.7604 | 0.8253 | 33.81 |
| hard | grid | 0.2 | 0.15 | 0.0606 | 0.7982 | 0.3301 | 67.84 |
| hard | grid | 0.3 | 0.15 | 0.0736 | 0.7101 | 0.4824 | 61.83 |
| hard | grid | 0.5 | 0.15 | 0.0785 | 0.5721 | 0.6878 | 54.16 |

Tham số nào quan trọng hơn, và khoảng cách gom cụm nhỏ / lớn gây lỗi gì:
- **Khoảng cách gom cụm (`cluster_dist`) ảnh hưởng lớn hơn hẳn** so với ngưỡng mặt đường (`ground_dist`). Khi giữ cố định `grid 0.3 m` và đổi `ground_dist` qua `{0.08, 0.15, 0.30} m`, Recall giữ nguyên `0.8303` ở `easy` (và chỉ dao động `0.7101–0.7121` ở `hard`), mean IoU chỉ lệch dưới `0.003`. Nguyên nhân là mặt đường tổng hợp phẳng nên RANSAC ước lượng mặt phẳng ổn định, còn ngưỡng tách điểm vật thể nằm ở `h_min = 0.25 m`. Ngược lại, đổi `cluster_dist` làm Recall biến thiên hơn `0.11` ở `easy` (`0.8748` xuống `0.7604`), hơn `0.22` ở `hard` (`0.7982` xuống `0.5721`), và mean IoU thay đổi tới hơn `0.41` (`0.4114` lên `0.8253`).
- **Khoảng cách gom cụm nhỏ (`grid 0.2 m`, `dbscan 0.3 m`)** gây **tách cụm quá mức (over-segmentation)**: một chiếc xe bị xé thành nhiều mảnh nhỏ → tạo nhiều `FP near_object` kéo Precision xuống rất thấp (`0.0462` ở `easy`), đồng thời mỗi hộp chỉ ôm một phần thân xe nên `mean IoU` rất thấp (`0.4114` ở `easy`, `0.3301` ở `hard`), dù Recall cao nhất vì ít bị gộp nhầm hai xe cạnh nhau.
- **Khoảng cách gom cụm lớn (`grid 0.5 m`, `dbscan 0.8 m`)** gây **gộp cụm quá mức (under-segmentation)**: hai xe gần nhau hoặc xe với cột/vật cản lân cận bị gộp thành một cụm lớn → tăng mạnh `FN box_or_merge` và `FN size_filter` làm Recall tụt mạnh (đặc biệt ở `hard` chỉ còn `0.5721`), nhưng các xe tách biệt lại được gom trọn vẹn hơn nên `mean IoU` tăng rất cao (`0.8253` ở `easy`, `0.6878` ở `hard`) và Precision cải thiện do bớt mảnh vụn.

## 3. Grid và DBSCAN

So sánh ở cấu hình khoảng cách tương đương (`ground_dist = 0.15 m`, trung bình trên seed 0–4 từ `results.json["sweep"]["mean_over_seeds"]`):

| Mức | Thuật toán | Khoảng cách (m) | P | R | mean IoU | ms/frame (sweep) |
|---|---|---:|---:|---:|---:|---:|
| easy | grid | 0.3 | 0.0691 | 0.8303 | 0.6281 | 35.16 |
| easy | dbscan | 0.5 | 0.0752 | 0.8229 | 0.6708 | 69.72 |
| hard | grid | 0.3 | 0.0736 | 0.7101 | 0.4824 | 61.83 |
| hard | dbscan | 0.5 | 0.0754 | 0.6986 | 0.5188 | 102.77 |

Nhận xét:
- **Tốc độ**: `grid` nhanh hơn `dbscan` khoảng **1,7–2,0 lần** trong vòng sweep (`35.16` vs `69.72 ms/frame` ở `easy`; `61.83` vs `102.77 ms/frame` ở `hard`, chưa gồm RANSAC) và nhanh hơn khoảng **1,6–3,0 lần** khi tính toàn pipeline (mục 8), vì `grid` chỉ lượng tử hóa ô 2D và chạy union-find trên tập ô chiếm chỗ, còn `dbscan` phải truy vấn hàng xóm bán kính `eps` cho từng điểm và duyệt BFS trên đồ thị điểm.
- **Chất lượng**: Ở bán kính gom cụm tương đương (`grid 0.3 m` 8-lân cận vs `dbscan 0.5 m`), hai thuật toán cho kết quả khá gần nhau: `dbscan` đạt Precision và `mean IoU` cao hơn (`+0.0427` IoU ở `easy`, `+0.0364` ở `hard`) nhờ điều kiện điểm lõi `min_pts = 4` loại bỏ các điểm nhiễu cầu nối mỏng giữa vật thể và clutter; trong khi `grid` đạt Recall nhỉnh hơn nhẹ (`+0.0074` ở `easy`, `+0.0115` ở `hard`). Ở mức khoảng cách lớn hơn (`easy`, `dbscan 0.8 m` vs `grid 0.5 m`), `dbscan` giữ Recall tốt hơn (`0.7909` vs `0.7604`) với `mean IoU` tương đương (`0.8232` vs `0.8253`) nhưng tốn thời gian hơn 2,5 lần (`87.17` vs `33.81 ms/frame`).

## 4. L-shape và hộp thẳng trục (AABB)

Số đo từ `results.json["boxes"]` (trung bình trên các hộp khớp đúng, seed 0–4):

| Mức | mean IoU L-shape | mean IoU AABB |
|---|---:|---:|
| easy | 0.6295 | 0.6075 |
| hard | 0.4809 | 0.4829 |

Khi nào L-shape không giúp:
- **Khi xe di chuyển gần song song trục xe ($yaw \approx 0$ hoặc $\pm \pi/2$)**: hộp thật vốn đã thẳng trục nên AABB đã ôm khít, L-shape chỉ tăng nhẹ IoU (`+0.0220` ở `easy` cho các xe đỗ/quay chéo).
- **Khi nhiễu đo cao và cụm bị phân mảnh (`hard`)**: mức `hard` có nhiễu `6 cm` (gấp 3 lần `easy`) và nhiều xe bị che khuất/cắt mảnh. Khi cụm chỉ có một cạnh ngắn, ít điểm hoặc biên bị nhòe bởi nhiễu, tiêu chí `closeness` không tìm thấy hai cạnh vuông góc rõ ràng mà dễ xoay hộp theo đường chéo hoặc nhiễu, làm mean IoU của L-shape (`0.4809`) thậm chí hơi thấp hơn AABB (`0.4829`).
- **Với vật thể không có mặt phẳng góc vuông** (cột, cây, người đi bộ) hoặc **cụm bị gộp nhiều vật**: mô hình chữ L không đúng hình học nên góc hướng ước lượng không có ý nghĩa.

## 5. Lỗi cảm biến

Recall, độ giảm Recall và Precision theo từng loại lỗi trên dữ liệu tổng hợp `easy` seed 0–4 (giữ cố định 252 nhãn nhìn thấy trên đám mây sạch, lấy từ `results.json["faults"]`):

| Loại lỗi | Mức độ | TP | FP | FN | Precision | Recall | Giảm Recall | mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 0 | 210 | 2814 | 42 | 0.0694 | 0.8333 | 0.0000 | 0.6295 |
| noise | 0.05 m | 207 | 2927 | 45 | 0.0661 | 0.8214 | 0.0119 | 0.5839 |
| noise | 0.10 m | 199 | 2911 | 53 | 0.0640 | 0.7897 | 0.0437 | 0.5141 |
| noise | 0.20 m | 160 | 2702 | 92 | 0.0559 | 0.6349 | 0.1984 | 0.3704 |
| dropout | 25% | 209 | 3026 | 43 | 0.0646 | 0.8294 | 0.0040 | 0.5641 |
| dropout | 50% | 186 | 3039 | 66 | 0.0577 | 0.7381 | 0.0952 | 0.4788 |
| dropout | 75% | 107 | 1624 | 145 | 0.0618 | 0.4246 | 0.4087 | 0.2945 |
| sector | 90° | 153 | 2084 | 99 | 0.0684 | 0.6071 | 0.2262 | 0.6044 |

Lỗi nào làm recall giảm mạnh nhất, vì sao:
- **`dropout 75%` làm Recall giảm mạnh nhất**: tụt từ `0.8333` xuống `0.4246` (giảm `0.4087`, tức mất gần một nửa khả năng phát hiện; `mean IoU` cũng giảm sâu nhất từ `0.6295` xuống `0.2945`). Nguyên nhân là khi rơi 75% số điểm ngẫu nhiên, các xe ở tầm trung và xa không còn đủ `min_pts = 8` điểm trong một cụm liên thông hoặc bị đứt gãy thành các cụm nhỏ rời rạc, khiến chúng bị loại ở bước gom cụm/lọc kích thước hoặc lệch tâm vượt ngưỡng `2.0 m`.
- Đứng thứ hai là **`sector 90°`** (Recall giảm `0.2262`, xuống `0.6071`) do mất trắng hoàn toàn 1/4 góc quét 360° (các vật trong 270° còn lại không bị ảnh hưởng nên `mean IoU` vẫn giữ ở `0.6044`). Đứng thứ ba là **`noise 0.20 m`** (Recall giảm `0.1984`, xuống `0.6349`; `mean IoU` giảm còn `0.3704`) vì nhiễu lớn phá hỏng cấu trúc biên của xe và làm các cụm dễ phình to/gộp nhầm.

### Q5b (Bonus C · Cờ tin cậy)

Ngưỡng cờ tin cậy được chọn hoàn toàn trên **seed 0–2 (dev)** bằng `python run_all.py reliability` (từ `results.json["reliability"]` và `results/reliability.csv`), với `nominal_points = 19480.0`, hệ số tối ưu `k = 0.6` (`score = 0.6157`):
- `point_retention`: `DEGRADED < 0.7515`, `UNRELIABLE < 0.6000`
- `ground_inlier_ratio`: `DEGRADED < 0.2824`, `UNRELIABLE < 0.2314`
- `fusion_match_rate`: `DEGRADED < 0.5580`, `UNRELIABLE < 0.5580`

Tỉ lệ gắn cờ (`DEGRADED` hoặc `UNRELIABLE`) và riêng `UNRELIABLE` trên **seed 3–4 (held-out, 12 khung/điều kiện)**:

| Điều kiện | Mức | Tỉ lệ cờ (dev 0–2) | Tỉ lệ cờ (held-out 3–4) | Riêng UNRELIABLE (held-out 3–4) |
|---|---:|---:|---:|---:|
| none (sạch easy) | 0 | 0.0000 | 0.1667 | 0.1667 |
| noise | 0.05 m | 0.1111 | 0.1667 | 0.1667 |
| noise | 0.10 m | 0.1111 | 0.1667 | 0.1667 |
| noise | 0.20 m | 1.0000 | 1.0000 | 1.0000 |
| dropout | 25% | 0.6667 | 0.5000 | 0.1667 |
| dropout | 50% | 1.0000 | 1.0000 | 1.0000 |
| dropout | 75% | 1.0000 | 1.0000 | 1.0000 |
| sector | 90° | 0.7778 | 0.5833 | 0.3333 |
| extrinsic 0.1 m / 2° | 0.1 | 0.3889 | 0.5833 | 0.5833 |
| extrinsic 0.2 m / 5° | 0.2 | 0.7778 | 0.9167 | 0.9167 |

- **Báo động giả trên dữ liệu sạch (held-out seed 3–4)**: `0.1667` (2/12 khung) trên `clean easy` và `0.3333` (4/12 khung) trên `clean hard`.
- **Nhận xét**: Cờ tin cậy phát hiện rất tốt các lỗi nặng (`noise 0.20 m`, `dropout 50%`, `dropout 75%` đều đạt `1.0000`; `extrinsic 0.2 m / 5°` đạt `0.9167`). Với `sector 90°`, tỉ lệ bắt lỗi trên held-out đạt `0.5833` vì lượng điểm mất ~25% nằm sát ngưỡng `point_retention`. Tỉ lệ báo động giả trên dữ liệu sạch còn đáng kể (`0.1667` ở `easy`, `0.3333` ở `hard`) do mỗi khung chỉ có ít xe trong FOV camera nên `fusion_match_rate` dễ tụt dưới `0.5580` khi bỏ sót 1–2 xe, và tập `hard` có mật độ cảnh khác tập `easy` dùng để ước lượng `nominal_points`.

## 6. Đề xuất cấu hình và rủi ro còn lại

- Tiêu chí chọn (chỉ dùng seed 0–2): Tối đa hóa `F1` (tính từ precision và recall trung bình trên dev seed 0–2; nếu bằng nhau thì ưu tiên recall) bằng lệnh `python run_all.py select` trên `results/sweep.csv`.
- Cấu hình chọn:
  - `easy`: `dbscan`, `cluster_dist = 0.8 m`, `ground_dist = 0.15 m` (dev seed 0–2: P `0.0830`, R `0.7745`, F1 `0.1500`, mean IoU `0.8241`).
  - `hard`: `grid`, `cluster_dist = 0.5 m`, `ground_dist = 0.15 m` (dev seed 0–2: P `0.0833`, R `0.6202`, F1 `0.1469`, mean IoU `0.6929`).
- Số đo held-out seed 3–4 (P / R / F1 / mean IoU):
  - `easy`: P = `0.0941`, R = `0.8154`, F1 = `0.1687`, mean IoU = `0.8220` (`80.52 ms/frame`).
  - `hard`: P = `0.0714`, R = `0.5000`, F1 = `0.1250`, mean IoU = `0.6801` (`54.67 ms/frame`).
- Một rủi ro còn lại khi đưa lên xe thật: Pipeline giả định **mặt đường là một mặt phẳng duy nhất** (RANSAC phẳng) và **không có phân loại ngữ nghĩa**. Trên đường thực tế có dốc, gờ giảm tốc, vỉa hè cong hoặc nhiều vật tĩnh (cột, cây, rào chắn), RANSAC một mặt phẳng sẽ tách sai mặt đường (xóa nhầm vật thấp hoặc giữ lại mặt dốc thành chướng ngại vật ảo), còn tỉ lệ `FP clutter` quá lớn (precision chỉ `0.07–0.09`) có thể gây phanh giả (phantom braking) nếu không có mô-đun phân loại học sâu, theo dõi đa khung (tracking) và kiểm chứng cảm biến bền vững.

## 7. Lệch ngoại tham số camera

Tính độ lệch khi yaw 2° ở khoảng cách 30 m: $\Delta x \approx 30 \cdot \tan(2^\circ) \approx 30 \cdot 0.034921 \approx 1.0476\text{ m}$. Đối chiếu hai cấu hình `easy` `(0.1 m, 2°)` và `(0.2 m, 5°)` trong `results/extrinsic.csv`:

- Kết quả tính tay (m): 1.05 (tính từ $30 \cdot \tan 2^\circ \approx 1.0476\text{ m}$)
- Số đo thực nghiệm: cấu hình easy (0.1 m, 2°) có lệch pixel trung vị `39.87 px` (`39.8651`), IoU 2D `0.4392`, recall sau hợp nhất `0.5285`, precision sau hợp nhất `0.7831`; cấu hình easy (0.2 m, 5°) có lệch pixel trung vị `97.08 px` (`97.0848`), IoU 2D `0.1650`, recall sau hợp nhất `0.2683`, precision sau hợp nhất `0.4177` (so với chuẩn không lệch `(0 m, 0°)`: `0.00 px`, IoU 2D `1.0000`, recall `0.7805`, precision `0.9231`).

Vì sao tịnh tiến 0,1–0,2 m ít hại hơn quay 2–5°:
- **Sai số tịnh tiến $\Delta t$** tạo độ lệch ngang trên ảnh tỉ lệ nghịch với khoảng cách $Z$: $\Delta u \approx f_x \cdot \Delta t / Z$. Vật càng xa, độ lệch pixel càng nhỏ (trong `extrinsic.csv` mức `easy` với `dt = 0.2 m, yaw = 0°`, lệch trung vị ở `< 20 m` là `13.64 px`, nhưng ở `≥ 20 m` giảm còn `6.27 px`), và sai số trong không gian 3D luôn cố định chỉ `0.1–0.2 m` (nhỏ hơn nhiều so với chiều rộng xe ~2 m), nên `IoU 2D` vẫn rất cao (`0.9095` ở `0.1 m` và `0.8292` ở `0.2 m`) và recall hợp nhất hầu như không giảm (`0.7805` và `0.7724`).
- **Sai số góc quay $\Delta \psi$ (yaw)** gây sai số vị trí ngang tăng **tuyến tính theo khoảng cách** ($\Delta x \approx Z \cdot \tan \Delta \psi$: ở `30 m`, quay `2°` đã lệch `1.05 m`, quay `5°` lệch tới `2.62 m`). Trên ảnh, độ lệch pixel gần như **không đổi theo độ sâu** ($\Delta u \approx f_x \cdot \tan \Delta \psi$, với $f_x = 1000$: `34.99 px` ở `2°` và `87.47 px` ở `5°`), trong khi bề rộng hộp xe trên ảnh lại nhỏ dần theo $1/Z$. Kết quả là hộp LiDAR chiếu lên ảnh bị trượt hẳn khỏi hộp camera ở các xe xa, làm `IoU 2D` sụp xuống `0.1650` và recall sau hợp nhất mất gần 2/3 (`0.7805` → `0.2683`).

## 8. Hợp nhất camera và LiDAR

Từ `results/fusion.csv` (phạm vi trong tầm nhìn camera `fov`):
- Mức `easy (fov)`: precision trước/sau `0.0872` → `0.9231` (FP giảm từ `1089` xuống `8`), recall trước/sau `0.8455` → `0.7805` (TP giảm từ `104` xuống `96`). *(Toàn cảnh `all`: precision `0.0694` → `0.1044`, recall `0.8333` → `0.8016` vì các detection ngoài FOV camera được giữ nguyên).*
- Mức `hard (fov)`: precision trước/sau `0.0972` → `0.9167` (FP giảm từ `1755` xuống `14`), recall trước/sau `0.7470` → `0.6087` (TP giảm từ `189` xuống `154`). *(Toàn cảnh `all`: precision `0.0737` → `0.1042`, recall `0.7098` → `0.6412`).*

Camera ở đây là camera giả lập từ nhãn thật (lạc quan):
- Hộp 2D camera được sinh trực tiếp từ ground-truth chiếu lên ảnh kèm nhiễu biên `4 px` và tỉ lệ bỏ sót `10%`, **hoàn toàn không có phát hiện sai (FP)** từ cột, biển báo hay hình vẽ trên biển quảng cáo. Do đó mức tăng Precision vọt lên hơn `0.91` là **lạc quan hơn camera thực tế**. Đổi lại, hợp nhất muộn kiểu lọc xác nhận này làm giảm Recall (do `10%` camera bỏ sót và các hộp LiDAR lệch hình có `IoU 2D < 0.3`), không thể cứu các vật mà LiDAR đã bỏ sót, và phụ thuộc nặng vào hiệu chuẩn ngoại tham số như thấy ở Q7.

Độ trễ (`results.json["latency"]`, đo đơn luồng trên CPU của máy, 30 khung/cấu hình):

| Mức | Thuật toán | mean (ms) | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|
| easy | grid | 43.94 | 38.84 | 74.43 |
| easy | dbscan | 117.45 | 116.21 | 142.10 |
| hard | grid | 85.45 | 83.43 | 107.88 |
| hard | dbscan | 138.25 | 136.02 | 172.19 |

Bước hợp nhất camera–LiDAR riêng chỉ tốn trung bình `14.90 ms` (`p95 = 23.64 ms`). So với chu kỳ quét LiDAR 10 Hz (`100 ms/khung`), trên CPU Python đơn luồng chỉ `grid` mức `easy` đạt thời gian thực ổn định (`p95 = 74.43 ms`), còn `grid hard` (`p95 = 107.88 ms`) và `dbscan` (`p50 = 116.21–136.02 ms`) vượt ngưỡng `100 ms`.

## Bonus (nếu làm)

- **Lựa chọn Bonus C (cờ tin cậy)**: Đã cài đặt `reliability_flag` trong `src/av/lidarlab/reliability.py` (kết hợp 3 tín hiệu `point_retention`, `ground_inlier_ratio`, `fusion_match_rate`; bỏ qua tín hiệu `None`; ưu tiên mức nghiêm trọng nhất `UNRELIABLE` > `DEGRADED` > `NORMAL`).
- Đã chạy kiểm thử `test_reliability_flag_bonus_c` (PASS) và chạy `python run_all.py reliability` để xuất `src/av/results/reliability.csv` cùng mục `results.json["reliability"]`. Chi tiết ngưỡng chọn trên seed 0–2, tỉ lệ gắn cờ theo từng lỗi trên seed 3–4 và báo động giả trên dữ liệu sạch (`0.1667` trên `clean easy`, `0.3333` trên `clean hard`) đã được báo cáo đầy đủ tại **Q5b** ở trên.

## Ghi nhận hỗ trợ

Sử dụng trợ lý AI trong quá trình kiểm tra yêu cầu đề bài, hoàn thiện mã các hàm TODO 1–8 và Bonus C, chạy các lệnh thực nghiệm/kiểm thử tự động và rà soát đối chiếu số liệu từ `results.json` và `results/*.csv` vào báo cáo. Học viên đã đọc hiểu toàn bộ mã nguồn, kiểm chứng bằng `pytest` và `verify.py --rerun`, và chịu trách nhiệm cho mọi nội dung trong bài nộp.
