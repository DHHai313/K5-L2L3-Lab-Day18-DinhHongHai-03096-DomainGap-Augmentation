# Báo cáo Day 18

Mã số: 03096
Link fork GitHub: https://github.com/DHHai313/K5-L2L3-Lab-Day18-DinhHongHai-03096-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Windows), GPU NVIDIA GeForce RTX 2050 (CUDA)

## 1. Dữ liệu và rà nhãn

Sau khi xem lại từng ảnh và chạy lệnh `python scripts/lab.py labels`, kết quả đối chiếu với bộ nhãn gán sẵn của YOLO26x như sau:

- Tập `test_real` (24 ảnh): tổng cộng 103 `car`, 24 `person` — giữ nguyên 118, chỉnh 4, thêm 5, xóa 21.
- Tập `real_train` (30 ảnh): tổng cộng 140 `car`, 16 `person` — giữ nguyên 147, chỉnh 0, thêm 9, xóa 30.

Khi rà mắt từng khung hình, mình thấy bộ nhãn gán sẵn có ba nhóm lỗi xuất hiện lặp đi lặp lại. Thứ nhất là lỗi gán nhầm phần nắp ca-pô của xe gắn camera ở sát mép dưới thành `car`, gặp rất nhiều ở tập train như `r045.jpg`, `r047.jpg`, `r053.jpg` và cả ở `r019.jpg`, `r030.jpg` của tập test. Thứ hai là gán người đang đạp xe thành `person` (theo quy tắc bài lab cần bỏ qua người đi xe đạp), ví dụ ở `r011.jpg`, `r012.jpg`, `r025.jpg`, `r031.jpg`, `r033.jpg`, `r034.jpg`. Thứ ba là nhận nhầm vật nền thành ô tô như biển báo màu xanh ở `r031.jpg`, bệ đá ở `r032.jpg` hay xe buýt nhỏ bên mép trái `r028.jpg`, đồng thời bỏ sót khá nhiều người đi bộ đứng trong bóng râm hoặc bị che một phần như người đứng cạnh cột đèn ở `r021.jpg`, nhóm người qua đường bên phải trong `r058.jpg`, và người đi bộ trong `r068.jpg`, `r069.jpg`.

Trường hợp khó quyết định nhất khi rà là hai người đi bộ qua đường ở `r024.jpg` và đám đông ở `r058.jpg`: phần đầu bị che bằng ô màu xám để ẩn danh nên model gán sẵn chỉ đóng khung từ vai hoặc từ thắt lưng trở xuống, làm khung bị hụt nhiều so với dáng người thật. Mình quyết định kéo phần cạnh trên của box lên bao phủ trọn vị trí đầu (tương ứng vùng che mờ) để nhất quán với các khung `person` còn lại, và giữ lại dải xe trắng rất hẹp ló ra giữa hai người ở `r024.jpg` vì phần nhìn thấy vẫn lớn hơn ngưỡng 12x12 pixel.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 67.7

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 48.7 | 64.4 | 33.0 | 88.7 |
| synth_only | 29.3 | 44.8 | 13.9 | 97.0 |

Khoảng cách miền giữa ảnh mô phỏng và ảnh thật rất lớn: `synth_only` đạt tới 97.0 AP50 trên tập `test_synth` nhưng rơi xuống chỉ còn 29.3 AP50 trên `test_real` (chênh lệch 67.7 điểm), đặc biệt lớp `person` chỉ đạt 13.9 và recall toàn tập là 27.6%. Nhìn ảnh `results/synth_only_misses.jpg` thấy rất rõ điều này: ở `r028.jpg`, model bỏ sót gần như toàn bộ hàng xe đỗ san sát hai bên bãi (kể cả xe bán tải trắng rất to ngay góc phải) cùng tất cả người đi bộ đang băng qua; ở `r011.jpg`, model chỉ bắt được đúng chiếc xe con chạy thẳng phía trước và bỏ qua xe tải thùng Penske lẫn 3 người đứng trên vỉa hè phải; tương tự ở `r015.jpg` và `r032.jpg`, các người đi bộ nhỏ trong bóng râm và xe đỗ nối đuôi nhau đều bị bỏ sót.

Nguyên nhân chính đến từ sự khác biệt rõ rệt giữa hai nguồn dữ liệu: ảnh CARLA có mặt đường phẳng sạch, ánh sáng đồng đều, mỗi khung hình thường chỉ có 1–2 vật thể tách biệt (thậm chí hơn nửa số ảnh chỉ có 1 người đứng trước chiếc xe buýt lớn không gán nhãn hoặc quay vào ban đêm, mưa, sương mù). Ngược lại, ảnh thật Udacity đều là cảnh ban ngày nắng gắt có bóng cây đổ loang lổ trên đường, mật độ xe đỗ và xe chạy rất dày với nhiều kích cỡ nhỏ và bị che khuất chồng lên nhau. Trong khi đó, `real_only` đạt 48.7 AP50 (`car` 64.4) nhưng `person` vẫn yếu (33.0), bỏ sót ngay cả hai người đi bộ cỡ lớn ở `r024.jpg` (xem `results/real_only_misses.jpg`) vì tập `real_train` chỉ có 16 mẫu `person` và đa số ở xa.

## 3. Quá trình thử nghiệm

Trước khi trộn sâu hơn, mình duyệt qua ảnh synthetic và metadata trong `data/synth.csv`. Tập 448 ảnh chia đều cho 4 điều kiện thời tiết (mỗi loại 112 ảnh), trong đó 217 ảnh có `n_car = 0` hầu hết là cảnh chiếc xe buýt CARLA chắn ngang đường. Ngay cả trong nhóm có ô tô vẫn có một số ảnh bị dính xe buýt kèm mảnh khung nhỏ dưới gầm xe (như `train-s-03-0009`, `train-s-03-0011`, `train-s-04-0004`), khung nắp ca-pô lớn ở mép dưới (`mix-s-04-0023`, `train-s-03-0054`, `val-s-01-0001`), hoặc sót nhãn ô tô nền (`train-s-03-0034`, `train-s-03-0071`). Mình lập danh sách 30 ảnh lỗi này vào `experiments/synth_exclude.txt`, kết hợp lọc ban ngày (`night = 0`) và có ít nhất 1 ô tô (`min_car = 1`) để giữ lại 97 ảnh mô phỏng sạch gần với điều kiện ảnh thật hơn.

Các lượt thử nghiệm được thực hiện nối tiếp nhau như sau:

1. `exp1_mix200` (30 thật + 200 synthetic chưa lọc, 400 bước, `imgsz=480`, `freeze=10`): Giả thuyết là trộn thêm 200 ảnh CARLA sẽ bổ sung lượng lớn mẫu `person` và kéo AP50 thật lên. Kết quả AP50 thật tăng nhẹ từ 48.7 lên 51.0 (`car` tăng 64.4 → 69.3, Precision tăng lên 74.7), nhưng `person` vẫn dậm chân ở 32.6 vì 200 ảnh chưa lọc chứa nhiều cảnh đêm/mưa/xe buýt gây nhiễu.
2. `exp2_mix80_clean` (lặp ảnh thật 2 lần = 60 + 80 synthetic ban ngày đã lọc qua `synth_exclude.txt`, chưa bật augmentation): Giả thuyết là lọc sạch synthetic và giảm số lượng xuống 80 để cân bằng với ảnh thật sẽ giảm nhiễu domain gap. Tuy nhiên AP50 thật lại giảm nhẹ xuống 48.0 (`person` còn 28.5). Khi không có augmentation, việc lặp lại đúng 30 ảnh thật và giảm nguồn synthetic làm model dễ học thuộc dữ liệu train và kém tổng quát hơn trên `person`.
3. `exp3_simple_aug` (giữ nguyên dữ liệu 60+80 sạch của `exp2`, chỉ bật augmentation đơn giản gồm `fliplr=0.5`, `scale=0.4`, `translate=0.1`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.35`): Giả thuyết là biến đổi hình học và màu sắc nhẹ sẽ chống overfit trên 30 ảnh thật và giúp model quen nhiều tỉ lệ kích thước vật thể hơn. Kết quả tăng vọt lên 62.6 AP50 thật (+13.9 so với `real_only`), trong đó `car` đạt 74.7 và `person` nhảy lên 50.5. Soát ảnh `results/exp3_simple_aug_batch.jpg` thấy ảnh sau lật và co giãn giữ khung rất sát vật thể, không bị méo hay mất nhãn; trên `results/exp3_simple_aug_misses.jpg`, model đã bắt được cả hai người đi bộ lớn ở `r024.jpg` nhưng vẫn sót người nhỏ trên vỉa hè tối ở `r015.jpg`, `r032.jpg`.
4. `exp4_adv_mosaic` (từ `exp3`, bật thêm augmentation nâng cao `mosaic=0.8`, `mixup=0.1`, tăng `imgsz` lên 640 và train 800 bước): Giả thuyết là ghép 4 ảnh bằng mosaic và tăng độ phân giải lên 640 sẽ giúp nhận diện các xe đỗ san sát và người kích thước nhỏ tốt hơn. Kết quả AP50 thật tăng lên cao nhất là 63.6 (`car` bứt phá từ 74.7 lên 81.1, Recall tăng lên 69.3), dù `person` giảm nhẹ xuống 46.2. Kiểm tra `results/exp4_adv_mosaic_batch.jpg` cho thấy các mảnh ảnh thật và synthetic được ghép tự nhiên, khung chữ nhật vẫn bám sát xe và người ở mép ghép; ở `results/exp4_adv_mosaic_misses.jpg`, model đã phát hiện thêm nhiều xe nhỏ ở `r020.jpg` và 2/3 người đi bộ nhỏ bên trái `r015.jpg`.
5. `exp5_adv_offline` (từ `exp4`, bật thêm augmentation offline cho 80 ảnh synthetic: `copies=1`, `style="fda"`, `paste_car=4`, `paste_person=2`, `brightness=0.15`, `contrast=0.15`): Giả thuyết là đổi tông màu ảnh CARLA theo ảnh thật bằng FDA và dán thêm vật thể nhỏ sẽ kéo phân bố hai miền lại gần nhau hơn. Thực tế AP50 thật lại giảm từ 63.6 xuống 60.6 (`person` rơi xuống 40.7), dù Recall đạt 70.9. Khi mở `results/exp5_adv_offline_augmented.jpg` kiểm tra trực quan thì thấy rõ lý do: FDA gây ra quầng màu xanh vàng loang bất thường trên mặt đường, các xe/người cắt dán từ simulator bị nổi vì thiếu bóng đổ trên nền đường, đồng thời tạo thêm 80 bản sao synthetic khiến tỷ lệ ảnh thật bị loãng xuống còn 60/220. Do đó mình quyết định không giữ nhánh offline FDA + dán vật thể này.
6. `exp6_best` (từ `exp4`, tăng trọng số ảnh thật `real=4`, bỏ `mixup` để tránh làm mờ người nhỏ, giảm `mosaic=0.5`, mở khóa backbone `freeze=0`, train 1000 bước ở `imgsz=640`): Giả thuyết là mở khóa toàn bộ mạng cùng tỷ lệ ảnh thật cao hơn sẽ giúp mô hình thích nghi sâu hơn với đặc trưng ảnh thật. Kết quả đạt 62.9 AP50 thật: `person` hồi phục lên 49.7 và Precision lên cao nhất 79.4, nhưng `car` giảm từ 81.1 xuống 76.1 (mAP trên batch train lên tới 0.994, cho thấy `freeze=0` bắt đầu overfit trên 30 ảnh thật và làm mất một phần đặc trưng pretrained sẵn có).
7. `exp7_freeze10_mix` (giữ `freeze=10` như `exp4`, thử `real=3`, `mosaic=0.8`, `scale=0.5`, bỏ `mixup`, 800 bước ở `imgsz=640`): Giả thuyết là giữ cố định backbone kết hợp tăng nhẹ lặp ảnh thật sẽ dung hòa cả `car` lẫn `person`. Tuy nhiên kết quả chỉ đạt 60.6 (`car` 79.8, `person` 41.4), thấp hơn `exp4_adv_mosaic`. Có thể thấy trên tập thật ít mẫu người, việc có thêm `mixup=0.1` cùng tỷ lệ `real=2` ở `exp4` giúp điều chuẩn ổn định hơn.

## 4. Kết quả và kết luận

Bảng so sánh tất cả các lượt chạy từ lệnh `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 48.7 | 64.4 | 33.0 | 57.5 | 68.9 | 88.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 29.3 | 44.8 | 13.9 | 27.6 | 79.5 | 97.0 |
| exp4_adv_mosaic | 60+80+0 | 800 | 640 | 10 | 63.6 | 81.1 | 46.2 | 69.3 | 73.9 | 99.5 |
| exp6_best | 120+80+0 | 1000 | 640 | 0 | 62.9 | 76.1 | 49.7 | 63.8 | 79.4 | 99.9 |
| exp3_simple_aug | 60+80+0 | 400 | 480 | 10 | 62.6 | 74.7 | 50.5 | 63.0 | 74.8 | 99.6 |
| exp5_adv_offline | 60+80+80 | 800 | 640 | 10 | 60.6 | 80.4 | 40.7 | 70.9 | 75.6 | 99.9 |
| exp7_freeze10_mix | 90+80+0 | 800 | 640 | 10 | 60.6 | 79.8 | 41.4 | 66.1 | 75.7 | 99.8 |
| exp1_mix200 | 30+200+0 | 400 | 480 | 10 | 51.0 | 69.3 | 32.6 | 53.5 | 74.7 | 99.8 |
| exp2_mix80_clean | 60+80+0 | 400 | 480 | 10 | 48.0 | 67.5 | 28.5 | 52.0 | 75.9 | 99.7 |

Cấu hình được chọn cuối cùng là **`exp4_adv_mosaic`** vì đạt AP50 trên 24 ảnh thật cao nhất là **63.6**, cải thiện **+14.9 điểm AP50** so với baseline `real_only` (48.7). Cả hai lớp đều tăng rõ rệt (`car` tăng từ 64.4 lên 81.1, `person` tăng từ 33.0 lên 46.2), đồng thời Recall tăng từ 57.5 lên 69.3 và Precision tăng từ 68.9 lên 73.9. Kết quả này cho thấy việc lọc bỏ ảnh synthetic nhiễu (ban đêm, xe buýt, box lỗi) chỉ phát huy hiệu quả rõ nhất khi đi cùng augmentation (đặc biệt là lật ngang, scale, chỉnh màu HSV và mosaic ở độ phân giải 640) và giữ `freeze=10` để tận dụng đặc trưng pretrained.

Tuy vậy, bằng chứng đánh giá hiện tại vẫn có giới hạn quan trọng: toàn bộ 7 lượt thử nghiệm đều được so sánh và lựa chọn trên cùng một tập 24 ảnh `test_real` với số lượng mẫu khá ít (103 `car` và chỉ 24 `person`). Với riêng lớp `person`, chỉ cần 1–2 dự đoán thay đổi là AP50 đã có thể nhảy 3–4 điểm, đồng thời việc chọn cấu hình tốt nhất sau nhiều vòng lặp trên đúng một tập nhỏ dễ dẫn tới hiện tượng chọn khớp ngẫu nhiên (overfit vào tập test 24 ảnh) và độ lệch giữa các seed cũng có thể lớn hơn mức chênh 0.7–1.0 điểm giữa `exp4_adv_mosaic`, `exp6_best` và `exp3_simple_aug`. Do đó, hiệu quả thật sự của cấu hình đã chọn vẫn cần được kiểm chứng trên tập ảnh chấm riêng độc lập và trên nhiều seed huấn luyện hơn.
