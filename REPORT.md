# Báo cáo Day 18

Mã số: 2A202603077  
Link fork GitHub: https://github.com/lhbtran2003/K5-L2L3-Lab-Day18-LuongHoangBaoTran-2A202603077-DomainGap-Augmentation  
Nơi train và thiết bị: Google Colab, GPU T4

## 1. Dữ liệu và rà nhãn

Bài làm dùng 30 ảnh thật để huấn luyện và 24 ảnh thật để đánh giá trên tập `test_real`. Tôi đã rà lại nhãn trong hai file XML rồi chạy lệnh `labels` để xuất nhãn YOLO và ảnh kiểm tra vào `datasets/real_train/` và `datasets/test_real/`. Ở tập test có 104 box `car` và 24 box `person`; ở tập train có 136 box `car` và 7 box `person`. So với nhãn gán sẵn, tập test giữ nguyên 125 box, chỉnh 2, thêm 1 và xóa 16; tập train giữ nguyên 137, chỉnh 3, thêm 3 và xóa 37. Những thay đổi chính là bỏ box thừa, sửa box chưa sát vật thể và bổ sung vật thể bị bỏ sót. Hai ảnh dùng để kiểm tra là `r011` và `r028`; các ảnh này có nhiều xe nhỏ, người ở xa hoặc bị che nên cần xem kỹ trước khi chốt nhãn.

## 2. Baseline và domain gap

Hai baseline được train với cùng 400 iterations, ảnh kích thước 480, freeze 10 và seed 0. `real_only` học từ 30 ảnh thật, còn `synth_only` học từ 448 ảnh synthetic. Kết quả cho thấy `synth_only` đạt AP50 rất cao trên 24 ảnh test synthetic nhưng thấp hơn rõ rệt trên 24 ảnh test thật. Trong ảnh `r028` của `results/synth_only_misses.jpg`, model bỏ sót nhiều vật thể nhỏ và một xe lớn ở tiền cảnh; điều này cho thấy khác biệt về góc nhìn, ánh sáng, nền đường và kích thước vật thể giữa simulator và ảnh đường phố thật.

Domain gap (điểm AP50): 65.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 44.4 | 65.4 | 23.4 | 75.7 |
| synth_only | 30.2 | 39.4 | 21.0 | 95.5 |

Domain gap được tính từ hàng `synth_only`: `95.5 - 30.2 = 65.3` điểm AP50. Model chỉ học synthetic nhận diện tốt dữ liệu mô phỏng nhưng tổng quát sang ảnh thật kém hơn, đặc biệt ở lớp `car` trong bối cảnh đường phố thật.

## 3. Quá trình thử nghiệm

Tôi giữ nguyên seed 0, kích thước ảnh 480, freeze 10 và 400 iterations để tập trung so sánh từng thay đổi. `thu1` trộn 30 ảnh thật với 200 ảnh synthetic; `thu2` giảm số ảnh synthetic xuống 100 để kiểm tra ảnh hưởng của lượng dữ liệu mô phỏng. Hai lượt này lần lượt đạt AP50 thật 45.6 và 51.2, vì vậy lượt sau được giữ ở mức 100 ảnh synthetic. `thu3` giữ cấu hình của `thu2` và thêm lật ngang `fliplr: 0.5` để thử augmentation đơn giản; kết quả AP50 thật là 51.2, không thay đổi so với `thu2`. `thu4` giữ 100 ảnh synthetic và thêm mosaic 0.5 cùng mixup 0.1 để thử augmentation nâng cao; AP50 thật giảm còn 47.2. Các ảnh batch và ảnh lỗi được lưu tương ứng trong `results/thu1_batch.jpg`, `results/thu2_batch.jpg`, `results/thu3_batch.jpg`, `results/thu4_batch.jpg` và các file `*_misses.jpg`.

Kết quả cho thấy thêm synthetic có lợi khi giảm từ 200 xuống 100 ảnh trong cấu hình này, nhưng augmentation nâng cao chưa cải thiện kết quả trên tập test thật. Các ảnh synthetic được lấy từ tập có sẵn, không dùng file loại trừ; mỗi lượt vẫn dùng đúng số lượng được ghi trong file cấu hình tương ứng tại `experiments/`.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 44.4 | 65.4 | 23.4 | 52.3 | 76.1 | 75.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.2 | 39.4 | 21.0 | 25.8 | 78.6 | 95.5 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 45.6 | 67.1 | 24.2 | 51.6 | 79.5 | 99.7 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 51.2 | 67.4 | 35.0 | 55.5 | 78.0 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 51.2 | 67.4 | 35.0 | 55.5 | 78.0 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 47.2 | 67.4 | 27.1 | 50.8 | 74.7 | 99.8 |

Cấu hình được chọn là `thu2` vì đạt AP50 trên ảnh thật cao nhất, bằng 51.2, tăng 6.8 điểm so với baseline `real_only` là 44.4. `thu3` có cùng điểm số nên augmentation lật ngang chưa cho thấy lợi ích thêm trong lần chạy này. `thu4` thấp hơn `thu2` 4.0 điểm, vì vậy mosaic và mixup với các tham số đã chọn chưa phù hợp với tập dữ liệu nhỏ. Kết luận này chỉ áp dụng cho 24 ảnh test thật và seed 0; muốn khẳng định chắc chắn hơn cần thử thêm seed hoặc một tập kiểm tra độc lập.
