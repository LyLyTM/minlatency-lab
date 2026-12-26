# minlatency-lab

Giao hàng cho n khách: tối thiểu hoá **tổng thời điểm đến** (minimum
latency / deliveryman problem) khác tối thiểu hoá tổng quãng đường
(TSP) đến mức nào? Lab này đo ở quy mô census kiểm chứng được — mọi
ma trận khoảng cách đối xứng giá trị {1,2} và {1,2,3} ở n=4, lưới
Manhattan ngẫu nhiên, cụm xa, điểm trên đường thẳng, ma trận bất đối
xứng — bằng số học exact `Fraction`, oracle brute-force đối chiếu
Held-Karp DP.

Nguồn cảm hứng: Francisco J. Soulignac, *Revisiting
Branch-Cut-and-Price for the Minimum Latency Problem*,
arXiv:2612.39929 (nộp 23/12/2026). Lab chỉ đọc abstract; không tái lập
branch-cut-and-price, sparsification pricing theo dual cost, ng-memory
hay lifted subtour cuts của tác giả, và không kiểm chứng khẳng định
tối ưu TSPLIB tới 202 địa điểm. Hình thức hoá và số liệu dưới đây là
của lab.

## Hình thức hoá

Depot là đỉnh 0, khách 1..n, tour là hoán vị các khách, không có
chặng về. Latency = tổng thời điểm đến = Σ_k (n−k+1)·d(chặng k):
chặng đầu rời depot có trọng số n, chặng cuối trọng số 1 — góc nhìn
time-dependent TSP, chi phí một cung phụ thuộc vị trí của nó trong
tour. Vì trọng số chặng tiếp theo chỉ phụ thuộc |S| (số khách đã
thăm), Held-Karp DP trên tập con vẫn exact cho latency, không chỉ cho
TSP: DP[S][j] chuyển sang i cộng (n−|S|)·d(j,i). Heuristic: nearest
neighbour (NN), cheapest insertion theo latency, 2-opt, or-opt. Cận
dưới: tổng khoảng cách trực tiếp từ depot; cận sắp xếp lại cung
(trọng số n..1 ghép với n cung nhỏ nhất); cận MST-tiền tố
Σ_j min_{|S|=j} MST({0}∪S).

## Phát hiện chính

1. **Khoảng cách gần hằng số thì TSP = latency; lệch một chút là
   tách.** Census đầy đủ n=4: khoảng cách {1,2} (1.024 ma trận) luôn
   có một tour vừa tối ưu TSP-path vừa tối ưu latency (0/1.024 lệch).
   Chỉ mở rộng thành {1,2,3} (59.049 ma trận) đã có 2.712 ma trận
   (4,59%) hai tập tối ưu rời nhau hẳn, tour TSP tốt nhất thua latency
   tối ưu trung bình 1,0046 lần, tệ nhất 5/4. Ở lưới Manhattan n=7
   ngẫu nhiên, 76/100 instance tour TSP không tối ưu latency.
2. **"TSP tối ưu không phải latency tối ưu" và ngược lại là cùng một
   sự kiện.** Cả hai đều nói hai tập tour tối ưu rời nhau — kiểm chứng
   exact trên census và instance ngẫu nhiên. Nên không có chiều nào
   "dễ tính" hơn: dùng solver TSP cho latency và dùng solver latency
   cho TSP cùng rủi ro như nhau.
3. **Insertion thua nearest neighbour khi có cụm xa — ngược trực
   giác TSP.** Hai cụm 4+4: NN tối ưu ở mọi khoảng cách cụm 2..50,
   insertion luôn thừa đúng 8 (từ gap≥5) vì nó cứ cố chèn khách cụm
   xa vào sớm. Trên lưới ngẫu nhiên insertion cũng thua NN ở mọi n
   (n=9: 1,0414 so 1,0261 trung bình) dù trên census {1,2} insertion
   tối ưu nhiều hơn (782 so 716/1.024). Heuristic "cẩn thận" của TSP
   không chuyển nguyên vẹn sang latency.
4. **NN tệ nhất ở đâu:** census {1,2} tỉ lệ tệ nhất 14/11 ≈ 1,273;
   census {1,2,3} tệ nhất 3/2, trung bình 1,0395, tối ưu 71,7%.
   Bất đối xứng làm NN xấu đi rõ (n=7: trung bình 1,156, tệ nhất
   1,857) dù tỉ lệ lệch TSP/latency lại thấp hơn đối xứng metric
   (66/100 so 76/100). Trên đường thẳng NN vẫn dưới tối ưu ở
   176/549 instance 7 khách hai phía depot, tệ nhất 47/30 — bài toán
   1D cũng không tham lam được.
5. **2-opt một mình chưa đủ, or-opt cứu gần hết.** Census {1,2}:
   2-opt từ NN kẹt trên tối ưu ở 105/1.024. Lưới n=8: NN đa khởi điểm
   chạm tối ưu 25/40, 2-opt(NN) 28/40, thêm or-opt 35/40, 2-opt từ
   mọi khởi điểm NN 36/40. Số cực tiểu địa phương 2-opt nhỏ (n=7:
   trung bình 6,7, tối đa 14 trên 5.040 tour) — landscape latency
   không nhiều bẫy, nhưng bẫy có thật.
6. **Cận dưới MST-tiền tố mạnh bất ngờ, cận trực tiếp yếu và mong
   manh.** Census {1,2}: MST-tiền tố chặt 690/1.024, trung bình
   0,9588 của tối ưu; cận cung chặt 467/1.024, 0,9151; cận trực tiếp
   không bao giờ chặt, 0,5414. Lưới n=8: MST-tiền tố 0,9222, trực
   tiếp 0,6002, cung 0,5438. Không có bất đẳng thức tam giác, cận
   trực tiếp vượt tối ưu ở 11/200 ma trận (ví dụ exact: tối ưu 6,
   cận 21) trong khi cận cung và MST-tiền tố vẫn hợp lệ.
7. **Chặng đầu chi phối nhưng loãng dần.** Chặng rời depot chiếm
   37,0% latency tối ưu ở n=5, 22,8% ở n=8, 18,8% ở n=12 (lưới
   Manhattan) — trọng số n bị chia cho càng nhiều khách chờ phía sau.
8. **Biến thể đổi đáp án thường xuyên.** Trọng số ưu tiên ×10 cho một
   khách đổi tour tối ưu ở 31/50 instance lưới n=7; tính thêm chặng
   về depot một lần đổi ở 12/50. Cụm gần-trước là quy luật nhưng
   không tuyệt đối: tour tối ưu xen kẽ hai cụm ở 2/30 seed (gap=10).

## Chạy

```bash
PYTHONPATH=. python3 -m unittest discover -s tests   # 24 test
PYTHONPATH=. python3 -m benchmarks.bench             # 10 bảng, ~90 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## Giới hạn

Chỉ đọc abstract của bài báo; lab không cài branch-cut-and-price và
không nói gì về instance TSPLIB lớn. Census n=4 và lưới Manhattan
n≤12 là quy mô đồ chơi: tỉ lệ lệch TSP/latency, độ chặt của cận
MST-tiền tố và thứ hạng heuristic là quan sát ở quy mô này, không
phải định lý tiệm cận. Chưa xét cửa sổ thời gian, nhiều xe, thời
gian phục vụ, hay latency có trọng số tổng quát ngoài một khách ưu
tiên.

## English summary

An exactly-verified toy census of the minimum latency problem
(inspired by arXiv:2612.39929, abstract only). With distances in
{1,2} at n=4 a tour is always simultaneously TSP-path- and
latency-optimal (0/1024 exceptions), but widening to {1,2,3} already
separates the two optima on 4.59% of all 59049 symmetric matrices,
worst ratio 5/4; on random Manhattan grids the TSP tour is not
latency-optimal in 76/100 instances at n=7. Cheapest insertion, a TSP
workhorse, loses to nearest neighbour on far clusters (constant +8
penalty) and on grids at every n tried. The MST-prefix lower bound is
tight on 690/1024 census matrices (mean 0.9588 of optimum) while the
direct-depot bound is never tight and becomes invalid without the
triangle inequality. Held-Karp DP stays exact for latency because the
next leg's weight depends only on |S|. All arithmetic is exact
Fractions, brute-force checked.
