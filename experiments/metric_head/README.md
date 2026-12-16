# Metric Head

在專案根目錄執行 `python experiments/metric_head/bench.py` 會更新同目錄的 results.json。需要 CUDA、PyTorch、Triton。實測環境為 RTX 4080 SUPER、PyTorch 2.11.0+cu130、Triton 3.6.0。

```python
import torch
from experiments.metric_head.metric import MetricHead

head = MetricHead(4096, 32, eps=1e-3).cuda().bfloat16()
h, u = torch.randn(2, 4, 4096, device="cuda", dtype=torch.bfloat16)
y = head.triton_forward(h, u)
```

我選用無偏置線性層 c(h)=Wh，basis 的每一列是 V 的一個方向。PyTorch forward 可訓練，Triton 僅供推論。第一個 kernel 同時計算 Wh 和 Vᵀu，寫出 r 個 FP32 係數。第二個 kernel 計算 Vz + εu。tiled=True 改用 16 列共用權重的矩陣乘法，限制見 metric.py，其展開步驟會把中間係數轉回輸入的精度。

對非零 u，二次型等於 ‖c(h) ⊙ Vᵀu‖² + ε‖u‖²，在實數運算下嚴格為正。這能保證正定性，無法推導出它學到了 KV 誤差的敏感方向。若只需為頁面誤差 u 打分，可直接使用二次型，省掉展開 kernel。同一 query 的不同頁面可共用 c(h)。學習目標可用補讀該頁前後經 W_o 投影的誤差下降量，另以未參與訓練的 query 比較排序和實際修正成本。

D=4096、r=32 的 BF16 基底和係數網路各 256 KiB，合計 512 KiB。每個樣本約 3Dr 次乘加，另有逐元素運算。完整矩陣只在 batch 1 的 FP64 正確性檢查出現。

測試用隨機權重和輸入，兩邊皆用 CUDA Graph。每張圖連續執行 20 次相同輸入，每輪 50 次 replay，以 CUDA events 量測並換算成單次微秒。略過前 4 輪後取 9 輪中位數。數字反映熱快取下的攤提時間，單次 dispatch 和完整模型的速度須另外量測。PyTorch 使用一般線性層與逐元素操作，未啟用 torch.compile。PyTorch 與 Triton 的中間精度不同。

每張圖重播時會換兩組隨機輸入，再測 h=0。測試比對 FP64 相對 L2 誤差，檢查 uᵀy > 0，並額外測 D=513、r=17 的遮罩。results.json 內的相對誤差依此順序記錄。此實驗未訓練模型，也未改動 serving 路徑。
