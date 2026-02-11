
| **文獻中的共通觀點 / 概念** | **本研究的結構性假設**            | **對應的 Heuristic 規則**                           | **實作層面的位置**            |
| ----------------- | ------------------------ | ---------------------------------------------- | ---------------------- |
| 步態為具結構的週期性運動      | Gait event 受人類行走時間節奏限制   | Rule 2：Temporal Structure Constraint           | Event 間距與節奏合理性檢查       |
| 步態事件會造成顯著動力學效應    | 有效 gait event 的振幅應高於背景雜訊 | Rule 1：Amplitude-based Noise Rejection         | Peak 振幅篩選              |
| 行走為連續的動作序列        | 真正的 walking 段落具有局部時間一致性  | Rule 3：Consistency-based Confidence Assessment | 高 / 低可信事件標記            |
| 狀態轉換會破壞節奏         | 單一或零星事件可能屬於 transition   | Rule 3（低可信事件）                                  | 排除作為 pseudo label      |
| Trunk IMU 可反映足部事件 | 足部事件之效應可於軀幹訊號中觀察         | 訊號表示設計                                         | Acceleration magnitude |
