# Notes: Validation of gait analysis using smartphones — Reliability and validity

- DOI: `10.1177/20552076241257054`
- Local PDF: `papers/Validation of gait analysis using smartphones- Reliability and validity.pdf`
- Text extraction (local): `/Users/jerry/Desktop/THThesis/results/related_work/paper_10.1177_20552076241257054_extracted.txt`

## 1) 他們測了哪些手機擺放位置？
主要做「兩個位置」的嚴格比較：
- **waist / lower back**：腰部，靠近 L3（用 Velcro belt 固定）
- **right thigh (lateral)**：右大腿外側（手機 Z 軸平行於左右方向）

另外在 Discussion 有提到（但不是他們這篇主要驗證實驗）：
- bag / belt / hand / pocket（引用既有研究與他們自己的 MobileGait 設計選項）

## 2) 他們的 HS/TO “標準答案” 是什麼？
這篇不是用 force plate/壓力鞋墊當地面真值（gold）。

他們的 reference 是：
- **一顆額外的 IMU**（N200, WHEELTEC, China，100 Hz）**固定在 shank（小腿）**，當成「reference device」。

他們在文中有說：
- footswitch / pressure insole 在 wearable sensors 裡算 gold standard
- 但「shank/foot IMU 的 angular velocity 做 gait event detection」在估 heel strike / toe-off 的時間上 **可以接近 footswitch**（引用他們的文獻）

所以：這篇對我們來說比較像 **silver reference**（用“另一個 IMU 演算法”當 reference），不是 force-plate 等級的 gold ground truth。

## 3) 他們是怎麼從手機訊號抓 HS/TO 的？
核心是「不同位置用不同訊號 + 不同規則」：

### A) 手機在 waist：用加速度 Az（文中說會出現 HS/TO 的 negative peaks）
- 他們提到 Az 在 HS/TO 事件處呈現兩個 negative peaks（文中 Figure/文字敘述）
- 用「簡單規則」識別 heel strike / toe-off（這段描述在 extraction 的 200 行附近）

### B) 手機在 thigh：用 Gyro（Gz）積分成 thigh angle，再用 peaks/troughs 做事件
- 用 thigh 的角速度（Gz）積分得到 forward/backward swing angle（thigh angle）
- 然後用 peaks/troughs 去定位 gait events（heel strike 等）

## 4) 他們的結論對我們的 Phase3 有什麼直接影響？
### 影響 1：位置真的會改 “可用訊號”
同一台手機，放 waist vs thigh，會導致最穩定的事件訊號來源不同：
- waist：加速度可能更直接反映 trunk motion / impact
- thigh：角速度（或積分角度）更直接反映腿擺動週期

=> 這跟我們 Phase2A/2D 的結論一致：軸向/表示法不是單純 “誰比較穩”，而是代表不同物理訊號。

### 影響 2：他們自己也暗示 pocket 不是最佳，但 usability 高
他們說 MobileGait 有 pocket option（較 suboptimal），而且 pocket 的穩定性會受鬆緊/滑動影響。

=> 對我們而言：
- 如果要做 “不管怎麼放都能偵測” 的最終目標，**跨位置**一定是 Phase4/PhaseX 的重要章節
- 但在 Phase3，我們應該先把 pipeline 在單一位置（右口袋）做穩，再用有 reference 的資料集（Route A）校準 HS/TO 對齊，再談跨位置。

### 影響 3：他們用 “shank IMU” 當 reference，提供我們一個低成本 Route C/B 的方向
如果你願意補做一小段新資料：
- 同時記錄：手機（口袋）+ 另一顆 IMU（shank）  
那 shank IMU 的事件偵測（即使是文獻/既有演算法）可以當 silver reference，用來做我們的 plausibility/timing check。

## 5) 他們有沒有公開 dataset / code？
在目前可抽到的文字裡 **沒有看到明確的 dataset download URL / code repo URL**。
（我可以再針對 PDF 裡的 “data availability / supplementary” 段落做更精準搜尋與截取，若你想要我補。）

## 6) 我們可以直接採用的 3 個做法（落地到我們的 plan）
1) **Route A**（公開 dataset）用 “foot contact” ground truth 做 timing error（我們論文要講得硬的部分）。  
2) **Route C（低成本）**：如果你願意補做新資料，「手機 + shank IMU」同步，shank IMU 當 silver reference（像這篇）。  
3) **位置分支策略**：未來跨位置不一定追求同一種 proxy；可以走「位置→訊號→proxy」的設計（例如 waist 走 trunk-impact；thigh/pocket 走 swing-phase/derivative-phase）。  

