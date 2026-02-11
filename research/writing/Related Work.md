# 相關研究回顧（Related Work）

本研究的相關研究回顧聚焦於兩條主線：
1) IMU gait event detection / gait phase estimation 在文獻中的主流方法與評估方式  
2) 這些方法在「無標註、自由生活、手機擺放變動」情境下的限制，以及本研究的研究缺口

## 1) 綜述與研究版圖
穿戴式步態分析的相關研究涵蓋 gait partitioning（將連續訊號切成步態週期/事件/相位）與多種感測器配置。系統性綜述指出，多數方法最終仍回到「以事件（IC/TC/HS/TO）或相位為核心」的推論問題，並依賴特定的規則、特徵或學習模型來做時間定位。（DOI: https://doi.org/10.3390/s16010066）

## 2) 經典規則式方法：可行但高度依賴條件
早期研究已證實，即使感測器不放在足部，軀幹/腰部的加速度訊號仍包含可重複的步態時間結構，可用於步態參數與事件相關推估（例如 trunk accelerations 對步態結構的可觀測性）。（DOI: https://doi.org/10.1016/S0966-6362(02)00190-X）

綜述亦顯示規則式方法常見做法為：在加速度/角速度訊號上用峰值、零交叉、斜率與時間間距規則，定位事件或相位邊界；此類方法在特定條件下有效，但對感測器位置/方向與情境變動（速度、地形、動作轉換）敏感，因此在自由生活與手機擺放變動情境下很難直接保證泛化。（DOI: https://doi.org/10.3390/s16010066）

## 3) 監督式/端對端學習：準確但依賴 ground truth
大量研究以力板 GRF、instrumented mat、壓力鞋墊等作為 ground truth，報告 GED 的 ms-level timing error 與 F1。這條路線能在有高品質標註時達到極佳事件定位，但也意味著成本高、難以在自由生活長期部署，且 ground truth 的種類與同步延遲也會影響結果解讀。（DOI: https://doi.org/10.1186/s12984-024-01405-x；DOI: https://doi.org/10.3390/s25247652）

## 4) 跨情境泛化：地形/條件變動會讓方法退化
近年 benchmark 研究顯示，從平地到不規則地形等條件變動下，多數 GED 演算法會出現明顯退化，凸顯「只在單一條件有效」不足以支撐部署型論文主張。（DOI: https://doi.org/10.1109/TNSRE.2025.3596319）

## 5) 新趨勢：自我監督降低標註需求，但多仍假設事件定義已知
自我監督預訓練/少標註微調開始被應用到 smartphone/wearable IMU 的 GED，並在 label efficiency 與跨資料集泛化上展現潛力；但多數設定仍以既定的 HS/TO 標註或容忍窗為訓練與評估框架，未直接回答「完全無標註下，如何先把訓練目標（proxy）做可信」。 （DOI: https://doi.org/10.3390/app152211974）

## 6) 本研究的缺口定位：從“方法”轉為“協議（protocol）”
綜合文獻，研究缺口可表述為：
- 真實部署中常缺乏 ground truth，且手機擺放/方向會變動
- 週期性訊號容易產生「看似合理」但其實來自巧合對齊的假事件

因此本研究把新穎性放在 protocol 層級：在無標註前提下進行 **event-proxy discovery + falsification + invariance gate + learnability gate**，先確立“可用訓練目標”，再進入 Phase3 的學習式改進。（更完整論述見：[[創新性分析：步態自我訓練方法的新穎程度]] 與 [[Phase2D-Related-Work-and-Novelty]]）

研究階段的英文草稿（供對照章節結構與引用）：[[RelatedWork-Section-Skeleton]]

---

## 附錄：關鍵文獻筆記（可直接引用到段落）
!![[Assessment of spatio-temporal gait parameters from trunk accelerations#Related Work]]
![[Gait Partitioning Methods A Systematic Review#Related Work]]
