##### 0108
四種狀態圖放在各自的資料夾->檔案位址：[[Directory-Structure#Dataset]]
觀察：
- <mark style="background: #3B82F6A6;">Absolute acceleration 的尺度明顯不同，走路速度愈快，震盪幅度愈大</mark>  
	- Fast：0–35  
	- Normal：0–25  
	- Slow：0–14  
	- Static：0–0.4  
	**我的理解：**  
	走得越快，腳踩地越用力，身體被「震」得越大，  
	這些衝擊會一路從腳傳到腰部，所以手機量到的加速度也越大。  
	這不是雜訊，是步態本身的動力學結果，而且很合理。  
	代表 acceleration magnitude 真的有反映「走路強度」。
	
- <mark style="background: #3B82F6A6;">一筆資料都有上下震盪的週期</mark>  
	**我的理解：**  
	走路本來就是左右腳輪流踩地的動作，  
	每一次腳觸地，身體都會被往上震一下。  
	這個震動從腳 → 腿 → 骨盆 → 腰，最後被手機量到。  
	所以現在看到的週期性震盪，其實就是左右腳交替產生的結果。  
	用 magnitude 看不到左右腳的差別，但可以看到「一步一步的節奏」。

- <mark style="background: #3B82F6A6;">就算是靜止不動，也會有上下震盪</mark>  
	**我的理解：**  
	站著不動並不是真的「完全不動」。  
	人會呼吸、微調站姿、維持平衡，  
	再加上感測器本身的雜訊，訊號不可能是 0。  
	這也提醒我：不能只看「有沒有震盪」，  
	一定要看「震盪有沒有步態的節奏結構」。
	
- <mark style="background: #3B82F6A6;">靜止不動的圖中，有一個地方特別突出</mark>  
	**我的理解：**  
	很可能是不小心動了一下，例如調整站姿或手機晃到。  
	這件事其實很重要，因為它告訴我：  
	就算沒有走路，也可能出現單一的大 peak。  
	所以之後 heuristic 不能只抓 peak，  
	還一定要看時間間距與連續性，  
	不然會把這種非步態動作誤判成 gait event。

##### 0107
使用app phyphox 記錄四種狀態：
- 靜止不動 10 sec
- 慢速走路 60 sec 
- 正常走路 60 sec 
- 快速走路 60 sec 
實驗設定：
	模式選擇Acceleration（without g), CSV (Comma, decimal point)，點擊開始之後三秒開始記錄，將手機放在右側前口袋
檔案位址：[[Directory-Structure#Dataset]]

---

## 研究目標補充：跨手機擺放位置的真實需求（Placement Robustness）
目前 Phase0 主資料收集採用 **右側口袋**作為固定位置，目的是先把主線方法（Phase2D→Phase3）在單一位置上做穩、做可重現。

但最終真實需求是：手機可能放在不同位置（例如左/右口袋、手持、包包等），因此本研究將「跨擺放位置仍可用」列為研究目標之一：
- 先完成 **同位置（右口袋）** 的 proxy discovery + learnability 驗證；
- 再將「擺放位置」納入條件軸，做 cross-placement 的一致性與可學性檢驗。
