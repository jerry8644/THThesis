# 實驗規格（Experiment Specs）

這個資料夾是 **brainstorm → 執行** 的橋樑。

## 用途

1. 在 Code / Codex 討論完實驗設計後，把結論寫成一份 spec
2. 之後在 Code 開一個新 session，餵 spec 給它寫程式跑實驗

## Spec 格式

每份 spec 應包含：

- **目標**：這個實驗要回答什麼問題
- **輸入**：用哪些資料（data/ 中的路徑）
- **方法**：具體做法（演算法、參數、步驟）
- **輸出**：預期產出什麼（圖、表、數字）、存到哪裡（results/ 中的路徑）
- **成功/失敗標準**：怎樣算成功、怎樣該放棄

## 命名

`task{N}_{簡短描述}.md`，例如 `task9_cross_placement_cnn.md`
