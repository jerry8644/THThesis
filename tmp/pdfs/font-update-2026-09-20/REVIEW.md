# 字型更換驗證（2026-09-20）

## 結果

- 中文：本機 macOS「標楷體－繁」BiauKaiTC，原始 BiauKai.ttc 的 face 1。
- 英文：Times New Roman；正文、標題、粗體、斜體、sf/tt 文字角色全部統一。
- 計畫書 4 頁；論文檢查版 15 頁。兩種模式都已重新產生。
- UKai 替代已取消，缺少標楷體時會明確停止；模擬缺字型環境的檢查也通過，沒有產生替代 PDF。

## 獨立 subagent 檢查

1. 字型與版面檢查者：計畫書全部 206 個英文字母及論文全部 592 個英文字母均為 Times New Roman。兩份文件無 UKai 或 CMR 文字字型。計畫書全頁與論文關鍵頁視覺檢查未見裁切、重疊或換行異常。
2. 來源字型檢查者：本機抽出的檔案與原始 TTC face 1 的 name、cmap、GSUB、hmtx、CFF 資料逐位元相同；原始 face 0 和 face 1 的 cmap、GSUB 不同，故已排除誤取港澳版。

CFF 字形資料 SHA256：`082bc30c30a444a96a7e254b50357b86460128d58229b351c2a92df428b002b3`。

原始 BiauKaiTC 內部共用 CFF 名稱為 BiauKaiHK-Regular，因此 PDF 檢查工具可能顯示 HK；這個內部名稱不代表選錯字型，也沒有修改字型名稱來偽造結果。

## 檔案與限制

- 共用字型設定：`overleaf/CCLAB_Thesis/thesis-template/config/fonts.tex`。
- 本機字型快取：`overleaf/CCLAB_Thesis/.latex-build/local-fonts/BiauKaiTC.ttf`。保留原字型表及授權資訊，受 .gitignore 排除，不放入共用字型資料夾。
- 原 macOS 字型包含單機使用限制，故沒有將字型上傳 Overleaf 或加入共用模板資產。
- 本機使用 BiauKaiTC，與參考 PDF 的 Windows DFKai-SB 屬不同版本；不能宣稱字形逐像素相同。
- Overleaf 不會有這份本機快取，仍須提供可在該環境使用的 DFKai-SB 檔，命名為 `thesis-template/fonts/kaiu.ttf` 或 `dfkai-sb.ttf`。提供後兩種模式會優先採用它。
- 微軟官方 DFKai-SB 資料（原檔名 Kaiu.ttf）：https://learn.microsoft.com/en-us/typography/font-list/dfkai-sb

## 成品

- `overleaf/CCLAB_Thesis/.latex-build/main.pdf`
- `overleaf/CCLAB_Thesis/.latex-build/thesis-check/main.pdf`

原有內容、研究數據及模式切換均保留。此次將原有 LaTeX logo 改成一般文字 LaTeX，避免 logo 中的字母使用額外數學字型。
