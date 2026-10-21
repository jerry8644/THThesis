> 2026-09-20 更新：以下是前一次版型比對的歷史紀錄。中文已改用 macOS 標楷體－繁、英文全用 Times New Roman；最新字型驗證見 `../font-update-2026-09-20/REVIEW.md`。不再使用 UKai。

# 兩種文件格式的獨立比對結果

日期：2026-09-18。範圍：本機 `overleaf/CCLAB_Thesis`，未上傳 Overleaf。

## 輸出

- 計畫書：`overleaf/CCLAB_Thesis/.latex-build/main.pdf`，4 頁。
- 論文檢查版：`overleaf/CCLAB_Thesis/.latex-build/thesis-check/main.pdf`，15 頁。
- `main.tex` 保持 `\Proposaltrue`。改為 `\Proposalfalse`，主輸出即可切換為論文。

## 三位獨立檢查者

| 檢查 | 結果 |
| --- | --- |
| 計畫書與 YCProposal.pdf | 首輪找到文獻縮排與正文首頁定位差異；修正後複查通過，無裁切、重疊、意外頁碼或目次 |
| 論文與 YCThesis.pdf | 首輪找到封面字重、Abstract 標籤、頁碼大小、文獻排列與目次間距差異；全部修正後複查通過 |
| 共用模板／個人內容分工 | 通過；格式及組裝在 thesis-template，個人資料透過 AuthorFolder 載入，原有研究期程資料與個人姓名題目保留 |

## 主要驗證數據

- 計畫書正文首頁：參考標題／第一主題／第一小節上緣約 39.03／86.21／110.45 pt；新版約 39.07／86.52／110.72 pt。
- 計畫書文獻首行 x=84 pt，續行 x=60 pt，行距 16.1 pt。
- 論文正文左右邊界約 85.04 pt（3 cm）；正文 14 pt／26 pt，章標題 18 pt，節標題 16 pt，頁碼 12 pt。
- 論文目次主要項目間距約 38 pt，參考約 37.92 pt；節縮排 x≈103.04 pt，參考約 102.97 pt。
- 兩種模式均成功產生 PDF；最終紀錄無編譯錯誤、未解析引用、缺字、超出版面警告。
- 逐頁檢查新版 4 頁計畫書與 15 頁論文，未見重疊或裁切；字元座標也未超出紙張。
- 計畫書不顯示頁碼與目次；論文前置頁從 i 開始，正文重新從 1 起算。

## 仍然存在的差異與原因

這是版型對齊，不是逐像素複製。

1. 參考使用 DFKai-SB 標楷體，本機專案缺少該字型，使用隨附 UKai TW。字形及部分文字寬度會不同；若取得合法可使用的字型檔，可依模板 fonts/README.md 加入。
2. 作者、題目、日期與內容不同。較長題目會換行，頁數也不會與學長文件相同；沒有複製學長的研究內容或簽名。
3. 原有十二個月進度資料保留，沒有套用學長的月份及研究工作。
4. 作者內容包含研究架構圖，因此論文保留圖次；參考論文沒有圖次。
5. 原稿的待填文字、示範圖表與示範書目仍待作者填寫，這次沒有代寫研究結果。

## 結構與備份

- `thesis-template/config/proposal/`：計畫書的封面、格式、文件順序。
- `thesis-template/config/thesis/`：論文的封面、格式、文件順序。
- `THThesis/chapters/04-schedule.tex`、`05-expected-results.tex`：從舊 `03-research-plan.tex` 分出的個人內容。
- 教學附錄移到 `thesis-template/examples/`，預設不輸出；真正個人附錄可依 README 新增。
- 教學提示預設隱藏；原有提示仍保留，可以透過 metadata.tex 開啟。
- 修改前的來源檔備份保留在本資料夾 `original-source/`。
