# 第二版：論文母模板與縮減的計畫書

這一版以你提供的 `論文撰寫參考.pdf` 為主要格式依據。
完整論文是母模板；計畫書直接沿用同一套排版及前三章，不另外複製內容。
前一份 ODT 要求的研究進度與預期結果，經你確認後放在共用的第三章末尾。

## 從這裡開始

1. 打開 `metadata.tex`，填入題目、學院、系所英文名稱、姓名、教授與日期。
2. 打開 `chapters/01-introduction.tex` 開始寫緒論，接著填第二章、第三章。
3. 選擇要輸出的入口：`thesis.tex` 是論文，`proposal.tex` 是計畫書。

在 Overleaf（線上 LaTeX 編輯器，可在瀏覽器中編輯並產生 PDF）上傳整包 ZIP，
把 Compiler（編譯器，將原始檔排成 PDF 的工具）設為 `XeLaTeX`，
Main document（主文件，決定從哪個檔案開始）設為 `thesis.tex` 或 `proposal.tex`。
`main.tex` 也會輸出完整論文；為避免誤選，建議直接選以上兩個入口。

操作依據：[Overleaf 上傳專案](https://docs.overleaf.com/managing-projects-and-files/uploading-a-project)、
[選擇編譯器](https://docs.overleaf.com/getting-started/recompiling-your-project/selecting-a-tex-live-version-and-latex-compiler)。
本次只在本機製作及檢查，沒有替你上傳。

## 兩份模板的關係

| 內容 | 完整論文 | 計畫書 |
| --- | --- | --- |
| 中英文封面 | 保留 | 同一封面，改稱計畫書並加指導教授簽名欄 |
| 授權書、口試簽名頁 | 保留，正式 PDF 自動替換佔位頁 | 略去 |
| 謝誌、中英文摘要 | 保留 | 略去 |
| 目次、表次、圖次 | 保留 | 保留 |
| 第一章 緒論 | 共用 | 同檔共用 |
| 第二章 文獻探討 | 共用 | 同檔共用 |
| 第三章 方法與步驟 | 共用，含進度及成果檢核 | 同檔共用，填入預計安排 |
| 第四章 實驗結果與討論 | 保留 | 略去 |
| 第五章 結論與未來工作 | 保留 | 略去 |
| 參考文獻、研究附錄 | 共用 | 共用 |
| 紙本封底空白頁 | 保留 | 略去 |

`proposal.tex` 只有一個模式開關及 `\input{thesis.tex}`。
真正的次序在 `document-content.tex`，所有正文及格式都只維護一份。
研究完成後，第三章的預定安排要更新成實際執行情況，並用第四章結果檢核原定目標。
本模板不會自動把「預計」文字轉成「已完成」。

## 檔案用途

| 檔案 | 何時修改 |
| --- | --- |
| `metadata.tex` | 修改個人資料、題目、日期及提示開關 |
| `preamble.tex` | 修改字型、邊界、行距與章節樣式 |
| `frontmatter/cover.tex` | 修改共用封面版面 |
| `frontmatter/acknowledgements.tex` | 撰寫謝誌 |
| `frontmatter/abstracts.tex` | 撰寫中英文摘要 |
| `official/authorization.pdf` | 放入圖書館核發並依要求簽名的授權書 |
| `official/committee.pdf` | 放入正式口試委員會簽名頁 |
| `chapters/01-introduction.tex` | 第一章 |
| `chapters/02-literature.tex` | 第二章 |
| `chapters/03-methods.tex` | 第三章主要研究方法 |
| `chapters/03-research-plan.tex` | 第三章末尾的研究進度與預期結果／成果檢核 |
| `chapters/06-results.tex` | 第四章；檔名前綴沿用舊版，章號會自動變成四 |
| `chapters/07-conclusion.tex` | 第五章；章號自動變成五 |
| `references/references.tex` | 正文引用的中英文書目 |
| `chapters/appendix-format-examples.tex` | 教學附錄；正式寫作時替換或關閉 |
| `spine.tex` | 獨立產生書脊示意，寬度在 metadata.tex 調整 |
| `FORMAT-NOTES.md` | 逐項對照原文件及尚待確認的事項 |

## 格式重點

- A4；正文上 3 cm、下 2 cm、左右各 3 cm。
- 封面另依示意圖：上 4 cm、下 3 cm，中英文欄位置中。
- 中文正文 12 點，英文摘要及全英文段落 14 點；中文中的英文維持 12 點。
- 章 18 點、節 16 點，均置中；章另頁，節不強制另頁。
- 章節編號為「第一章　緒論」「第一節　研究背景與動機」，中間一個全形空格。
- 內文第一行縮排兩字；頁碼置中於頁面下方。
- 謝誌起用羅馬數字；正文從 1 重新編號，書目與附錄續編。
- 目次不列封面與謝誌；正文只列章、節兩層。
- 表題在上方靠左、圖題在下方置中，來源說明在下方靠左。
- 參考文獻中文在前（含日韓等），英文在後（含法德等），採作者年份引用。
- 只有一個附錄時不編號；多個附錄時使用附錄一、附錄二等。

正文行距新文件沒有指定；本模板預設 1.5 倍，可在 `preamble.tex` 調整。
封面各項字級則依第 5 頁的圖示設定。

## 字型需特別確認

附檔指定的是**標楷體**及 **Times New Roman**。
本機缺少標楷體，所以本次預覽使用隨附的 AR PL UKai TW 繁體楷體。
它是替代字型，不能當作已完全符合指定字型。
正式繳交前，使用合法取得的 `fonts/dfkai-sb.ttf`，或在電腦安裝 DFKai-SB；
模板會自動優先使用它。也可向實驗室確認是否接受替代楷體。

不要把受限制的商用字型任意放進分享用壓縮檔；本專案只附可重新分發的 UKai 字型及原授權。
字型來源與載入順序詳見 `fonts/README.md`。

## 引用與參考文獻

新附檔要求中英文分組、中文姓名筆畫排序、英文姓氏字母排序。
上一版的 IEEE 編號順序因此不再沿用。

本版使用作者年份引用；書目直接寫在 `references/references.tex`。
**排序由你控制，模板不會自動計算中文姓名筆畫。**
這也避免把中文依拼音排序卻誤稱符合筆畫規則。
每加入一筆，先核對真實資料，再插入正確的中英文分組及排序位置。
附檔沒有指定 APA 的版次；這裡提供基本作者年份與懸掛縮排，特殊資料類型仍須依實驗室採用的 APA 規範核對。

目前只有 Lamport 的真實書籍作為排版示範，並非你的研究文獻。
中文部分故意留空，沒有編造文獻。

以下為「待替換的語法」，不是一筆真實參考文獻：

```tex
\bibitem[作者姓氏(2026)]{uniqueKey}
作者完整姓名（2026）。\textit{真實書名}。出版社。
```

加入書目後，在正文寫：

```tex
\citet{uniqueKey} 提出……
已有研究討論此問題\citep{uniqueKey}。
```

`\citet` 將作者放在正文，`\citep` 將作者及年份放入括號。
中文單篇來源可用 `\zhcitet{uniqueKey}` 或 `\zhcitep{uniqueKey}`，使用中文全形標點。
英文文獻內使用英文半形標點，中文文獻使用中文全形標點；請依原文及實驗室規定核對。
目前書目清單手動維護；刪除一篇正文引用時，也要同步檢查是否仍需保留該書目。

## 圖、表與正文

```tex
\chapter{章標題}
\section{節標題}
\subsection{第一層標題}
\subsubsection{第二層標題}
\paragraph{第三層標題}
\subparagraph{第四層標題}
\FifthLevel{1}{第五層標題}
```

圖片放入 `figures/`，第三章有可直接替換的圖片位置。
正文用 `\ref{fig:architecture}` 或 `\ref{tab:schedule}` 指明圖表編號。
表格來源用 `\SourceNote{資料來源：……}`，改編自文獻時須填入正確來源。

教學附錄包含公式、五層縮排、跨頁表格及跨頁圖片寫法。
若有多個研究附錄，更新 `\AppendixCount`，依序加入：

```tex
\ThesisAppendix{第一份附件題目}
附件內容。
\ThesisAppendix{第二份附件題目}
附件內容。
```

## 在本機產生 PDF

有完整 LaTeX 工具時，在此資料夾執行：

```sh
latexmk -xelatex thesis.tex
latexmk -xelatex proposal.tex
latexmk -xelatex spine.tex
```

也可使用本次驗證所用的 Tectonic（獨立排版工具，可自動取得所需套件）：

```sh
tectonic thesis.tex
tectonic proposal.tex
tectonic spine.tex
```

書目直接寫在原始檔中，不需要另跑 BibTeX 或 Biber（這兩者是文獻資料整理程式）。
若只用 XeLaTeX，連續執行三次，讓目次、頁碼與引用資訊更新。

## 正式繳交前

1. 完成全部「待填」，替換示範文獻、圖表及百分比。
2. 在 `metadata.tex` 將 `\ShowWritingHintstrue` 改成 `\ShowWritingHintsfalse`。
3. 將教學附錄換成研究附件，或改成 `\IncludeAppendixfalse`。
4. 放入真實授權書與口試簽名頁，核對口試日期。
5. 核對指定字型、學院系所正式名稱、封面年份與書脊厚度。
6. 摘要原則一頁、最多兩頁；勿放引用文獻或引用圖表。謝誌原則不超過一頁。
7. 參考書目只保留實際引用的來源，檢查中英文分組及筆畫／字母排序。
8. 依附檔：原則雙面印刷，80 頁以下得單面；封面顏色依當年公告，碩士使用平裝。

預設為雙面文件但章不強制從右頁開始；左右邊界相同，頁碼均置中。
80 頁以下若要單面印刷，可將 `thesis.tex` 的 `twoside` 改成 `oneside`，兩個入口同時生效。
授權書及口試頁目前不印頁碼，目次中以 `--` 表示；這是為配合謝誌才開始編號的實作約定。

附檔自述「僅供參考」，若實驗室另有明確規定，請優先套用實驗室規定。
