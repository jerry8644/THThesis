# 臺師大資工碩士論文計畫書 LaTeX 範本

此範本根據你提供的「碩士論文計畫書（含參考格式）」ODT 文件製作。
**附檔是計畫書的參考格式，沒有提供完整論文的正式繳交規範。**
`main.tex` 對應計畫書；`thesis.tex` 提供後續完整論文的寫作架構。

## 先完成這三步

1. 打開 `metadata.tex`，填入中文題目、指導教授、姓名與繳交年月。
   姓名先設為「陳子珩」，日期先設為民國 115 年 9 月。
2. 依序填寫 `chapters/01-introduction.tex` 至 `05-expected-results.tex` 的「待填」。
   不知道某段怎麼寫時，先看灰色的「寫作提示」。
3. 使用 XeLaTeX（中文排版引擎，負責把文字與命令排成頁面）產生 PDF。
   詳細操作見下方。保留原始檔，之後只要改內容再重新產生 PDF。

## 在 Overleaf 使用

Overleaf（線上 LaTeX 編輯器，在瀏覽器中編輯並預覽文件）可開啟這整份專案。

1. 建立專案時選擇上傳專案，選取 `thesis-template.zip`（壓縮檔只含編輯所需原始檔，預覽 PDF 另提供）。
2. 在專案設定中，把 Compiler（編譯器，把原始檔轉成 PDF 的工具）設為 `XeLaTeX`。
3. 將 Main document（主文件，決定從哪個檔案開始排版）設為 `main.tex`。
4. 打開 `metadata.tex` 修改資料，按 Recompile（重新編譯，更新 PDF 預覽）。

操作依據：[上傳專案](https://docs.overleaf.com/managing-projects-and-files/uploading-a-project)、[選擇編譯器](https://docs.overleaf.com/getting-started/recompiling-your-project/selecting-a-tex-live-version-and-latex-compiler)。

若要開始完整論文，把主文件改為 `thesis.tex`。其他檔案共用，不必複製前面三章。
這只是使用說明；本次沒有替你建立帳號、上傳或公開文件。

## 在自己的電腦產生 PDF

如果已有 TeX Live 或 MacTeX（LaTeX 工具組，包含排版程式與所需套件），
在此資料夾執行：

```sh
latexmk -xelatex main.tex
```

`latexmk`（自動編譯工具，會自動重跑文獻與目錄需要的步驟）會讀取 `.latexmkrc`。
如果只有基本命令，可以依序執行：

```sh
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

`BibTeX`（文獻整理工具，將引用資料排成文末的參考文獻）讀取 `references.bib`。
完整論文用相同步驟，把 `main` 改成 `thesis` 即可。

也可以使用 Tectonic（獨立排版工具，自動取得所需套件並處理文獻）：

```sh
tectonic main.tex
tectonic thesis.tex
```

本次本機驗證使用 Tectonic。工具來源與安裝方式見
[Tectonic 官方文件](https://tectonic-typesetting.github.io/book/latest/installation/)。
本次驗證的工具放在專案外側 `tmp/thesis-template-tools/`，不包含在上傳用的壓縮檔中。

## 你會修改哪些檔案

| 檔案 | 用途 |
| --- | --- |
| `main.tex` | 計畫書入口，通常不用改 |
| `thesis.tex` | 完整論文寫作架構入口 |
| `metadata.tex` | 題目、姓名、教授、日期，以及提示開關 |
| `chapters/01-introduction.tex` | 緒論：背景、目的、意義 |
| `chapters/02-literature.tex` | 文獻探討：理論、相關研究、研究缺口 |
| `chapters/03-methods.tex` | 方法與步驟：對象、技術、步驟及評估方式 |
| `chapters/04-schedule.tex` | 十二個月進度表、備註與累計百分比 |
| `chapters/05-expected-results.tex` | 預期結果與可能貢獻 |
| `chapters/06-results.tex` | 完整論文才使用：實際結果與討論 |
| `chapters/07-conclusion.tex` | 完整論文才使用：結論與未來工作 |
| `frontmatter/abstracts.tex` | 完整論文的中英文摘要 |
| `references.bib` | 文獻作者、題名、年份等資料 |
| `figures/` | 你自己的圖片 |
| `fonts/` | 隨附的繁體中文字型及授權，請保留 |
| `chapters/appendix-examples.tex` | 圖片、公式與引用的語法示範 |
| `preamble.tex` | 字體、邊界、行距等共用排版設定 |
| `frontmatter/cover.tex` | 封面欄位與位置 |
| `document-content.tex` | 控制章節出現的順序 |
| `output/pdf/` | 本次產生的預覽檔；日後本機預設輸出可能在主檔旁 |
| `FORMAT-NOTES.md` | 附檔要求、觀察到的樣式與範本自行補充的設定 |

## 新增章節、圖片與文獻

LaTeX 命令通常是反斜線加上名稱；大括號裡放要排版的內容。
每行 `%` 後方是註解（只供你閱讀，不會印在 PDF 上）。

```tex
\chapter{章的標題}
\section{節的標題}
\subsection{小節的標題}

這裡寫正文。空一行會開始下一段。
```

圖片：先將檔案放進 `figures/`，再填入檔名。

```tex
\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.8\linewidth]{system-architecture.png}
  \caption{系統架構}
  \label{fig:system}
\end{figure}

如圖~\ref{fig:system} 所示。
```

文獻：把真實書目放進 `references.bib`，再用 `\cite{書目的識別名稱}` 引用。
現在的 Lamport 書目是真實的排版示範，並非替你選定的研究文獻，請換成自己的來源。
文獻採 IEEE（編號引用格式，正文以 [1] 等數字對應文末書目），由 `IEEEtran` 樣式管理。
請使用 `IEEEtran`，不要換成按作者姓名排序的 `IEEEtranS`。

表格每一列用 `&` 隔開欄位，用 `\\` 結束。
進度表中，將 `\planned` 放在某個月份的格子裡，該月份就會塗成深灰色。
百分比是可自行修改的示範值，**不會自動由格子數計算**。

## 從計畫書延伸成完整論文

推薦先寫 `main.tex` 對應的計畫書，和教授確認方向後再使用 `thesis.tex`。
後者共用前三章，加入摘要、實驗結果與結論，並略過研究進度及預期結果。
請同步將共用章節中的「預計」做法更新成實際採用的做法。

正式論文可能另需審定書、授權書、誌謝、校方指定封面與裝訂邊界等；
這些沒有出現在附檔，範本沒有代替校方填造，也不宣稱已符合正式繳交要求。

## 繳交前的內容檢查

- 完成所有「待填」，把範例文獻與示範數字換成實際內容。
- 在 `metadata.tex` 將 `\ShowWritingHintstrue` 改為 `\ShowWritingHintsfalse`。
- 將 `\ShowExamplestrue` 改為 `\ShowExamplesfalse`，移除教學附錄。
- 視需要將 `\ShowContentstrue` 改為 `\ShowContentsfalse`，隱藏額外加入的目錄。
- 開啟新產生的 PDF，確認題目、日期、圖表、頁碼及引用編號正確。
- 計畫書封面的指導教授簽名欄保留空白，依附檔名稱說明取得簽名後繳交。

關閉提示只會隱藏灰色文字，不會自動刪除「待填」、示範句、示範文獻或表格。

## 常見問題

- 中文無法顯示：確認選用 `XeLaTeX`，不要使用 `pdfLaTeX`。
- 出現 `[?]`：確認正文的引用名稱與 `references.bib` 相同，再執行完整編譯流程。
- 圖片找不到：確認圖片放在 `figures/`，且檔名的大小寫一致。
- 文字中有 `%`、`_`、`&`：請分別寫成 `\%`、`\_`、`\&`。
- 指定字型不存在：範本預設可退回專案附上的繁體中文字型；若校方要求確切字型，需使用已合法取得的字型並調整 `preamble.tex`。
