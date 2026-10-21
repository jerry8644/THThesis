# 計畫書與論文：共用內容，分開版型

唯一入口是專案最外層 `main.tex`，Overleaf 使用 XeLaTeX。

```tex
\def\AuthorFolder{THThesis}
\Proposaltrue  % 計畫書；改成 \Proposalfalse 輸出論文。
```

## 檔案分工

| 位置 | 責任 |
| --- | --- |
| `main.tex` | 選擇作者和文件模式 |
| `thesis-template/config/preamble.tex` | 共用套件、字型、圖表與內容指令 |
| `thesis-template/config/proposal/` | 計畫書的 `style.tex`、`cover.tex`、`document.tex` |
| `thesis-template/config/thesis/` | 論文的 `style.tex`、`cover.tex`、`document.tex` |
| `thesis-template/examples/` | 共用教學排版範例，預設不加入文件 |
| `thesis-template/fonts/` | 共用中文字型 |
| `THThesis/metadata.tex` | 個人姓名、中英文題目、系所名稱、日期與內容選項 |
| `THThesis/chapters/` | 個人章節、研究期程與預期成果 |
| `THThesis/frontmatter/` | 個人致謝與中英文摘要 |
| `THThesis/references/references.tex` | 個人書目條目，使用 `\bibitem` |
| `THThesis/figures/`、`THThesis/official/` | 個人圖片與實際正式文件 |

另一位作者使用相同內容檔案結構即可。新作者也須提供 `04-schedule.tex` 與 `05-expected-results.tex`；不要再於 `03-methods.tex` 載入期程。

## 兩種模式的差異

| 項目 | 計畫書：參考 YCProposal.pdf | 論文：參考 YCThesis.pdf |
| --- | --- | --- |
| 封面 | 中文校所、教授、中英文題目、研究生、民國日期、空白簽名欄 | 中英文學校、題目、作者、教授與日期 |
| 前置頁 | 無摘要或目次，第二頁直接開始本文 | 致謝、摘要、Abstract、目次、表次、圖次 |
| 章節 | 一、緒論；1.1，連續排版 | 第一章、第一節，章從新頁開始 |
| 研究進度／預期結果 | 獨立第四、第五主題 | 不載入；第四、第五章為實驗結果與結論 |
| 正文 | 14 pt，18.2 pt 行高 | 14 pt，26 pt 行高；中文前置內容 12 pt / 18 pt |
| 邊界 | 上下 36 pt，內文左 60 pt／右 36 pt；主題標題左 36 pt | 上 3 cm、下 2 cm、左右 3 cm |
| 頁碼 | 不顯示 | 前置頁小寫羅馬數字，正文從 1 起 |
| 引用 | 方括號數字，如 [1] | 方括號數字，如 [1] |

參考論文沒有圖片，故沒有圖次；本作者內容含研究架構圖，因此保留圖次。
正式授權書和口試簽名頁只有在 `official/authorization.pdf`、`official/committee.pdf` 實際存在時加入，不生成占位頁。未加入文件時，封面後即為致謝，與參考論文一致。

## 個人內容選項

- `\ShowWritingHintsfalse`：隱藏教學提示；改為 `true` 可在寫作時顯示。
- `\IncludeAppendixfalse`：預設不插入教學附錄。論文確實需要附錄時，新增自己的 `chapters/appendices.tex`，再改為 `\IncludeAppendixtrue`。
- `ThesisCollegeName`、`ThesisInstituteName`：論文封面學院／學系；計畫書使用 `InstituteName`。它們是作者資料，不在共用格式中硬寫姓名或系所。
- 研究期程仍保留原有十二個月資料，沒有改成學長的研究排程。研究內容、標題長度與圖表數量不同，頁數和自動換行也會不同。

原有待填內容、示範圖表及 Lamport 書目仍需由作者換成實際研究內容；這次處理格式，不代寫研究結果，也不複製參考文件的簽名。

## 強制字型

中文所有文字樣式必須使用標楷體，英文所有文字樣式使用 Times New Roman。
共用設定在 `config/fonts.tex`；已取消 UKai 替代。

本機目前使用 `.latex-build/local-fonts/` 中的 macOS「標楷體－繁」BiauKaiTC；參考 PDF 使用 Windows DFKai-SB，兩者版本不同。
若提供可在專案環境使用的 `fonts/dfkai-sb.ttf` 或 `fonts/kaiu.ttf`，會優先使用 DFKai-SB。
本機 BiauKaiTC 未複製到共用資料夾，因此 Overleaf 缺少標楷體時會停止，必須先提供可用字型檔。細節見 `fonts/README.md`。

## 本機驗證

在 `CCLAB_Thesis` 資料夾執行：

```sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=.latex-build main.tex
```

預設輸出 `.latex-build/main.pdf`。不改動儲存的計畫書模式，也可檢查論文：

```sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=.latex-build/thesis-check -pretex='\def\BuildThesis{1}' -usepretex main.tex
```

`.latex-build/thesis-check/main.pdf` 僅是另一模式的檢查輸出。上傳 Overleaf 時不需要 `.latex-build`；仍選最外層 `main.tex`。
