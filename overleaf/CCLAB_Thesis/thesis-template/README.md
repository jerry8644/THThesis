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
| `thesis-template/fonts/` | 共用中文字型 |
| `THThesis/metadata.tex` | 個人姓名、中英文題目、系所名稱、日期與內容選項 |
| `THThesis/chapters/` | 個人章節、研究期程與預期成果 |
| `THThesis/frontmatter/` | 個人致謝與中英文摘要 |
| `THThesis/references/references.tex` | 載入書目樣式與 `.bib` 資料 |
| `THThesis/references/references.bib` | 個人書目資料與 `thesis:bst-control` 控制項 |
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

論文模板保留表次與圖次頁；其項目由作者實際加入的圖表產生。
正式授權書和口試簽名頁只有在 `official/authorization.pdf`、`official/committee.pdf` 實際存在時加入，不生成占位頁。未加入文件時，封面後即為致謝，與參考論文一致。

## 個人內容選項

- `\IncludeAppendixfalse`：預設不插入附錄。論文確實需要附錄時，新增自己的 `chapters/appendices.tex`，再改為 `\IncludeAppendixtrue`。
- `ThesisCollegeName`、`ThesisInstituteName`：論文封面學院／學系；計畫書使用 `InstituteName`。它們是作者資料，不在共用格式中硬寫姓名或系所。
- 研究期程安排為九月至隔年二月，共六個月。研究內容、標題長度與圖表數量不同，頁數和自動換行也會不同。


## 強制字型

中文所有文字樣式必須使用標楷體，英文所有文字樣式使用 Times New Roman。
共用設定在 `config/fonts.tex`；已取消 UKai 替代。

本機目前使用 `.latex-build/local-fonts/` 中的 macOS「標楷體－繁」BiauKaiTC；參考 PDF 使用 Windows DFKai-SB，兩者版本不同。
若提供可在專案環境使用的 `fonts/dfkai-sb.ttf` 或 `fonts/kaiu.ttf`，會優先使用 DFKai-SB。
本機 BiauKaiTC 未複製到共用資料夾，因此 Overleaf 缺少標楷體時會停止，必須先提供可用字型檔。細節見 `fonts/README.md`。

## 書目維護

文獻資料統一填入 `THThesis/references/references.bib`，正文使用 `\citep{文獻鍵值}` 引用；編號依首次引用順序產生。`references.tex` 只載入 `IEEEtranN` 樣式與資料庫。

保留 `@IEEEtranBSTCTL{thesis:bst-control, CTLdash_repeated_names = {no}}`，讓重複作者姓名正常顯示，不改成破折號。共用設定在正文引用前載入此控制項；控制項本身不列入參考文獻。

`IEEEtranN` 不直接輸出 `doi` 欄位，目前各筆資料以 `note` 保留可點擊的 DOI；更新 DOI 時一併更新 `note`。`latexmk` 會自動執行 BibTeX 並完成必要的重新編譯。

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
