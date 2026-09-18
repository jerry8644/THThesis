# 兩人共用論文模板

## 選擇要輸出誰的文件

整個專案只有最外層的 `main.tex` 是 compile 入口。
在 `main.tex` 修改這一行：

```tex
\def\AuthorFolder{THThesis} % 另一人改成 benson，大小寫須完全相同。
```

兩人可以同時編輯各自的內容；`main.tex` 的作者選擇是共用的，一次輸出一人的文件。

`\Proposaltrue` 輸出計畫書；改成 `\Proposalfalse` 輸出完整論文。
Overleaf 設定固定為 Main document：`main.tex`、Compiler：`XeLaTeX`、TeX Live：`2025`。

## 各自只改自己的內容

| 位置 | 用途 |
| --- | --- |
| `THThesis/` | 目前這份個人資料、正文、摘要與書目 |
| `benson/` | 另一人的獨立填寫檔；不會共用 THThesis 的姓名或內文 |
| `thesis-template/config/` | 兩人共用的封面、頁碼、字型設定與文件次序 |
| `thesis-template/fonts/` | 共用字型與授權文件 |

兩人的資料夾採相同的主要分工：

- `metadata.tex`：自己的姓名、題目、教授、日期與提示開關。
- `chapters/`：自己的章節。`03-research-plan.tex` 接續在第三章末尾。
- `frontmatter/`：自己的謝誌、中英文摘要。
- `references/references.tex`：自己的參考文獻。
- `figures/`：自己的圖片；需要時建立並加入圖片。
- `official/`：自己的 `authorization.pdf` 與 `committee.pdf`；需要時建立。

`06-results.tex` 與 `07-conclusion.tex` 對應第四、第五章，只在完整論文模式載入。
`THThesis` 保留原有範例與教學附錄；`benson` 從簡短待填骨架開始，附錄預設關閉。

## 正式繳交前

完成所有「待填」，換掉示範文獻及圖表；將個人 `metadata.tex` 中的提示開關改為 `\ShowWritingHintsfalse`。
附錄可用 `\IncludeAppendixfalse` 關閉。需要附錄時，先建立自己的 `chapters/appendix-format-examples.tex`，再開啟。
共用模板目前使用 UKai 楷體；若必須使用標楷體，依 `fonts/README.md` 提供合法字型。

## 還原

清理前的版本標記：History →「精簡前備份 2026-09-16」。
