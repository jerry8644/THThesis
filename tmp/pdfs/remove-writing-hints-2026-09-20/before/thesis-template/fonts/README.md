# 強制字型

中文使用標楷體，英文文字的正文、標題、粗體、斜體及原本 sf/tt 樣式均使用 Times New Roman。兩種文件模式共用 `../config/fonts.tex`。

中文載入順序：

1. `dfkai-sb.ttf`，或原檔名轉小寫的 `kaiu.ttf`（DFKai-SB，與參考 PDF 相同）。
2. 本機已安裝的 DFKai-SB。
3. 本機 `.latex-build/local-fonts/BiauKaiTC.ttf`（由 macOS「標楷體－繁」取出的繁體字面）。
4. 全部缺少時停止產生文件，明確報錯；不改用 UKai、Kaiti TC 或其他替代字型。

本機目前使用 BiauKaiTC。它與參考 PDF 的 Windows DFKai-SB 是不同版本。若要求連版本也一致，需提供 DFKai-SB（原檔名通常是 Kaiu.ttf）。

BiauKaiTC 是本機 macOS 提供的字型，其內附授權限制為單機使用，因此沒有將它複製到共用專案或上傳 Overleaf。Overleaf 需要自行提供可在該環境使用的 DFKai-SB 字型檔，不能只依靠本機安裝。PDF 可正常嵌入本次使用的字形。若清除整個 `.latex-build`，需重新準備本機字型快取。

BiauKaiTC 與 BiauKaiHK 的原始字型共用內部 CFF 名稱，所以 PDF 工具可能顯示 `BiauKaiHK-Regular`；已核對本機使用檔案的 `name`、`cmap`、`GSUB` 與字形資料，確實來自繁體 BiauKaiTC，而非將別的字型改名。

原有 `ukai.ttc` 及 ARPHIC 授權文件暫時保留，但已沒有任何編譯設定引用它們。
