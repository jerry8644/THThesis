# 字型與正式繳交限制

新附檔要求中文使用標楷體，西文使用 Times New Roman。

模板依序尋找：

1. 你自行放入此資料夾、合法取得的 `dfkai-sb.ttf`。
2. 電腦已安裝的 `DFKai-SB`（標楷體）。
3. 隨附的 `ukai.ttc` 第 2 索引（AR PL UKai TW，繁體楷體）。

**AR PL UKai TW 是替代楷體，不等於微軟標楷體。**
本次預覽使用此替代字型；若實驗室要求精確字型，正式繳交前需載入真正標楷體，或取得實驗室同意。
西文若沒有 Times New Roman 會改用 TeX Gyre Termes，也需確認是否接受。

附上的 `ukai.ttc` 未修改，來源為 Debian 保存的上游原始字型包：
https://deb.debian.org/debian/pool/main/f/fonts-arphic-ukai/fonts-arphic-ukai_0.2.20080216.2.orig.tar.bz2

原始授權檔完整保留為 `ARPHICPL.TXT` 與 `ARPHICPL-zh-TW.txt`。
請將字型與授權檔一起保留。不隨此專案分發標楷體或 Times New Roman 的專有字型檔。
