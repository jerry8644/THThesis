# 批次 GELU 如何避開「一份長電路」

**原生 Halo2 可用多個同形小電路共同產生一份證明。** 在本專案固定的 PSE Halo2 中，`create_proof` 接受多個同形電路及逐個公開輸入，驗證端 `verify_proof` 接收同樣的公開輸入組，測試以同一把金鑰驗兩個電路。這讓每個獨立小電路採較低的列數，不必逐批輸出多份證明。每筆仍產生對應的運算與查表，證明端還會為各實例配置資料；單份證明的大小及記憶體仍可能隨實例數增加。應報告每個小電路的配置容量、所有實例合計占用及總成本。 [Halo2 書](https://zcash.github.io/halo2/design/implementation/proofs.html) · [本專案版本的原始測試](https://github.com/privacy-ethereum/halo2/blob/73408a140737d8336490452193b21f5a7a94e7de/halo2_proofs/tests/plonk_api.rs#L473-L495) · [PSE 證明程式](https://github.com/privacy-ethereum/halo2/blob/73408a140737d8336490452193b21f5a7a94e7de/halo2_proofs/src/plonk/prover.rs#L290-L325)

**另一個可核對的實作是把整批運算移入 OpenVM，最外層 Halo2 只驗證一個運算證明。** 作者的 Halo2 原始碼寫明，最外層驗證的根部 STARK（另一種證明）形狀已固定，並附整合測試說明。以此架構證明本專案的規則時，需要在內部程式逐筆執行相同的區段、係數、整數與取整驗證，並綁定輸入、輸出、順序、長度及函數設定；若公開一份摘要，驗證端還須從原始清單核對摘要。把逐筆工作移到內層只消去外層的逐筆 GELU rows；總工作及最外層的實際高度須實測。這是混合證明架構。 [OpenVM 作者程式](https://docs.rs/openvm-static-verifier/latest/src/openvm_static_verifier/lib.rs.html) · [OpenVM 官方產生與驗證說明](https://docs.openvm.dev/book/writing-apps/generating-proofs/)

**相近的批次非線性論文尚需改系統。** zkLLM（CCS 2024，第 4 節）提出 tlookup，在整個張量上對表內元素或輸入輸出配對做機率式代數檢查。它有自己的證明系統及 GELU 近似；它沒有展示本專案的 PSE Halo2 + Hermite 的相同數值規則或列數節省。zkGPT（USENIX Security 2025）同樣自訂 GELU 近似與證明協定。 [zkLLM 作者論文](https://hongyanz.github.io/publications/CCS_zkLLM.pdf) · [zkGPT 論文](https://www.usenix.org/conference/usenixsecurity25/presentation/qu-zkgpt)
