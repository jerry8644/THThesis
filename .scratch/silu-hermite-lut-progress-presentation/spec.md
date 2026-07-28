# SiLU／SwiGLU Hermite-LUT 研究進度與發現簡報

## Problem Statement

目前已有一份偏向技術交接的文件，但它不適合拿來向老師報告研究進度。原文件過度強調程式模組、檔名、proof 細節與實驗 artifact，沒有先回答老師最關心的問題：

- 從 GELU 移植到 SiLU／SwiGLU 後，真正新增了哪些研究問題？
- 為什麼原本的 Hermite-LUT 方法仍然可以移植？
- 目前已經完成哪一階段？
- 現在看到了什麼發現？
- 哪些問題還在跑，不能提前下結論？

如果簡報只列出 proof 秒數或單獨的 approximation error，沒有和 Native exact SiLU baseline 比較，數字就無法說明 Hermite-LUT 的效果。

## Solution

製作一份面向老師與實驗室成員的繁體中文 Markdown 簡報底稿。每個二級標題代表一頁投影片，每頁只傳達一個主訊息，內容採研究進度敘事而非技術交接敘事。

簡報的核心結論是：

> 我們已經把原本針對 GELU 的 Hermite-LUT／Halo2 流程成功移植到 LLaMA 的 SiLU activation；目前 activation-level proof 已完成，接下來正在確認它對完整 SwiGLU／LLaMA model output 的影響。

簡報順序固定為：

1. 從 GELU 移植到 SiLU／SwiGLU 後出現的新問題
2. 為什麼 Hermite-LUT／Halo2 proof 架構仍然可以移植
3. 已完成的 activation-level progress
4. Native exact SiLU 與 Hermite-LUT 的比較方式
5. 目前的 activation-level 發現
6. 尚未完成的 model-level evaluation
7. 下一步與暫時性結論

## User Stories

1. As a thesis researcher, I want to explain the SiLU／SwiGLU port as research progress, so that my advisor understands what has been completed without reading implementation details.
2. As a thesis researcher, I want to start from the new problems introduced by SiLU／SwiGLU, so that the migration has a clear reason instead of looking like a name replacement.
3. As a thesis researcher, I want to explain why the existing Hermite-LUT proof architecture is reusable, so that the port's contribution is clear.
4. As a thesis researcher, I want to distinguish SiLU activation-level work from full model-level evaluation, so that unfinished work is not presented as completed.
5. As a thesis researcher, I want to use Native exact SiLU as the comparison baseline, so that every Hermite-LUT claim has a meaningful reference.
6. As a thesis researcher, I want to compare Hermite-LUT with Native exact SiLU at the model level, so that approximation error can be connected to practical model behavior.
7. As a thesis researcher, I want to avoid reporting standalone seconds without a comparison, so that proof time and model execution time are not mistaken for method effectiveness.
8. As a thesis researcher, I want to present approximation error as an activation-level finding, so that it is not confused with a full-model accuracy claim.
9. As a thesis researcher, I want to explain that SwiGLU may propagate SiLU error through multiplication and later MLP layers, so that the remaining evaluation question is understandable.
10. As a thesis researcher, I want to show which parts of the pipeline are already complete, so that the current project status is unambiguous.
11. As a thesis researcher, I want to show which parts are still running, so that the presentation does not claim a final model-level outcome prematurely.
12. As a thesis researcher, I want each slide to have one main idea, so that the deck can be converted into PPT without rewriting a technical report.
13. As a thesis researcher, I want the main deck to omit file names, function names, source code, hashes, and implementation jargon, so that the presentation remains understandable in a lab meeting.
14. As a thesis researcher, I want to keep only a few headline numbers, so that quantitative evidence supports the story without overwhelming it.
15. As a thesis researcher, I want the canonical activation-level approximation error included, so that the port has a concrete initial finding.
16. As a thesis researcher, I want any proof-cost number to be paired with a baseline, layout, or budget comparison, so that it communicates a trade-off rather than an isolated runtime.
17. As a thesis researcher, I want to state that the standalone SiLU proof does not prove SwiGLU or full LLaMA inference, so that the proof boundary is scientifically honest.
18. As a thesis researcher, I want to end with the next experimental question, so that the incomplete model evaluation has a clear purpose.
19. As a thesis researcher, I want the wording to use the project's established terms, so that the report is consistent with the research glossary.
20. As a thesis researcher, I want the document to remain editable as the model-level evaluation finishes, so that final results can be added later without changing the narrative structure.

## Implementation Decisions

- Use a progress-and-findings presentation, not a technical handover or implementation tutorial.
- Do not include general ZKML, GELU, or research-background explanations except for the minimum comparison needed to introduce the migration.
- Explain only the new migration problems: native SiLU input capture, new input-domain selection, error propagation through SwiGLU, and separation of proof scope from model evaluation.
- Explain reusability at the conceptual level: the Hermite-LUT circuit verifies endpoint data, interpolation, integer quotient, and remainder; the activation-specific function and input artifacts can change without redesigning the core arithmetic proof.
- Use the sequence new problems → portability → completed progress → baseline comparison → current findings → unfinished evaluation → next step.
- Use Native exact SiLU as the sole baseline for model-level claims.
- Describe Hermite-LUT effect using paired comparisons against Native exact SiLU, not isolated Hermite timings.
- Treat proof timing as a cost dimension only when compared across Hermite budgets or layouts; never present it as an unconditional speedup over Native exact SiLU.
- Keep the main deck free of source-code excerpts, function names, file names, hashes, schema details, and low-level circuit terminology.
- Include at most three headline quantitative facts from the completed activation-level experiment: approximation error, proof generation time, and independent verification time. The time values must be labelled as proof cost and not as model inference speed.
- Present the approximation error as evidence that the activation-level port is numerically viable, not as evidence that the complete model is unchanged.
- State the current progress in two phases: activation-level port and proof completed; all-layer LLaMA／SwiGLU model-level evaluation in progress.
- Do not place unfinished model-level PPL, Top-1, logits drift, or quality conclusions in the main deck.
- Keep the final slide focused on the question still being tested: how the local SiLU approximation error propagates through SwiGLU and the full model.
- Preserve the existing project vocabulary, especially Native SwiGLU Baseline, Hermite-LUT SiLU Approximation, SiLU Local Error, Accumulated Layer Drift, SwiGLU Product Error, Model-Level Drift, Activation-Level Completion, Production Proof Run, and Standalone SiLU Proof Boundary.

## Testing Decisions

- Test the highest public seam: the final presentation Markdown as a complete artifact.
- A good test checks external communication behavior, not implementation details of the document-generation process.
- Verify that every slide has one clear main idea and that the slide sequence follows the agreed narrative.
- Verify that the document explicitly contains the four new migration problems, the portability explanation, the completed-versus-in-progress distinction, and the Native exact SiLU baseline.
- Verify that any time number is paired with a stated comparison or explicitly labelled as proof cost; reject isolated timing claims.
- Verify that the document does not claim completed model-level evaluation, universal best budget, full SwiGLU proof, or full LLaMA proof.
- Verify that the main deck contains no source code, implementation file names, hashes, or long technical derivations.
- Verify that the three headline numbers are consistent with the completed canonical activation-level experiment.
- Use Markdown structural checks and a manual content review against the project glossary and relevant ADRs.

## Out of Scope

- Re-running or changing the SiLU／SwiGLU model-level evaluation.
- Modifying the Hermite-LUT, Python, Rust, or Halo2 implementation.
- Claiming that the full LLaMA model has already passed the evaluation gate.
- Comparing against ZKTorch or another approximation family.
- Treating proof time as a model-inference speed claim.
- Adding a full technical appendix to the main presentation.
- Creating a PPT or PowerPoint file in this task.
- Adding new model-quality numbers before the ongoing evaluation is complete.

## Further Notes

- The completed canonical activation-level result supports the statement that Hermite-LUT can approximate native SiLU accurately on the selected input and that the standalone SiLU proof can be generated and independently verified.
- That result does not answer whether the approximation remains harmless after SwiGLU multiplication and repeated intervention across all transformer layers.
- The presentation should be easy to update: a later revision can replace the model-level “in progress” slide with Native-versus-Hermite results while preserving the first half of the narrative.
- The local issue tracker stores this spec under the feature directory and will store the approved implementation tickets as separate dependency-ordered files.
