# Scripts 索引

> 專案導航見根目錄 [INDEX.md](../INDEX.md)。此檔僅列 scripts 速查。

---

## Phase 1

| 腳本              | 用途             |
| ----------------- | ---------------- |
| `run_pipeline.py` | 主 pipeline 入口 |

---

## Phase 2

| 腳本           | 用途                                                                       |
| -------------- | -------------------------------------------------------------------------- |
| `phase2a_*.py` | Phase 2A：validation、gaitscale、phase locking proxy                       |
| `phase2b_*.py` | Phase 2B：completeness、local extrema                                      |
| `phase2c_*.py` | Phase 2C：completeness、stability                                          |
| `phase2d_*.py` | Phase 2D：event proxy benchmark、autopilot、energy proxy、null calibration |

---

## Phase 3

| 腳本                          | 用途                                                                                |
| ----------------------------- | ----------------------------------------------------------------------------------- |
| `phase3_*.py` / `phase3_*.sh` | Phase 3：event labels、learnability、placement classifier、ablation、overnight runs |
| `routeA_fda_*.py`             | Route A FDA 解析與 proxy 評估                                                       |
| `build_fda_rq2_split_manifest.py` | RQ2 FDA shared-backbone train/test manifest，含 V1 window 與 V2 sequence variants |
| `run_fda_rq2_shared_backbone.py` | RQ2 FDA learned shared-backbone / pooled / raw baseline 比較，含 V2 sequence-TCN feasibility runner |
| `run_fda_rq2_pilot.py`        | RQ2 legacy normalized-pooled proxy diagnostic，不作 formal shared-backbone evidence |

---

## Related Work（論文取得與整理）

| 腳本                                                 | 用途                                                     |
| ---------------------------------------------------- | -------------------------------------------------------- |
| `download_related_work_shortlist_pdfs.py`            | curl 下載（優先）                                        |
| `download_related_work_shortlist_pdfs_playwright.py` | Playwright 下載                                          |
| `organize_related_work_downloads_by_doi.py`          | DOI 比對、自動命名、--open-missing                       |
| `paper_intake.py`                                    | PDF 擷取與筆記                                           |
| `paper_deep_snippets.py`                             | deep snippets 擷取                                       |
| `audit_related_work_pdfs.py`                         | 檢查 PDF 編號與 DOI                                      |
| `report_related_work_download_status.py`             | 下載狀態報告                                             |
| `build_related_work_manual_download_queue.py`        | 手動下載清單                                             |
| `build_paper_intake_index.py`                        | 建立 intake 索引                                         |
| `related_work_*.py`                                  | 其他 related work 工具（keyword triage、OpenAlex scan…） |

---

## 資料處理

| 腳本                                  | 用途                        |
| ------------------------------------- | --------------------------- |
| `phyphox_extract_zips_to_raw_data.py` | Phyphox zip 解壓到 raw data |
| `build_fda_dataset_index.py`          | FDA flat dataset 建立索引/缺漏報表 |
| `evaluate.py`                         | 評估腳本                    |
| `plot_all.py`                         | 繪圖                        |

---

## Repo 維護

| 腳本                                        | 用途                           |
| ------------------------------------------- | ------------------------------ |
| `reorg_results_root.py`                     | results 根目錄重組             |
| `update_links_after_results_reorg.py`       | results 重組後更新 Thesis 連結 |
| `normalize_thesis_20_research_links.py`     | 20_Research_Phase 連結正規化   |
| `fix_dead_results_paths_in_thesis_notes.py` | 修復 Thesis 筆記中的死路徑     |
| `reorg_thesis_20_research_phase.py`         | 20_Research_Phase 重組         |

---

## Cloud / Workflow

| 腳本                            | 用途                                                     |
| ------------------------------- | -------------------------------------------------------- |
| `cloud_watchdog.py`             | Cloud 監控                                               |
| `monitor_cloud_task.py`         | Cloud task 監控                                          |
| `thesis_supervisor_agent.py`    | Supervisor agent                                         |
| `thesis_research_supervisor.py` | Research Supervisor（N 小時自動迭代）                    |
| `workflow_optimizer.py`         | 持續監督並優化所有 workflow；`--daemon` 直到建立 stop 檔 |
