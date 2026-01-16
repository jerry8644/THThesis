# Shorthand rules

Use these abbreviations in chat; when I use them, call the corresponding MCP tool.

- lws -> load_workspace_state
- aml -> append_mcp_log {"content": "..."}
- adn -> append_daily_notes {"content": "..."}
- atk -> append_thesis_kanban_conversation {"lane": "ChatGPT", "title": "...", "checked": false, "link": "...", "notes": "...", "date": "..."}
- prpn -> propose_research_phase_note (proposal)
- prpnc -> propose_research_phase_note (commit with approval=APPROVE_RESEARCH_PHASE_NOTE)
- psu -> propose_state_update
- gns -> get_state_next_state
- as -> academic_search {"query": "...", "max_results": 5}
- af -> academic_fetch {"url": "..."}
- cr -> code_read {"path": "..."}
- cep -> code_edit_propose {"path": "...", "new_content": "..."}
- cec -> code_edit_commit {"path": "...", "new_content": "...", "approval": "APPROVE_CODE_EDIT"}
- rt -> run_task {"task": "...", "args": [...], "timeout": 900}
- sr -> summarize_results {"path": "results"}
- gcs -> generate_codex_cloud_state_check_prompt {"research_background": "...", "what_we_think": "...", "assumptions": "...", "extra_context": "..."}
- gcb -> generate_codex_cloud_backlog_exec_prompt {"backlog_item": "...", "overall_goal": "...", "purpose": "...", "repo": "...", "papers": "...", "metrics": "...", "extra_constraints": "..."}
