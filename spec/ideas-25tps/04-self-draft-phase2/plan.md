# plan
Depends on spec/splash-self-draft-resident gates. Design: draft loop runs the resident-only forward for B tokens (own small KV window or target KV with rollback), records q per token and per-layer routing; verify issues all-layer reads from that routing before its first layer; exact acceptance; DFlash removed from the path (keep as fallback flag).
