# Research agent notes

- Research performed in `/private/tmp/kaplumba-academic-web-research` only. No product files, live files, model settings, or service state were changed. No model load, completion, or GPU work was issued.
- Confirmed the current local Inkling tokenizer endpoint with a tokenization-only request: `POST http://127.0.0.1:9321/tokenize`, JSON `{"content":"test tokenizer","add_special":false}`. It returned two IDs. The sample counts are `len(response_json["tokens"])`, not an estimate or external tokenizer count.
- Exact interface used for page text: import `spec/studio-rich-components/work/studio_tools.py` and call `studio_tools.fetch(url, 0, 100000)`. For each included page, tokenized its complete `result["output"]` string. This includes the page title, final URL, fetch note, and all cleaned page text. All included pages fit in the 100,000-character fetch request; no returned answer body was stored in evidence.
- Example command shape:

  ```bash
  python3 - <<'PY'
  import sys, urllib.request, json
  sys.path.insert(0, 'spec/studio-rich-components/work')
  import studio_tools
  result = studio_tools.fetch(PUBLIC_URL, 0, 100000)
  request = urllib.request.Request(
      'http://127.0.0.1:9321/tokenize',
      data=json.dumps({'content': result['output'], 'add_special': False}).encode(),
      headers={'Content-Type': 'application/json'},
  )
  token_count = len(json.loads(urllib.request.urlopen(request, timeout=60).read())['tokens'])
  print(token_count)
  PY
  ```

- Important limitation: complete-page counts were measured rather than exact prefixes ending at the first complete answer. This was deliberate to avoid inventing answer boundaries, but it means the report does **not** satisfy R7’s answer-level measurement requirement and cannot support R8’s cap selection. The report calls this out and provides no recommended N.
- Search-result URLs were checked against the Studio cleaner; a search snippet alone was never counted as a page. PDFs, blocked pages, unresolved hosts, irrelevant fetch results, and the one transient timeout were excluded. Exact exclusions and failures are summarized in `evidence/page-budget-report.md`.
- Evidence files created: `evidence/page-sample.csv` and `evidence/page-budget-report.md`. No commits or staging performed.
