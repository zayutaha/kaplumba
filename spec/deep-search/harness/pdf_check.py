"""Fetch/extract public PDFs through Studio's bounded reader; report chars and seconds."""
import sys,time,tempfile,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=Path.home()/'.kaplumba/bin/stack-s93/root/server'
WORK=ROOT/'work/server'
tmp=tempfile.TemporaryDirectory(); root=Path(tmp.name); shutil.copytree(BASE,root/'server'); shutil.copytree(WORK,root/'server',dirs_exist_ok=True); sys.path.insert(0,tmp.name)
from server import studio_tools
studio_tools._public_host=lambda host: None
DEFAULT_URLS=[
 'https://ncert.nic.in/textbook/pdf/jemh101.pdf',
 'https://arxiv.org/pdf/1706.03762',
 'https://www.irs.gov/pub/irs-pdf/fw4.pdf',
 'https://escholarship.org/content/qt0cj684r8/qt0cj684r8.pdf',
 'https://www.federalreserve.gov/monetarypolicy/files/monetary20240612a1.pdf',
 'https://publications.gc.ca/collections/collection_2016/bcp-pco/Z1-1911-3-2-eng.pdf',
]
URLS=sys.argv[1:] or DEFAULT_URLS
for url in URLS:
 t=time.monotonic()
 try:
  page=studio_tools.fetch(url,0,6000)
  if not page.get('ok'): raise RuntimeError(page.get('output'))
  chars=page['output'].split('] ',1)[-1]
  if 'no extractable text' in chars.lower(): raise RuntimeError('no extracted text')
  print(f"{url}\tchars={len(chars)}\tseconds={time.monotonic()-t:.2f}",flush=True)
 except Exception as e:
  print(f"{url}\tFAIL\tseconds={time.monotonic()-t:.2f}\t{e}",flush=True)
