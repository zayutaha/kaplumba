"""R13 read_page slicing tests against a local HTTP fixture server."""
import json, os, shutil, socket, subprocess, sys, tempfile, threading, time, unittest, urllib.request
import ssl
import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=Path.home()/'.kaplumba/bin/stack-s93/root/server'
WORK=ROOT/'work/server'
class Fixture(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ('/text.pdf','/scan.pdf'):
            body=make_pdf(self.path=='/text.pdf'); typ='application/pdf'
            self.send_response(200); self.send_header('Content-Type',typ); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body); return
        body=(('A'*7000+'TAIL') if self.path=='/long' else 'B'*70000 if self.path=='/verylong' else '<html><title>Fixture</title><body>short text</body></html>').encode()
        typ='text/plain' if self.path in ('/long','/verylong') else 'text/html; charset=utf-8'
        self.send_response(200); self.send_header('Content-Type',typ); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self,*a): pass
def make_pdf(with_text):
    stream=b'BT /F1 18 Tf 20 50 Td (Hello PDF extraction) Tj ET' if with_text else b'0 0 m 100 100 l S'
    objs=[b'<< /Type /Catalog /Pages 2 0 R >>',b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 120] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',b'<< /Length '+str(len(stream)).encode()+b' >>\nstream\n'+stream+b'\nendstream']
    out=bytearray(b'%PDF-1.4\n'); offsets=[0]
    for i,obj in enumerate(objs,1): offsets.append(len(out)); out.extend(f'{i} 0 obj\n'.encode()+obj+b'\nendobj\n')
    xref=len(out); out.extend(f'xref\n0 {len(offsets)}\n0000000000 65535 f \n'.encode())
    for off in offsets[1:]: out.extend(f'{off:010d} 00000 n \n'.encode())
    out.extend(f'trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()); return bytes(out)
class ReadPageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http=ThreadingHTTPServer(('127.0.0.1',0),Fixture); threading.Thread(target=cls.http.serve_forever,daemon=True).start()
    @classmethod
    def tearDownClass(cls): cls.http.shutdown(); cls.http.server_close()
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); shutil.copytree(BASE,Path(self.tmp.name)/'server'); shutil.copytree(WORK,Path(self.tmp.name)/'server',dirs_exist_ok=True)
        for name in list(sys.modules):
            if name == 'server' or name.startswith('server.'):
                del sys.modules[name]
        from importlib.util import spec_from_file_location, module_from_spec
        # Load the production module through its package to preserve worker imports.
        sys.path.insert(0,self.tmp.name); from server import studio_tools as st; self.st=st; self.st._public_host=lambda host: None
        self.base=f'http://127.0.0.1:{self.http.server_address[1]}'
    def tearDown(self):
        sys.path.remove(self.tmp.name)
        for name in list(sys.modules):
            if name == 'server' or name.startswith('server.'):
                del sys.modules[name]
        self.tmp.cleanup()
    def call(self,args): return self.st.fetch(args['url'],args.get('start',0),args.get('limit',self.st.PAGE_LIMIT),args.get('end'))
    def test_part_header_next_and_clamp(self):
        r=self.call({'url':self.base+'/long','end':9000}); self.assertTrue(r['output'].startswith('[chars 0–6000 of 7004]')); self.assertIn('Requested span clamped to 6,000 characters',r['output']); self.assertIn('start=6000',r['output'])
    def test_explicit_range_and_past_end(self):
        r=self.call({'url':self.base+'/long','start':7000,'end':9000}); self.assertIn('TAIL',r['output']); self.assertIn('End of page',r['output']); self.assertIn('past the end',self.call({'url':self.base+'/long','start':9000})['output'])
    def test_full_cap_and_default_short_text(self):
        r=self.st.fetch(self.base+'/long',0,60000); self.assertIn('chars 0–7004',r['output']); self.assertIn('short text',self.st.fetch(self.base+'/short')['output'])
        capped=self.st.fetch(self.base+'/verylong',0,60000); self.assertTrue(capped['output'].startswith('[chars 0–60000 of 70000]')); self.assertIn('start=60000',capped['output'])
    def test_schema_does_not_advertise_whole(self):
        schema=next(x['schema']['function'] for x in self.st.available() if x['schema']['function']['name']=='read_page'); self.assertNotIn('whole',schema['parameters']['properties']); self.assertEqual(schema['parameters']['properties']['mode']['enum'],['part','full'])
    def test_full_requires_one_url_and_whole_compatibility(self):
        args={'urls':[self.base+'/long',self.base+'/short'],'mode':'full'}
        r=self.st.run({'name':'read_page','arguments':args,'level':'off','approved':True})
        self.assertFalse(r['ok']); self.assertIn('exactly one URL',r['output'])
        old=self.st.run({'name':'read_page','arguments':{'url':self.base+'/long','whole':True},'level':'off','approved':True})
        self.assertTrue(old['ok']); self.assertTrue(old['output'].startswith('[chars 0–7004 of 7004]'))
    def test_multi_url_reads_each_part_at_six_thousand(self):
        r=self.st.run({'name':'read_page','arguments':{'urls':[self.base+'/long',self.base+'/short']},'level':'off','approved':True})
        self.assertTrue(r['ok']); self.assertEqual(r['output'].count('[chars 0–6000 of 7004]'),1); self.assertIn('short text',r['output'])
    @unittest.skipUnless(importlib.util.find_spec('pypdfium2'),'run with Splash venv for PDFium worker coverage')
    def test_text_and_no_text_pdfs_use_pdfium_worker(self):
        text=self.st.fetch(self.base+'/text.pdf'); self.assertTrue(text['ok'],text); self.assertIn('Hello PDF extraction',text['output'])
        scan=self.st.fetch(self.base+'/scan.pdf'); self.assertTrue(scan['ok']); self.assertIn('no extractable text',scan['output'])

    def test_tls_certificate_failure_is_not_reported_as_dns(self):
        with tempfile.TemporaryDirectory() as d:
            cert=Path(d)/'cert.pem'; key=Path(d)/'key.pem'
            subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-keyout',str(key),'-out',str(cert),'-days','1','-subj','/CN=localhost'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            server=ThreadingHTTPServer(('127.0.0.1',0),Fixture)
            ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(cert,key); server.socket=ctx.wrap_socket(server.socket,server_side=True)
            threading.Thread(target=server.serve_forever,daemon=True).start()
            try:
                with self.assertRaises(self.st.Blocked) as caught: self.st._get(f'https://localhost:{server.server_address[1]}/short')
                self.assertIn('TLS certificate verification failed',str(caught.exception))
                self.assertNotIn('DNS lookup failed',str(caught.exception))
            finally: server.shutdown(); server.server_close()
