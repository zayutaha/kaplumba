import { spawn } from 'node:child_process';
import http from 'node:http';

async function sleep(ms) {
  return new Promise(r => setTimeout(r, ms));
}

async function getJson(url) {
  return new Promise((resolve, reject) => {
    http.get(url, (res) => {
      let data = '';
      res.on('data', chunk => data += chunk);
      res.on('end', () => {
        try { resolve(JSON.parse(data)); } catch (e) { reject(e); }
      });
    }).on('error', reject);
  });
}

async function main() {
  const mock = spawn('./target/debug/examples/mock_web', ['3300'], { stdio: 'ignore' });
  await sleep(1000);

  const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', [
    '--headless=new',
    '--no-sandbox',
    '--disable-gpu',
    '--remote-debugging-port=9222',
    '--user-data-dir=/tmp/test-profile-' + Date.now(),
    'http://127.0.0.1:3300/chat',
  ], { stdio: 'inherit' });

  await sleep(2000);

  const targets = await getJson('http://127.0.0.1:9222/json/list');
  const page = targets.find(t => t.type === 'page');
  if (!page) {
    console.error('No page target!');
    chrome.kill();
    mock.kill();
    return;
  }

  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = reject;
  });

  console.log('Connected! Starting profiler...');

  let id = 1;
  function send(method, params = {}) {
    const curId = id++;
    return new Promise((resolve) => {
      const handler = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.id === curId) {
          ws.removeEventListener('message', handler);
          resolve(msg.result);
        }
      };
      ws.addEventListener('message', handler);
      ws.send(JSON.stringify({ id: curId, method, params }));
    });
  }

  await send('Profiler.enable');
  await send('Profiler.start');
  console.log('Profiler running for 3 seconds...');
  await sleep(3000);
  const profileRes = await send('Profiler.stop');
  console.log('Testing Page.captureScreenshot directly...');
  await send('Page.enable');
  const shotStart = Date.now();
  const shot = await Promise.race([
    send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false }),
    sleep(5000).then(() => ({ timeout: true }))
  ]);
  console.log('Screenshot took', Date.now() - shotStart, 'ms. Result:', shot?.timeout ? 'TIMEOUT' : `OK (len=${shot?.data?.length})`);
  
  const nodes = profileRes.profile.nodes;
  const timeDeltas = profileRes.profile.timeDeltas || [];
  const samples = profileRes.profile.samples || [];
  
  // Count samples per function
  const counts = {};
  for (const nodeId of samples) {
    const node = nodes.find(n => n.id === nodeId);
    const name = node ? `${node.callFrame.functionName || '(anonymous)'} @ ${node.callFrame.url}:${node.callFrame.lineNumber}` : `Node ${nodeId}`;
    counts[name] = (counts[name] || 0) + 1;
  }

  const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  console.log('Top CPU consumers:');
  for (const [fn, cnt] of sorted.slice(0, 20)) {
    console.log(`  ${cnt} samples: ${fn}`);
  }

  ws.close();
  chrome.kill();
  mock.kill();
}

main().catch(console.error);
