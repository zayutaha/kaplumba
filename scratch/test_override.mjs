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
  ], { stdio: 'ignore' });

  await sleep(2000);

  const targets = await getJson('http://127.0.0.1:9222/json/list');
  const page = targets.find(t => t.type === 'page');
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.onopen = resolve;
    ws.onerror = reject;
  });

  let id = 1;
  function call(method, params = {}) {
    const curId = id++;
    return new Promise((resolve) => {
      const handler = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.id === curId) {
          ws.removeEventListener('message', handler);
          resolve(msg);
        }
      };
      ws.addEventListener('message', handler);
      ws.send(JSON.stringify({ id: curId, method, params }));
    });
  }

  async function step(name, fn) {
    process.stdout.write(`Step: ${name}... `);
    const start = Date.now();
    const res = await Promise.race([
      fn(),
      sleep(3000).then(() => ({ timeout: true }))
    ]);
    if (res?.timeout) {
      console.log(`TIMEOUT (>3s)`);
    } else {
      console.log(`OK (${Date.now() - start}ms)`);
    }
    return res;
  }

  await step('Page.enable', () => call('Page.enable'));
  await step('Runtime.enable', () => call('Runtime.enable'));
  await step('Wait for body text', async () => {
    for (let i = 0; i < 20; i++) {
      const r = await call('Runtime.evaluate', { expression: 'document.body.innerText' });
      if (r?.result?.result?.value?.includes('mind')) return r;
      await sleep(200);
    }
  });

  await step('Disable animations/transitions', () => call('Runtime.evaluate', {
    expression: `(() => {
      const style = document.createElement('style');
      style.textContent = '*, *::before, *::after { transition: none !important; animation: none !important; }';
      document.head.appendChild(style);
      return true;
    })()`
  }));

  await step('First screenshot (no override)', () => call('Page.captureScreenshot', { format: 'png' }));
  
  // Test Browser.getWindowForTarget and Browser.setWindowBounds
  const win = await call('Browser.getWindowForTarget');
  console.log('Window info:', win);
  if (win?.result?.windowId) {
    const wid = win.result.windowId;
    await step('Browser.setWindowBounds 768x1024', () => call('Browser.setWindowBounds', { windowId: wid, bounds: { width: 768, height: 1024 } }));
    const vis = await call('Runtime.evaluate', { expression: 'document.visibilityState' });
    console.log('Visibility state after resize:', vis?.result?.result?.value);
    await step('Page.bringToFront', () => call('Page.bringToFront'));
    await step('Screenshot 768x1024', () => call('Page.captureScreenshot', { format: 'png' }));
    await step('Browser.setWindowBounds 360x800', () => call('Browser.setWindowBounds', { windowId: wid, bounds: { width: 360, height: 800 } }));
    await step('Screenshot 360x800', () => call('Page.captureScreenshot', { format: 'png' }));
  }


  ws.close();
  chrome.kill();
  mock.kill();
}

main().catch(console.error);
