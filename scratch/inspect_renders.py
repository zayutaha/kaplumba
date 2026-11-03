import subprocess
import time
import json
import urllib.request
import websocket

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

def main():
    mock_proc = subprocess.Popen(["./target/debug/examples/mock_web", "3300"])
    chrome_proc = None
    try:
        time.sleep(1)
        chrome_proc = subprocess.Popen([
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--remote-debugging-port=9222",
            "--remote-allow-origins=*",
            "--window-size=1440,1000",
            "about:blank",
        ])
        time.sleep(1.5)
        
        resp = urllib.request.urlopen("http://127.0.0.1:9222/json").read()
        targets = json.loads(resp)
        page_ws = targets[0]["webSocketDebuggerUrl"]
        
        ws = websocket.create_connection(page_ws, timeout=10)
        ws.send(json.dumps({"id": 1, "method": "Runtime.enable"}))
        ws.recv()
        
        ws.send(json.dumps({"id": 2, "method": "Page.navigate", "params": {"url": "http://127.0.0.1:3300/chat"}}))
        ws.recv()
        
        t0 = time.time()
        ws.settimeout(0.5)
        print("Listening for console events...")
        while time.time() - t0 < 3.0:
            try:
                msg = ws.recv()
                data = json.loads(msg)
                if data.get("method") == "Runtime.consoleAPICalled":
                    args = [str(a.get("value")) for a in data["params"].get("args", [])]
                    print(f"[{time.time()-t0:.2f}s] CONSOLE: {' '.join(args)}")
            except websocket.WebSocketTimeoutException:
                pass
            except Exception as e:
                print("Error:", e)
                break
    finally:
        if chrome_proc:
            chrome_proc.terminate()
            chrome_proc.wait()
        mock_proc.terminate()
        mock_proc.wait()
        subprocess.run(["killall", "-9", "Google Chrome", "Google Chrome Helper"], capture_output=True)

if __name__ == "__main__":
    main()
