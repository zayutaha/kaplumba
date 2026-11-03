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
        
        # Get target page ws url
        resp = urllib.request.urlopen("http://127.0.0.1:9222/json").read()
        targets = json.loads(resp)
        page_ws = targets[0]["webSocketDebuggerUrl"]
        print("Connecting to CDP ws:", page_ws)
        
        ws = websocket.create_connection(page_ws, timeout=5)
        
        # Enable Profiler & Runtime
        ws.send(json.dumps({"id": 1, "method": "Profiler.enable"}))
        print("1:", ws.recv()[:200])
        ws.send(json.dumps({"id": 2, "method": "Profiler.start"}))
        print("2:", ws.recv()[:200])
        
        # Navigate
        ws.send(json.dumps({"id": 3, "method": "Page.navigate", "params": {"url": "http://127.0.0.1:3300/chat"}}))
        print("3:", ws.recv()[:200])
        
        time.sleep(2.0)
        
        # Stop profiler
        ws.send(json.dumps({"id": 4, "method": "Profiler.stop"}))
        raw_profile = ""
        while True:
            msg = ws.recv()
            data = json.loads(msg)
            if data.get("id") == 4:
                raw_profile = data
                break
        
        profile = raw_profile["result"]["profile"]
        nodes = profile["nodes"]
        samples = profile.get("samples", [])
        
        ws.send(json.dumps({"id": 5, "method": "Runtime.evaluate", "params": {"expression": "document.body ? document.body.innerText : 'NO_BODY'"}}))
        raw_eval = ""
        while True:
            msg = ws.recv()
            data = json.loads(msg)
            if data.get("id") == 5:
                raw_eval = data
                break
        print("DOM innerText:", repr(raw_eval.get("result", {}).get("result", {}).get("value", "")[:200]))

    except Exception as e:
        print("Exception:", e)
    finally:
        if chrome_proc:
            chrome_proc.terminate()
            chrome_proc.wait()
        mock_proc.terminate()
        mock_proc.wait()
        subprocess.run(["killall", "-9", "Google Chrome", "Google Chrome Helper"], capture_output=True)

if __name__ == "__main__":
    main()
