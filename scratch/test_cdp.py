import subprocess
import time
import urllib.request
import json
import os
import signal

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
            "--remote-debugging-port=9222",
            "--window-size=1440,1000",
            "http://127.0.0.1:3300/chat",
        ])
        time.sleep(2)
        # Fetch targets
        try:
            req = urllib.request.urlopen("http://127.0.0.1:9222/json", timeout=2)
            targets = json.loads(req.read().decode())
            print(f"CDP Targets: {len(targets)}")
            for t in targets:
                print(f"  {t.get('type')}: {t.get('title')} - {t.get('url')} (ws: {t.get('webSocketDebuggerUrl')})")
        except Exception as e:
            print("Failed to query /json:", e)

    finally:
        if chrome_proc:
            chrome_proc.terminate()
            chrome_proc.wait()
        mock_proc.terminate()
        mock_proc.wait()

if __name__ == "__main__":
    main()
