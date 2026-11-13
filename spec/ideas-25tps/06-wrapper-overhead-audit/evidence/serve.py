# Starts the server with splash-chat's own start_server() (loaded read-only), then blocks.
import importlib.machinery, importlib.util, sys
path = "/Users/zayaantaha/.kaplumba/bin/splash-chat"
loader = importlib.machinery.SourceFileLoader("sc", path)
spec = importlib.util.spec_from_loader("sc", loader)
sc = importlib.util.module_from_spec(spec); loader.exec_module(sc)
srv = sc.start_server(18821, 8192)
print("SERVER_PID", srv.pid, flush=True)
sys.exit(srv.wait())
