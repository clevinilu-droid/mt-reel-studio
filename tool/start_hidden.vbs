Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = "D:\MT-Box\MT-Video"
sh.Run """D:\MT-Box\MT-Video\.venv\Scripts\pythonw.exe"" -c ""import subprocess; subprocess.Popen([r'D:\MT-Box\MT-Video\.venv\Scripts\python.exe','-m','uvicorn','tool.app:app','--host','127.0.0.1','--port','8788','--no-access-log'], cwd=r'D:\MT-Box\MT-Video', stdout=open(r'D:\MT-Box\MT-Video\tool\server_out.log','ab'), stderr=open(r'D:\MT-Box\MT-Video\tool\server_err.log','ab'), stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)""", 0, False
