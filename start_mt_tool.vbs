Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = "D:\MT-Box\MT-Video"
sh.Run "powershell.exe -NoProfile -WindowStyle Hidden -Command ""if (-not (Get-NetTCPConnection -LocalPort 8788 -State Listen -ErrorAction SilentlyContinue)) { Start-Process -FilePath 'D:\MT-Box\MT-Video\.venv\Scripts\python.exe' -ArgumentList '-m','uvicorn','tool.app:app','--host','127.0.0.1','--port','8788','--no-access-log' -WorkingDirectory 'D:\MT-Box\MT-Video' -WindowStyle Hidden }""", 0, False
