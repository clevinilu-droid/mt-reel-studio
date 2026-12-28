Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")

toolDir = fso.GetParentFolderName(WScript.ScriptFullName)
rootDir = fso.GetParentFolderName(toolDir)
pyExe = rootDir & "\.venv\Scripts\python.exe"
logFile = toolDir & "\server.log"

' Tat tien trinh cu dang chiem cong 8788 de luon nap ban moi nhat
shell.Run "powershell -NoProfile -WindowStyle Hidden -Command ""Get-NetTCPConnection -LocalPort 8788 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }""", 0, True

' Khoi dong uvicorn an hoan toan bang python.exe + SW_HIDE (0)
shell.CurrentDirectory = rootDir
cmd = "cmd /c """"" & pyExe & """ -m uvicorn tool.app:app --host 127.0.0.1 --port 8788 --no-access-log > """ & logFile & """ 2>&1"""
shell.Run cmd, 0, False

WScript.Sleep 2000
shell.Run "http://127.0.0.1:8788", 1, False
