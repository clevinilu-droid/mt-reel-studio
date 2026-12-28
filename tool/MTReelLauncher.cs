using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Threading;
using System.Windows.Forms;

internal static class Program
{
    private const string Url = "http://127.0.0.1:8788";
    private const string HealthUrl = "http://127.0.0.1:8788/api/status";

    private static bool IsServerReady()
    {
        try
        {
            var req = (HttpWebRequest)WebRequest.Create(HealthUrl);
            req.Timeout = 1200;
            req.ReadWriteTimeout = 1200;
            using (var resp = (HttpWebResponse)req.GetResponse())
            {
                return (int)resp.StatusCode >= 200 && (int)resp.StatusCode < 500;
            }
        }
        catch
        {
            return false;
        }
    }

    private static void KillPort8788()
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "powershell",
                Arguments = "-NoProfile -WindowStyle Hidden -Command \"Get-NetTCPConnection -LocalPort 8788 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }\"",
                CreateNoWindow = true,
                UseShellExecute = false,
                WindowStyle = ProcessWindowStyle.Hidden
            };
            using (var p = Process.Start(psi))
            {
                if (p != null) p.WaitForExit(5000);
            }
        }
        catch { }
    }

    [STAThread]
    private static void Main(string[] args)
    {
        bool forceRestart = false;
        foreach (var a in args)
        {
            if (string.Equals(a, "--restart", StringComparison.OrdinalIgnoreCase))
                forceRestart = true;
        }

        string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
        string rootDir = Directory.GetParent(exeDir) != null
            ? Directory.GetParent(exeDir).FullName
            : exeDir;
        string pyExe = Path.Combine(rootDir, ".venv", "Scripts", "python.exe");
        string logFile = Path.Combine(exeDir, "server.log");

        if (forceRestart)
        {
            KillPort8788();
            Thread.Sleep(500);
        }

        if (!IsServerReady())
        {
            if (!File.Exists(pyExe))
            {
                MessageBox.Show(
                    "Khong tim thay Python virtualenv:\n" + pyExe,
                    "MT-Reel Auto Tool",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return;
            }

            try
            {
                var cmdArgs = "/c \"\"" + pyExe + "\" -m uvicorn tool.app:app --host 127.0.0.1 --port 8788 --no-access-log > \"" + logFile + "\" 2>&1\"";
                var psi = new ProcessStartInfo
                {
                    FileName = "cmd.exe",
                    Arguments = cmdArgs,
                    WorkingDirectory = rootDir,
                    CreateNoWindow = true,
                    UseShellExecute = false,
                    WindowStyle = ProcessWindowStyle.Hidden
                };
                Process.Start(psi);

                for (int i = 0; i < 20; i++)
                {
                    Thread.Sleep(400);
                    if (IsServerReady()) break;
                }
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Khong khoi dong duoc MT-Reel Auto Tool:\n" + ex.Message,
                    "MT-Reel Auto Tool",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return;
            }
        }

        try
        {
            Process.Start(new ProcessStartInfo
            {
                FileName = Url,
                UseShellExecute = true
            });
        }
        catch { }
    }
}
