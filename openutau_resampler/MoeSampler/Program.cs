using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Text;
using System.Text.Json;
using System.Threading;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace MoeSampler;

internal static class Program
{
    private const int DefaultPort = 47891;
    private const int IdleTimeoutMs = 5 * 60 * 1000; // Auto-exit daemon after 5 min idle

    private static int Main(string[] args)
    {
        if (args.Length == 0)
        {
            Console.WriteLine("MoeSampler v1.1 — Renderer-Guided MoE-PC-NSF-HiFiGAN Resampler for OpenUtau");
            Console.WriteLine("Usage: MoeSampler <in.wav> <out.wav> <pitch> <vel> [flags] [offset] [length] [consonant] [cutoff] [vol] [mod] [!tempo] [pitchbend]");
            Console.WriteLine("       MoeSampler --server [port]");
            Console.WriteLine("       MoeSampler --direct <utau args...>");
            Console.WriteLine("       MoeSampler --ping [port] | --stop [port]");
            return 0;
        }

        string appDir = AppContext.BaseDirectory;
        string cmd = args[0];

        if (cmd == "--server")
        {
            int port = args.Length > 1 && int.TryParse(args[1], out int p) ? p : DefaultPort;
            return RunServer(appDir, port);
        }

        if (cmd == "--ping")
        {
            int port = args.Length > 1 && int.TryParse(args[1], out int p) ? p : DefaultPort;
            var status = TrySendCommand(port, "__PING__", out string? resp);
            if (status == SendStatus.Ok)
            {
                Console.WriteLine(resp);
                return 0;
            }
            Console.WriteLine("NOT_RUNNING");
            return 1;
        }

        if (cmd == "--stop")
        {
            int port = args.Length > 1 && int.TryParse(args[1], out int p) ? p : DefaultPort;
            TrySendCommand(port, "__STOP__", out _);
            return 0;
        }

        if (cmd == "--direct")
        {
            return RunDirectWithOnnx(appDir, args[1..]);
        }

        // Ultra-fast OpenUtau Resampler client path:
        // Zero OnnxRuntime load, zero System.Text.Json reflection, zero process enumeration!
        return RunClient(appDir, args, DefaultPort);
    }

    private enum SendStatus { Ok, ConnectionFailed, ServerError }

    private static string EncodeArgsLine(string[] args)
    {
        var sb = new StringBuilder(256);
        sb.Append("ARGS");
        for (int i = 0; i < args.Length; i++)
        {
            sb.Append('\t');
            // UTAU args never contain raw tab/newline; strip if present so Windows backslashes stay untouched
            string a = args[i];
            if (a.IndexOfAny(new[] { '\t', '\r', '\n' }) >= 0)
            {
                a = a.Replace('\t', ' ').Replace('\r', ' ').Replace('\n', ' ');
            }
            sb.Append(a);
        }
        return sb.ToString();
    }

    private static string[] DecodeArgsLine(string line)
    {
        string body = line.Length > 5 ? line.Substring(5) : string.Empty;
        return body.Split('\t');
    }

    private static int RunClient(string appDir, string[] cliArgs, int port)
    {
        string payload = EncodeArgsLine(cliArgs);
        var status = TrySendCommand(port, payload, out string? resp);
        if (status == SendStatus.Ok) return 0;
        if (status == SendStatus.ServerError)
        {
            Console.Error.WriteLine($"MoeSampler server error: {resp}");
            return 1;
        }

        // Launch detached daemon with bInheritHandles=false so OpenUtau's stdout/stderr pipes NEVER hang!
        string exePath = Environment.ProcessPath ?? Path.Combine(appDir, "MoeSampler.exe");
        LaunchDetachedNoInherit(exePath, $"--server {port}", appDir);

        // Wait up to 25s for daemon startup (ONNX CUDA init)
        var sw = Stopwatch.StartNew();
        while (sw.ElapsedMilliseconds < 25000)
        {
            Thread.Sleep(50);
            status = TrySendCommand(port, payload, out resp);
            if (status == SendStatus.Ok) return 0;
            if (status == SendStatus.ServerError)
            {
                Console.Error.WriteLine($"MoeSampler server error: {resp}");
                return 1;
            }
        }

        // Fallback to direct in-process inference if daemon could not bind
        return RunDirectWithOnnx(appDir, cliArgs);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int RunDirectWithOnnx(string appDir, string[] cliArgs)
    {
        try
        {
            ConfigureNativeDllSearch(appDir);
            var req = UtauParser.ParseCliArgs(cliArgs);
            using var worker = new MoeInferenceWorker(appDir);
            worker.RenderToFile(req);
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"MoeSampler error: {ex}");
            return 1;
        }
    }

    private static SendStatus TrySendCommand(int port, string payload, out string? response)
    {
        response = null;
        try
        {
            using var sock = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp);
            sock.NoDelay = true;
            sock.ReceiveTimeout = 60000;
            sock.SendTimeout = 10000;

            var ar = sock.BeginConnect(IPAddress.Loopback, port, null, null);
            if (!ar.AsyncWaitHandle.WaitOne(350))
            {
                return SendStatus.ConnectionFailed;
            }
            sock.EndConnect(ar);

            byte[] sendBytes = Encoding.UTF8.GetBytes(payload + "\n");
            int sent = 0;
            while (sent < sendBytes.Length)
            {
                sent += sock.Send(sendBytes, sent, sendBytes.Length - sent, SocketFlags.None);
            }

            byte[] recvBuf = new byte[512];
            int total = 0;
            while (total < recvBuf.Length)
            {
                int n = sock.Receive(recvBuf, total, recvBuf.Length - total, SocketFlags.None);
                if (n <= 0) break;
                total += n;
                if (Array.IndexOf(recvBuf, (byte)'\n', total - n, n) >= 0) break;
            }

            string resp = Encoding.UTF8.GetString(recvBuf, 0, total).Trim();
            response = resp;
            if (resp.StartsWith("OK", StringComparison.Ordinal))
                return SendStatus.Ok;
            return SendStatus.ServerError;
        }
        catch (SocketException)
        {
            return SendStatus.ConnectionFailed;
        }
        catch (Exception ex)
        {
            response = ex.Message;
            return SendStatus.ConnectionFailed;
        }
    }

    private static string[] DiscoverNativeDirs(string appDir)
    {
        var dirs = new List<string> { appDir };

        string? envDir = Environment.GetEnvironmentVariable("OPENUTAU_DIR");
        if (!string.IsNullOrWhiteSpace(envDir) && Directory.Exists(envDir))
            dirs.Add(envDir);

        // Automatically detect running OpenUtau.exe directory when invoked by OpenUtau
        try
        {
            foreach (var p in Process.GetProcessesByName("OpenUtau"))
            {
                try
                {
                    string? exe = p.MainModule?.FileName;
                    string? d = exe != null ? Path.GetDirectoryName(exe) : null;
                    if (!string.IsNullOrEmpty(d) && Directory.Exists(d))
                        dirs.Add(d);
                }
                catch { }
                finally { p.Dispose(); }
            }
        }
        catch { }

        string[] fallbacks =
        {
            @"C:\Program Files\OpenUtau",
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "OpenUtau"),
            @"C:\ProgramData\NVIDIA\cudnn\bin",
        };
        foreach (string d in fallbacks)
        {
            if (Directory.Exists(d)) dirs.Add(d);
        }

        return dirs.Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern bool SetDllDirectoryW(string? lpPathName);

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void ConfigureNativeDllSearch(string appDir)
    {
        string[] nativeDirs = DiscoverNativeDirs(appDir);

        string existingPath = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
        string prefix = string.Join(Path.PathSeparator, nativeDirs);
        Environment.SetEnvironmentVariable("PATH", prefix + Path.PathSeparator + existingPath);

        string? onnxDir = nativeDirs.FirstOrDefault(d =>
        {
            string p = Path.Combine(d, "onnxruntime.dll");
            return File.Exists(p) && new FileInfo(p).Length > 100_000;
        });
        if (OperatingSystem.IsWindows() && !string.IsNullOrEmpty(onnxDir))
        {
            SetDllDirectoryW(onnxDir);
        }

        IntPtr ResolveFromNativeDirs(string name, System.Reflection.Assembly assembly, DllImportSearchPath? searchPath)
        {
            string dll = name.EndsWith(".dll", StringComparison.OrdinalIgnoreCase) ? name : name + ".dll";
            foreach (string dir in nativeDirs)
            {
                string candidate = Path.Combine(dir, dll);
                if (File.Exists(candidate) && (!dll.Equals("onnxruntime.dll", StringComparison.OrdinalIgnoreCase) || new FileInfo(candidate).Length > 100_000))
                {
                    if (NativeLibrary.TryLoad(candidate, out var handle))
                        return handle;
                }
            }
            return IntPtr.Zero;
        }

        NativeLibrary.SetDllImportResolver(typeof(InferenceSession).Assembly, ResolveFromNativeDirs);
        AssemblyLoadContext.Default.ResolvingUnmanagedDll += (_, name) =>
            ResolveFromNativeDirs(name, typeof(Program).Assembly, null);
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct STARTUPINFO
    {
        public int cb;
        public string? lpReserved;
        public string? lpDesktop;
        public string? lpTitle;
        public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
        public short wShowWindow, cbReserved2;
        public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PROCESS_INFORMATION
    {
        public IntPtr hProcess, hThread;
        public int dwProcessId, dwThreadId;
    }

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern bool CreateProcessW(
        string? lpApplicationName,
        string lpCommandLine,
        IntPtr lpProcessAttributes,
        IntPtr lpThreadAttributes,
        bool bInheritHandles,
        uint dwCreationFlags,
        IntPtr lpEnvironment,
        string? lpCurrentDirectory,
        ref STARTUPINFO lpStartupInfo,
        out PROCESS_INFORMATION lpProcessInformation);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr hObject);

    private static void LaunchDetachedNoInherit(string exePath, string arguments, string workDir)
    {
        if (OperatingSystem.IsWindows())
        {
            const uint DETACHED_PROCESS = 0x00000008;
            const uint CREATE_NO_WINDOW = 0x08000000;
            var si = new STARTUPINFO { cb = Marshal.SizeOf<STARTUPINFO>() };
            string cmdLine = $"\"{exePath}\" {arguments}";
            if (CreateProcessW(
                exePath,
                cmdLine,
                IntPtr.Zero,
                IntPtr.Zero,
                false,
                DETACHED_PROCESS | CREATE_NO_WINDOW,
                IntPtr.Zero,
                workDir,
                ref si,
                out var pi))
            {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
                return;
            }
        }

        var psi = new ProcessStartInfo
        {
            FileName = exePath,
            Arguments = arguments,
            WorkingDirectory = workDir,
            UseShellExecute = true,
            WindowStyle = ProcessWindowStyle.Hidden,
        };
        Process.Start(psi);
    }

    private static void WriteLog(string appDir, string msg)
    {
        try
        {
            string logPath = Path.Combine(appDir, "MoeSampler.log");
            File.AppendAllText(logPath, $"[{DateTime.Now:yyyy-MM-dd HH:mm:ss.fff}] {msg}{Environment.NewLine}");
        }
        catch { }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int RunServer(string appDir, int port)
    {
        try
        {
            ConfigureNativeDllSearch(appDir);
            return RunServerCore(appDir, port);
        }
        catch (Exception ex)
        {
            WriteLog(appDir, $"FATAL daemon error: {ex}");
            return 1;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int RunServerCore(string appDir, int port)
    {
        using var mutex = new Mutex(true, $"Global\\MoeSampler_Daemon_{port}", out bool createdNew);
        if (!createdNew) return 0;

        var swInit = Stopwatch.StartNew();
        using var worker = new MoeInferenceWorker(appDir);
        WriteLog(appDir, $"Daemon started on 127.0.0.1:{port} | provider={worker.ProviderName} | guidance={worker.HasGuidanceInput} | init={swInit.ElapsedMilliseconds} ms");
        if (!string.IsNullOrEmpty(worker.CudaError))
            WriteLog(appDir, $"CUDA fallback note: {worker.CudaError}");

        var listener = new TcpListener(IPAddress.Loopback, port);
        listener.Start();

        var lastActivity = Stopwatch.StartNew();
        bool stopping = false;
        while (!stopping)
        {
            // Kernel-level Poll wakes in <0.1ms on incoming connection (vs ~15.6ms Thread.Sleep tick!)
            if (!listener.Server.Poll(500_000, SelectMode.SelectRead))
            {
                if (lastActivity.ElapsedMilliseconds > IdleTimeoutMs) break;
                continue;
            }
            lastActivity.Restart();
            using var client = listener.AcceptTcpClient();
            client.NoDelay = true;
            using var stream = client.GetStream();
            using var reader = new StreamReader(stream, Encoding.UTF8, leaveOpen: true);
            using var writer = new StreamWriter(stream, new UTF8Encoding(false), leaveOpen: true) { AutoFlush = true };
            try
            {
                string? line = reader.ReadLine();
                if (string.IsNullOrWhiteSpace(line)) continue;

                if (line == "__PING__")
                {
                    writer.WriteLine($"OK provider={worker.ProviderName} guidance={worker.HasGuidanceInput}");
                    continue;
                }
                if (line == "__STOP__")
                {
                    writer.WriteLine("OK stopping");
                    stopping = true;
                    continue;
                }

                ResamplerRequest? req;
                if (line.StartsWith("ARGS\t", StringComparison.Ordinal))
                {
                    req = UtauParser.ParseCliArgs(DecodeArgsLine(line));
                }
                else
                {
                    req = JsonSerializer.Deserialize<ResamplerRequest>(line);
                }

                if (req == null)
                {
                    writer.WriteLine("ERR: invalid request");
                    continue;
                }
                worker.RenderToFile(req);
                writer.WriteLine("OK");
            }
            catch (Exception ex)
            {
                WriteLog(appDir, $"Render error: {ex}");
                try
                {
                    writer.WriteLine("ERR: " + ex.Message.Replace('\n', ' ').Replace('\r', ' '));
                }
                catch { }
            }
        }
        listener.Stop();
        WriteLog(appDir, "Daemon stopped cleanly.");
        return 0;
    }
}

public sealed class MoeInferenceWorker : IDisposable
{
    private readonly AcousticGBufferEngine _gbuffer;
    private readonly InferenceSession _session;
    private readonly object _lock = new();

    public bool HasGuidanceInput { get; }
    public string ProviderName { get; }
    public string? CudaError { get; }

    public MoeInferenceWorker(string appDir)
    {
        string melBasisPath = Path.Combine(appDir, "mel_basis.bin");
        string modelPath = Path.Combine(appDir, "moe_guided_v1.1.onnx");
        if (!File.Exists(modelPath))
        {
            throw new FileNotFoundException($"Missing ONNX model: {modelPath}");
        }

        _gbuffer = new AcousticGBufferEngine(melBasisPath);

        InferenceSession? sess = null;
        string provider = "CPU";
        string? cudaErr = null;
        try
        {
            using var opts = new SessionOptions();
            opts.AppendExecutionProvider_CUDA(0);
            sess = new InferenceSession(modelPath, opts);
            provider = "CUDA";
        }
        catch (Exception ex)
        {
            cudaErr = ex.Message;
            using var cpuOpts = new SessionOptions();
            sess = new InferenceSession(modelPath, cpuOpts);
            provider = "CPU";
        }
        _session = sess;
        ProviderName = provider;
        CudaError = cudaErr;
        HasGuidanceInput = _session.InputMetadata.ContainsKey("guidance");
    }

    public void RenderToFile(ResamplerRequest req)
    {
        var plan = _gbuffer.BuildUtauRenderPlan(req);
        int T = plan.NumFrames;

        var melTensor = new DenseTensor<float>(plan.MelFlat, new[] { 1, T, AcousticGBufferEngine.NMels });
        var f0Tensor = new DenseTensor<float>(plan.F0, new[] { 1, T });
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("mel", melTensor),
            NamedOnnxValue.CreateFromTensor("f0", f0Tensor),
        };
        if (HasGuidanceInput)
        {
            var gTensor = new DenseTensor<float>(plan.GuidanceFlat, new[] { 1, T, AcousticGBufferEngine.GuidanceDim });
            inputs.Add(NamedOnnxValue.CreateFromTensor("guidance", gTensor));
        }

        float[] wav;
        lock (_lock)
        {
            using var results = _session.Run(inputs);
            wav = results.First().AsTensor<float>().ToArray();
        }

        int targetLen = plan.TargetSamples;
        var outSamples = new float[targetLen];
        int copyLen = Math.Min(wav.Length, targetLen);
        float vol = (float)Math.Clamp(req.Volume / 100.0, 0.0, 2.0);
        for (int i = 0; i < copyLen; i++)
        {
            outSamples[i] = Math.Clamp(wav[i] * vol, -0.999f, 0.999f);
        }

        int fade = Math.Min(132, targetLen / 4); // ~3ms fade-in/out
        for (int i = 0; i < fade; i++)
        {
            float w = (float)i / fade;
            outSamples[i] *= w;
            outSamples[targetLen - 1 - i] *= w;
        }

        WavIO.WriteMono16(req.OutputWav, outSamples, AcousticGBufferEngine.SampleRate);
    }

    public void Dispose()
    {
        _session.Dispose();
    }
}
