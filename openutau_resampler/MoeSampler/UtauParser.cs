using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;

namespace MoeSampler;

public sealed class ResamplerRequest
{
    public string InputWav { get; set; } = "";
    public string OutputWav { get; set; } = "";
    public string PitchName { get; set; } = "A4";
    public double Velocity { get; set; } = 100.0;
    public string Flags { get; set; } = "";
    public double OffsetMs { get; set; } = 0.0;
    public double LengthMs { get; set; } = 500.0;
    public double ConsonantMs { get; set; } = 50.0;
    public double CutoffMs { get; set; } = 0.0;
    public double Volume { get; set; } = 100.0;
    public double Modulation { get; set; } = 0.0;
    public double Tempo { get; set; } = 120.0;
    public string PitchBendBase64 { get; set; } = "";
}

public sealed class ParsedFlags
{
    public double Gender { get; set; } = 0.0;        // g: [-100, 100], + = deeper/thicker
    public double Breathiness { get; set; } = 50.0;  // B: [0, 100], 50 = neutral
    public double Tension { get; set; } = 0.0;       // t / Mt: [-100, 100]
    public double GuidanceScale { get; set; } = 100.0; // Mo: [0, 200], 100 = 1.0x, 0 = off
    public bool LinearStretch { get; set; } = false; // l: linear stretch instead of ping-pong loop
    public double PeakComp { get; set; } = 86.0;     // P: peak loudness normalize target
}

public static class UtauParser
{
    private const string Base64Chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    public static ResamplerRequest ParseCliArgs(string[] args)
    {
        // Standard OpenUtau ExeResampler CLI (13 args):
        // 0:input 1:output 2:pitch 3:velocity 4:flags 5:offset 6:length 7:consonant 8:cutoff 9:vol 10:mod 11:!tempo 12:pitchbend
        var req = new ResamplerRequest();
        if (args.Length > 0) req.InputWav = args[0];
        if (args.Length > 1) req.OutputWav = args[1];
        if (args.Length > 2) req.PitchName = args[2];
        if (args.Length > 3) req.Velocity = ParseDouble(args[3], 100.0);
        if (args.Length > 4) req.Flags = args[4];
        if (args.Length > 5) req.OffsetMs = ParseDouble(args[5], 0.0);
        if (args.Length > 6) req.LengthMs = ParseDouble(args[6], 500.0);
        if (args.Length > 7) req.ConsonantMs = ParseDouble(args[7], 50.0);
        if (args.Length > 8) req.CutoffMs = ParseDouble(args[8], 0.0);
        if (args.Length > 9) req.Volume = ParseDouble(args[9], 100.0);
        if (args.Length > 10) req.Modulation = ParseDouble(args[10], 0.0);
        if (args.Length > 11)
        {
            string t = args[11].TrimStart('!');
            req.Tempo = Math.Max(10.0, ParseDouble(t, 120.0));
        }
        if (args.Length > 12) req.PitchBendBase64 = args[12];
        return req;
    }

    private static double ParseDouble(string s, double def)
    {
        return double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) ? v : def;
    }

    public static int ParseToneToMidi(string tone)
    {
        if (string.IsNullOrWhiteSpace(tone)) return 69;
        tone = tone.Trim();
        if (int.TryParse(tone, out int direct)) return direct;

        int i = 0;
        char note = char.ToUpperInvariant(tone[i++]);
        int semi = note switch
        {
            'C' => 0,
            'D' => 2,
            'E' => 4,
            'F' => 5,
            'G' => 7,
            'A' => 9,
            'B' => 11,
            _ => 9,
        };
        if (i < tone.Length && (tone[i] == '#' || tone[i] == 's'))
        {
            semi += 1;
            i++;
        }
        else if (i < tone.Length && tone[i] == 'b')
        {
            semi -= 1;
            i++;
        }
        int octave = 4;
        if (i < tone.Length && int.TryParse(tone.Substring(i), out int oct))
        {
            octave = oct;
        }
        return (octave + 1) * 12 + semi;
    }

    public static double MidiToHz(double midi) => 440.0 * Math.Pow(2.0, (midi - 69.0) / 12.0);
    public static double HzToMidi(double hz) => 69.0 + 12.0 * Math.Log2(Math.Max(hz, 1.0) / 440.0);

    public static int[] DecodeBase64Int12(string encoded)
    {
        if (string.IsNullOrEmpty(encoded)) return Array.Empty<int>();
        var result = new List<int>(encoded.Length);
        int i = 0;
        int lastVal = 0;
        while (i < encoded.Length)
        {
            if (encoded[i] == '#')
            {
                int end = encoded.IndexOf('#', i + 1);
                if (end > i + 1 && int.TryParse(encoded.AsSpan(i + 1, end - i - 1), out int count))
                {
                    for (int k = 0; k < count; k++) result.Add(lastVal);
                    i = end + 1;
                    continue;
                }
                break;
            }
            if (i + 1 >= encoded.Length) break;
            int hi = Base64Chars.IndexOf(encoded[i]);
            int lo = Base64Chars.IndexOf(encoded[i + 1]);
            i += 2;
            if (hi < 0 || lo < 0) continue;
            int val = (hi << 6) | lo;
            if (val >= 2048) val -= 4096;
            lastVal = val;
            result.Add(val);
        }
        return result.ToArray();
    }

    public static ParsedFlags ParseFlags(string flags)
    {
        var pf = new ParsedFlags();
        if (string.IsNullOrWhiteSpace(flags)) return pf;
        int i = 0;
        while (i < flags.Length)
        {
            if (!char.IsLetter(flags[i]))
            {
                i++;
                continue;
            }
            // Match 2-char known flags first (Mt, Mo)
            string key;
            if (i + 1 < flags.Length && (flags.AsSpan(i, 2).Equals("Mt", StringComparison.Ordinal)
                || flags.AsSpan(i, 2).Equals("Mo", StringComparison.Ordinal)))
            {
                key = flags.Substring(i, 2);
                i += 2;
            }
            else
            {
                key = flags.Substring(i, 1);
                i += 1;
            }

            int start = i;
            if (i < flags.Length && (flags[i] == '+' || flags[i] == '-')) i++;
            while (i < flags.Length && (char.IsDigit(flags[i]) || flags[i] == '.')) i++;
            double val = 0.0;
            bool hasVal = i > start && double.TryParse(flags.AsSpan(start, i - start), NumberStyles.Float, CultureInfo.InvariantCulture, out val);
            if (!hasVal) val = 0.0;

            switch (key)
            {
                case "g": pf.Gender = Math.Clamp(val, -100.0, 100.0); break;
                case "B": pf.Breathiness = Math.Clamp(val, 0.0, 100.0); break;
                case "t": pf.Tension = Math.Clamp(pf.Tension + val, -100.0, 100.0); break;
                case "Mt": pf.Tension = Math.Clamp(pf.Tension + val, -100.0, 100.0); break;
                case "Mo": pf.GuidanceScale = Math.Clamp(val, 0.0, 200.0); break;
                case "l": pf.LinearStretch = true; break;
                case "P": pf.PeakComp = Math.Clamp(val, 0.0, 100.0); break;
            }
        }
        return pf;
    }
}

public static class WavIO
{
    public static float[] ReadMono44100(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        using var br = new BinaryReader(fs);
        string riff = Encoding.ASCII.GetString(br.ReadBytes(4));
        if (riff != "RIFF") throw new InvalidDataException($"Not a WAV file: {path}");
        br.ReadInt32(); // file size
        string wave = Encoding.ASCII.GetString(br.ReadBytes(4));
        if (wave != "WAVE") throw new InvalidDataException($"Not a WAVE chunk: {path}");

        short audioFormat = 1;
        short channels = 1;
        int sampleRate = 44100;
        short bitsPerSample = 16;
        byte[]? dataBytes = null;

        while (fs.Position + 8 <= fs.Length)
        {
            string chunkId = Encoding.ASCII.GetString(br.ReadBytes(4));
            int chunkSize = br.ReadInt32();
            long nextPos = fs.Position + chunkSize + (chunkSize & 1);
            if (chunkId == "fmt ")
            {
                audioFormat = br.ReadInt16();
                channels = br.ReadInt16();
                sampleRate = br.ReadInt32();
                br.ReadInt32(); // byteRate
                br.ReadInt16(); // blockAlign
                bitsPerSample = br.ReadInt16();
            }
            else if (chunkId == "data")
            {
                dataBytes = br.ReadBytes(chunkSize);
            }
            fs.Position = Math.Min(nextPos, fs.Length);
        }

        if (dataBytes == null) throw new InvalidDataException($"No data chunk in WAV: {path}");
        int bytesPerSample = bitsPerSample / 8;
        int totalFrames = dataBytes.Length / (bytesPerSample * channels);
        var mono = new float[totalFrames];

        for (int f = 0; f < totalFrames; f++)
        {
            double acc = 0.0;
            for (int ch = 0; ch < channels; ch++)
            {
                int off = (f * channels + ch) * bytesPerSample;
                double s = 0.0;
                if (audioFormat == 3 && bitsPerSample == 32)
                {
                    s = BitConverter.ToSingle(dataBytes, off);
                }
                else if (bitsPerSample == 16)
                {
                    s = BitConverter.ToInt16(dataBytes, off) / 32768.0;
                }
                else if (bitsPerSample == 24)
                {
                    int v = dataBytes[off] | (dataBytes[off + 1] << 8) | (dataBytes[off + 2] << 16);
                    if ((v & 0x800000) != 0) v |= unchecked((int)0xFF000000);
                    s = v / 8388608.0;
                }
                else if (bitsPerSample == 32)
                {
                    s = BitConverter.ToInt32(dataBytes, off) / 2147483648.0;
                }
                else if (bitsPerSample == 8)
                {
                    s = (dataBytes[off] - 128) / 128.0;
                }
                acc += s;
            }
            mono[f] = (float)(acc / channels);
        }

        if (sampleRate == 44100) return mono;

        // Resample to 44100 Hz (Catmull-Rom cubic interpolation)
        double ratio = 44100.0 / sampleRate;
        int outLen = Math.Max(1, (int)Math.Round(totalFrames * ratio));
        var resampled = new float[outLen];
        for (int i = 0; i < outLen; i++)
        {
            double srcPos = i / ratio;
            int idx = (int)Math.Floor(srcPos);
            double t = srcPos - idx;
            float p0 = mono[Math.Clamp(idx - 1, 0, totalFrames - 1)];
            float p1 = mono[Math.Clamp(idx, 0, totalFrames - 1)];
            float p2 = mono[Math.Clamp(idx + 1, 0, totalFrames - 1)];
            float p3 = mono[Math.Clamp(idx + 2, 0, totalFrames - 1)];
            double t2 = t * t;
            double t3 = t2 * t;
            double v = 0.5 * ((2.0 * p1) + (-p0 + p2) * t + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            resampled[i] = (float)Math.Clamp(v, -1.0, 1.0);
        }
        return resampled;
    }

    public static void WriteMono16(string path, float[] samples, int sampleRate = 44100)
    {
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        int dataSize = samples.Length * 2;
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        using var bw = new BinaryWriter(fs);
        bw.Write(Encoding.ASCII.GetBytes("RIFF"));
        bw.Write(36 + dataSize);
        bw.Write(Encoding.ASCII.GetBytes("WAVE"));
        bw.Write(Encoding.ASCII.GetBytes("fmt "));
        bw.Write(16);
        bw.Write((short)1);  // PCM
        bw.Write((short)1);  // Mono
        bw.Write(sampleRate);
        bw.Write(sampleRate * 2);
        bw.Write((short)2);
        bw.Write((short)16);
        bw.Write(Encoding.ASCII.GetBytes("data"));
        bw.Write(dataSize);
        for (int i = 0; i < samples.Length; i++)
        {
            float clamped = Math.Clamp(samples[i], -1.0f, 1.0f);
            short s = (short)Math.Round(clamped * 32767.0f);
            bw.Write(s);
        }
    }
}

public static class FrqLoader
{
    public static (float[] f0Frames, float avgF0) LoadOrEstimateF0(string wavPath, float[] samples, int sr = 44100, int hopSize = 512)
    {
        int numFrames = Math.Max(1, samples.Length / hopSize);

        // 1. Try classic UTAU .frq file (<name>_wav.frq)
        string frqPath = Path.ChangeExtension(wavPath, null) + "_wav.frq";
        if (File.Exists(frqPath))
        {
            try
            {
                using var fs = new FileStream(frqPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                using var br = new BinaryReader(fs);
                string hdr = Encoding.ASCII.GetString(br.ReadBytes(8));
                if (hdr == "FREQ0003")
                {
                    int samplesPerFrq = br.ReadInt32();
                    double avgF0 = br.ReadDouble();
                    br.ReadBytes(16); // reserved
                    int nEntries = br.ReadInt32();
                    var rawF0 = new float[nEntries];
                    for (int i = 0; i < nEntries; i++)
                    {
                        rawF0[i] = (float)br.ReadDouble();
                        br.ReadDouble(); // amp
                    }
                    var aligned = new float[numFrames];
                    double step = (double)hopSize / Math.Max(1, samplesPerFrq);
                    for (int t = 0; t < numFrames; t++)
                    {
                        int idx = Math.Clamp((int)Math.Round(t * step), 0, Math.Max(0, nEntries - 1));
                        aligned[t] = nEntries > 0 ? rawF0[idx] : 0f;
                    }
                    return (InterpolateF0(aligned, (float)avgF0), avgF0 > 40 ? (float)avgF0 : ComputeMedianF0(aligned));
                }
            }
            catch { /* fall back to YIN */ }
        }

        // 2. Try cached .moefrq
        string cachePath = wavPath + ".moefrq";
        if (File.Exists(cachePath) && File.GetLastWriteTimeUtc(cachePath) >= File.GetLastWriteTimeUtc(wavPath))
        {
            try
            {
                using var br = new BinaryReader(File.Open(cachePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite));
                int len = br.ReadInt32();
                float avg = br.ReadSingle();
                if (len == numFrames)
                {
                    var arr = new float[len];
                    for (int i = 0; i < len; i++) arr[i] = br.ReadSingle();
                    return (arr, avg);
                }
            }
            catch { /* recompute */ }
        }

        // 3. Fast YIN pitch estimator (65 Hz .. 1100 Hz)
        var f0 = EstimateYinF0(samples, sr, hopSize, numFrames);
        float med = ComputeMedianF0(f0);
        var interp = InterpolateF0(f0, med);
        try
        {
            using var bw = new BinaryWriter(File.Open(cachePath, FileMode.Create, FileAccess.Write, FileShare.None));
            bw.Write(interp.Length);
            bw.Write(med);
            for (int i = 0; i < interp.Length; i++) bw.Write(interp[i]);
        }
        catch { /* non-fatal */ }

        return (interp, med);
    }

    private static float[] EstimateYinF0(float[] x, int sr, int hopSize, int numFrames)
    {
        int minLag = Math.Max(2, sr / 1100);
        int maxLag = Math.Min(1024, sr / 65);
        int win = maxLag + 256;
        var f0 = new float[numFrames];
        var diff = new float[maxLag + 1];
        var cmndf = new float[maxLag + 1];

        for (int t = 0; t < numFrames; t++)
        {
            int center = t * hopSize;
            int start = center - win / 2;
            // Energy gate
            double energy = 0.0;
            for (int i = 0; i < win; i++)
            {
                int idx = start + i;
                if (idx >= 0 && idx < x.Length) energy += x[idx] * x[idx];
            }
            if (energy / win < 1e-6)
            {
                f0[t] = 0f;
                continue;
            }

            // Downsample by 2 for 4x faster YIN while preserving < 0.5% accuracy at 44.1 kHz
            int dsMin = Math.Max(2, minLag / 2);
            int dsMax = maxLag / 2;
            int dsWin = dsMax;
            cmndf[0] = 1.0f;
            float runningSum = 0.0f;
            for (int tau = 1; tau <= dsMax; tau++)
            {
                float d = 0.0f;
                for (int j = 0; j < dsWin; j++)
                {
                    int i1 = start + j * 2;
                    int i2 = i1 + tau * 2;
                    float v1 = (i1 >= 0 && i1 < x.Length) ? x[i1] : 0f;
                    float v2 = (i2 >= 0 && i2 < x.Length) ? x[i2] : 0f;
                    float dv = v1 - v2;
                    d += dv * dv;
                }
                diff[tau] = d;
                runningSum += d;
                cmndf[tau] = runningSum > 1e-9f ? d * tau / runningSum : 1.0f;
            }

            int bestTau = -1;
            const float thresh = 0.15f;
            for (int tau = dsMin; tau < dsMax; tau++)
            {
                if (cmndf[tau] < thresh)
                {
                    while (tau + 1 < dsMax && cmndf[tau + 1] < cmndf[tau]) tau++;
                    bestTau = tau;
                    break;
                }
            }
            if (bestTau < 0)
            {
                float minV = 0.45f;
                for (int tau = dsMin; tau < dsMax; tau++)
                {
                    if (cmndf[tau] < minV)
                    {
                        minV = cmndf[tau];
                        bestTau = tau;
                    }
                }
            }

            if (bestTau > dsMin && bestTau < dsMax - 1)
            {
                // Parabolic interpolation
                float a = cmndf[bestTau - 1];
                float b = cmndf[bestTau];
                float c = cmndf[bestTau + 1];
                float denom = 2.0f * (a - 2.0f * b + c);
                float shift = Math.Abs(denom) > 1e-9f ? (a - c) / denom : 0f;
                float exactLag = (bestTau + Math.Clamp(shift, -0.5f, 0.5f)) * 2.0f;
                f0[t] = sr / exactLag;
            }
            else if (bestTau > 0)
            {
                f0[t] = sr / (bestTau * 2.0f);
            }
        }
        return f0;
    }

    private static float ComputeMedianF0(float[] f0)
    {
        var voiced = new List<float>();
        foreach (float v in f0) if (v > 50f && v < 1200f) voiced.Add(v);
        if (voiced.Count == 0) return 261.63f; // C4 fallback
        voiced.Sort();
        return voiced[voiced.Count / 2];
    }

    private static float[] InterpolateF0(float[] f0, float fallback)
    {
        int n = f0.Length;
        var outF0 = new float[n];
        int first = -1, last = -1;
        for (int i = 0; i < n; i++)
        {
            if (f0[i] > 50f)
            {
                if (first < 0) first = i;
                last = i;
            }
        }
        if (first < 0)
        {
            Array.Fill(outF0, fallback > 50f ? fallback : 261.63f);
            return outF0;
        }
        for (int i = 0; i <= first; i++) outF0[i] = f0[first];
        for (int i = last; i < n; i++) outF0[i] = f0[last];
        int prev = first;
        for (int i = first + 1; i <= last; i++)
        {
            if (f0[i] > 50f)
            {
                outF0[i] = f0[i];
                int gap = i - prev;
                for (int k = 1; k < gap; k++)
                {
                    float alpha = (float)k / gap;
                    outF0[prev + k] = f0[prev] * (1f - alpha) + f0[i] * alpha;
                }
                prev = i;
            }
        }
        return outF0;
    }
}
