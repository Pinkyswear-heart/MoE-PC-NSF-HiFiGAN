using System;
using System.Collections.Generic;
using System.IO;

namespace MoeSampler;

/// <summary>
/// Extracts bit-exact 44.1kHz / 128-bin Slaney natural-log Mel spectrograms (matching
/// PitchAdjustableMelSpectrogram in SingingVocoders) and constructs the 6-channel
/// Renderer Guidance Acoustic G-Buffer for Renderer-Guided MoE-PC-NSF-HiFiGAN v1.1.
/// </summary>
public sealed class AcousticGBufferEngine
{
    public const int SampleRate = 44100;
    public const int NFft = 2048;
    public const int HopSize = 512;
    public const int NMels = 128;
    public const int NBins = NFft / 2 + 1; // 1025
    public const int GuidanceDim = 6;

    private readonly float[] _melBasis; // [128 * 1025]
    private readonly float[] _hannWindow;
    private readonly float[] _fftCos;
    private readonly float[] _fftSin;
    private readonly int[] _bitRev;

    private sealed class CachedVoiceSample
    {
        public DateTime LastWriteUtc { get; init; }
        public float[,] FullMel { get; init; } = new float[0, 0];
        public float[] FullF0 { get; init; } = Array.Empty<float>();
        public double AvgSrcF0 { get; init; }
        public double TotalMs { get; init; }
    }

    private readonly Dictionary<string, CachedVoiceSample> _sampleCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly LinkedList<string> _cacheOrder = new();
    private readonly object _cacheLock = new();
    private const int MaxCacheEntries = 64;

    public AcousticGBufferEngine(string melBasisPath)
    {
        byte[] raw = File.ReadAllBytes(melBasisPath);
        if (raw.Length != NMels * NBins * sizeof(float))
        {
            throw new InvalidDataException($"mel_basis.bin size mismatch: expected {NMels * NBins * 4}, got {raw.Length}");
        }
        _melBasis = new float[NMels * NBins];
        Buffer.BlockCopy(raw, 0, _melBasis, 0, raw.Length);

        // Periodic Hann window matching torch.hann_window(2048)
        _hannWindow = new float[NFft];
        for (int i = 0; i < NFft; i++)
        {
            _hannWindow[i] = 0.5f * (1.0f - MathF.Cos(2.0f * MathF.PI * i / NFft));
        }

        // Precompute Radix-2 FFT tables for N = 2048
        _fftCos = new float[NFft / 2];
        _fftSin = new float[NFft / 2];
        for (int i = 0; i < NFft / 2; i++)
        {
            double angle = -2.0 * Math.PI * i / NFft;
            _fftCos[i] = (float)Math.Cos(angle);
            _fftSin[i] = (float)Math.Sin(angle);
        }
        _bitRev = new int[NFft];
        int bits = 11; // log2(2048)
        for (int i = 0; i < NFft; i++)
        {
            int r = 0, x = i;
            for (int b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
            _bitRev[i] = r;
        }
    }

    private void Fft2048(float[] re, float[] im)
    {
        for (int i = 0; i < NFft; i++)
        {
            int j = _bitRev[i];
            if (j > i)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }
        for (int len = 2; len <= NFft; len <<= 1)
        {
            int half = len >> 1;
            int step = NFft / len;
            for (int i = 0; i < NFft; i += len)
            {
                for (int j = 0; j < half; j++)
                {
                    int tw = j * step;
                    float wr = _fftCos[tw];
                    float wi = _fftSin[tw];
                    int u = i + j;
                    int v = u + half;
                    float tr = wr * re[v] - wi * im[v];
                    float ti = wr * im[v] + wi * re[v];
                    re[v] = re[u] - tr;
                    im[v] = im[u] - ti;
                    re[u] += tr;
                    im[u] += ti;
                }
            }
        }
    }

    private static int ReflectIndex(int idx, int len)
    {
        if (len <= 1) return 0;
        while (idx < 0 || idx >= len)
        {
            if (idx < 0) idx = -idx;
            if (idx >= len) idx = 2 * len - 2 - idx;
        }
        return idx;
    }

    /// <summary>
    /// Extract natural-log Mel spectrogram [T, 128] matching PitchAdjustableMelSpectrogram.
    /// Supports gender/formant shift via frequency-axis warping (g > 0 = lower formants / thicker voice).
    /// </summary>
    public float[,] ExtractMel(float[] audio, double genderShift = 0.0)
    {
        int padLeft = (NFft - HopSize) / 2;       // 768
        int padRight = (NFft - HopSize + 1) / 2;  // 768
        int paddedLen = audio.Length + padLeft + padRight;
        int nFrames = Math.Max(1, (paddedLen - NFft) / HopSize + 1);

        var mel = new float[nFrames, NMels];
        var re = new float[NFft];
        var im = new float[NFft];
        var mag = new float[NBins];
        var warpedMag = new float[NBins];

        // Gender flag g in [-100, 100]: +-100 corresponds to +-6 semitones formant shift
        double formantFactor = Math.Abs(genderShift) > 0.1
            ? Math.Pow(2.0, -(genderShift / 100.0) * 6.0 / 12.0)
            : 1.0;

        for (int t = 0; t < nFrames; t++)
        {
            int frameStart = t * HopSize - padLeft;
            for (int n = 0; n < NFft; n++)
            {
                int srcIdx = ReflectIndex(frameStart + n, audio.Length);
                re[n] = audio[srcIdx] * _hannWindow[n];
                im[n] = 0.0f;
            }
            Fft2048(re, im);

            for (int k = 0; k < NBins; k++)
            {
                mag[k] = MathF.Sqrt(re[k] * re[k] + im[k] * im[k]);
            }

            float[] spec = mag;
            if (Math.Abs(formantFactor - 1.0) > 1e-4)
            {
                // Formant warp: shift spectral envelope along frequency axis
                for (int k = 0; k < NBins; k++)
                {
                    double srcBin = k / formantFactor;
                    if (srcBin >= NBins - 1)
                    {
                        warpedMag[k] = 0.0f;
                    }
                    else
                    {
                        int i0 = (int)Math.Floor(srcBin);
                        float frac = (float)(srcBin - i0);
                        warpedMag[k] = mag[i0] * (1.0f - frac) + mag[i0 + 1] * frac;
                    }
                }
                spec = warpedMag;
            }

            for (int m = 0; m < NMels; m++)
            {
                int rowOff = m * NBins;
                float sum = 0.0f;
                for (int k = 0; k < NBins; k++)
                {
                    sum += _melBasis[rowOff + k] * spec[k];
                }
                mel[t, m] = MathF.Log(MathF.Max(sum, 1e-5f));
            }
        }
        return mel;
    }

    public sealed class RenderPlan
    {
        public float[] MelFlat { get; init; } = Array.Empty<float>();      // [1 * T * 128]
        public float[] F0 { get; init; } = Array.Empty<float>();           // [1 * T]
        public float[] GuidanceFlat { get; init; } = Array.Empty<float>(); // [1 * T * 6]
        public int NumFrames { get; init; }
        public int TargetSamples { get; init; }
    }

    private static void AddBoundaryPulse(float[] mask, double center, double sigma = 2.0)
    {
        int T = mask.Length;
        int lo = Math.Max(0, (int)Math.Floor(center - 4.0 * sigma));
        int hi = Math.Min(T - 1, (int)Math.Ceiling(center + 4.0 * sigma));
        for (int t = lo; t <= hi; t++)
        {
            double d = (t - center) / sigma;
            float v = (float)Math.Exp(-0.5 * d * d);
            if (v > mask[t]) mask[t] = v;
        }
    }

    private CachedVoiceSample LoadOrCacheSample(string inputWav, double genderShift)
    {
        string fullPath = Path.GetFullPath(inputWav);
        DateTime mtime = File.GetLastWriteTimeUtc(fullPath);
        string key = $"{fullPath}|{Math.Round(genderShift, 1):F1}";

        lock (_cacheLock)
        {
            if (_sampleCache.TryGetValue(key, out var hit) && hit.LastWriteUtc == mtime)
            {
                return hit;
            }
        }

        float[] fullAudio = WavIO.ReadMono44100(fullPath);
        var (fullF0, avgSrcF0) = FrqLoader.LoadOrEstimateF0(fullPath, fullAudio, SampleRate, HopSize);
        float[,] fullMel = ExtractMel(fullAudio, genderShift);
        var entry = new CachedVoiceSample
        {
            LastWriteUtc = mtime,
            FullMel = fullMel,
            FullF0 = fullF0,
            AvgSrcF0 = avgSrcF0,
            TotalMs = fullAudio.Length * 1000.0 / SampleRate,
        };

        lock (_cacheLock)
        {
            if (_sampleCache.ContainsKey(key))
            {
                _sampleCache[key] = entry;
            }
            else
            {
                if (_cacheOrder.Count >= MaxCacheEntries && _cacheOrder.First != null)
                {
                    string oldest = _cacheOrder.First.Value;
                    _cacheOrder.RemoveFirst();
                    _sampleCache.Remove(oldest);
                }
                _sampleCache[key] = entry;
                _cacheOrder.AddLast(key);
            }
        }
        return entry;
    }

    /// <summary>
    /// Build stretched Mel draft, target F0 contour, and exact 6-channel Renderer Guidance G-Buffer
    /// from an OpenUtau ResamplerRequest.
    /// </summary>
    public RenderPlan BuildUtauRenderPlan(ResamplerRequest req)
    {
        var flags = UtauParser.ParseFlags(req.Flags);
        var sample = LoadOrCacheSample(req.InputWav, flags.Gender);
        float[,] fullMel = sample.FullMel;
        float[] fullF0 = sample.FullF0;
        double avgSrcF0 = sample.AvgSrcF0;
        int srcTotalFrames = fullMel.GetLength(0);
        double totalMs = sample.TotalMs;

        // Resolve UTAU oto slice [startMs, endMs]
        double startMs = Math.Clamp(req.OffsetMs, 0.0, Math.Max(0.0, totalMs - 20.0));
        double endMs = req.CutoffMs < 0.0
            ? startMs - req.CutoffMs
            : totalMs - req.CutoffMs;
        endMs = Math.Clamp(endMs, startMs + 20.0, totalMs);

        double consSrcMs = Math.Clamp(req.ConsonantMs, 0.0, Math.Max(0.0, endMs - startMs - 10.0));
        double vowelSrcMs = Math.Max(10.0, (endMs - startMs) - consSrcMs);

        // Velocity scales consonant duration: 2^(1 - velocity/100)
        double velScale = Math.Pow(2.0, 1.0 - req.Velocity / 100.0);
        double consOutMs = consSrcMs * velScale;
        double targetMs = Math.Max(Math.Max(req.LengthMs, consOutMs + 20.0), 50.0);
        double vowelOutMs = Math.Max(10.0, targetMs - consOutMs);

        double frameMs = HopSize * 1000.0 / SampleRate; // ~11.61 ms
        int srcStartF = Math.Clamp((int)Math.Round(startMs / frameMs), 0, srcTotalFrames - 1);
        int srcConsEndF = Math.Clamp((int)Math.Round((startMs + consSrcMs) / frameMs), srcStartF, srcTotalFrames - 1);
        int srcEndF = Math.Clamp((int)Math.Round(endMs / frameMs), Math.Min(srcConsEndF + 1, srcTotalFrames - 1), srcTotalFrames - 1);

        int consSrcF = Math.Max(0, srcConsEndF - srcStartF);
        int vowelSrcF = Math.Max(1, srcEndF - srcConsEndF);

        int outConsF = consSrcF > 0 ? Math.Max(1, (int)Math.Round(consOutMs / frameMs)) : 0;
        int outTotalF = Math.Max(outConsF + 4, (int)Math.Ceiling(targetMs / frameMs));
        int outVowelF = outTotalF - outConsF;

        var melFlat = new float[outTotalF * NMels];
        var srcF0Aligned = new float[outTotalF];
        var stretchLog2 = new float[outTotalF];
        var boundaryMask = new float[outTotalF];

        // 1. Stretch consonant segment linearly
        if (outConsF > 0 && consSrcF > 0)
        {
            float sCons = (float)Math.Clamp(Math.Log2((double)outConsF / consSrcF), -2.0, 3.0);
            for (int t = 0; t < outConsF; t++)
            {
                double pos = srcStartF + (outConsF > 1 ? (double)t / (outConsF - 1) * Math.Max(0, consSrcF - 1) : 0.0);
                SampleMelAndF0(fullMel, fullF0, pos, melFlat, t * NMels, out srcF0Aligned[t]);
                stretchLog2[t] = sCons;
            }
            // Mark consonant -> vowel join boundary!
            AddBoundaryPulse(boundaryMask, outConsF, sigma: 2.0);
        }

        // 2. Stretch vowel segment (ping-pong loop default, or linear with 'l' flag)
        float sVowel = (float)Math.Clamp(Math.Log2((double)outVowelF / vowelSrcF), -2.0, 3.0);
        if (flags.LinearStretch || vowelSrcF < 4 || outVowelF <= vowelSrcF)
        {
            for (int k = 0; k < outVowelF; k++)
            {
                int t = outConsF + k;
                double pos = srcConsEndF + (outVowelF > 1 ? (double)k / (outVowelF - 1) * Math.Max(0, vowelSrcF - 1) : 0.0);
                SampleMelAndF0(fullMel, fullF0, pos, melFlat, t * NMels, out srcF0Aligned[t]);
                stretchLog2[t] = sVowel;
            }
        }
        else
        {
            // Ping-pong loop across vowel span, recording exact loop turnaround seams in boundaryMask!
            int cycle = 2 * (vowelSrcF - 1);
            for (int k = 0; k < outVowelF; k++)
            {
                int t = outConsF + k;
                int m = k % cycle;
                int rel = m < vowelSrcF ? m : cycle - m;
                double pos = srcConsEndF + rel;
                SampleMelAndF0(fullMel, fullF0, pos, melFlat, t * NMels, out srcF0Aligned[t]);
                stretchLog2[t] = sVowel;
                if (k > 0 && (m == 0 || m == vowelSrcF - 1))
                {
                    AddBoundaryPulse(boundaryMask, t, sigma: 1.8);
                }
            }
        }

        // 3. Build target F0 contour (base note + Base64 pitchbend + source modulation)
        int baseMidi = UtauParser.ParseToneToMidi(req.PitchName);
        int[] bends = UtauParser.DecodeBase64Int12(req.PitchBendBase64);
        // UTAU pitchbend spacing: 5 ticks at req.Tempo BPM (480 ticks/beat)
        double bendStepMs = (60000.0 / Math.Max(req.Tempo, 10.0)) * (5.0 / 480.0);
        double avgSrcMidi = UtauParser.HzToMidi(avgSrcF0);

        var f0Out = new float[outTotalF];
        var guidanceFlat = new float[outTotalF * GuidanceDim];

        for (int t = 0; t < outTotalF; t++)
        {
            double tMs = t * frameMs;
            double bendCents = 0.0;
            if (bends.Length > 0)
            {
                double bPos = tMs / bendStepMs;
                int b0 = Math.Clamp((int)Math.Floor(bPos), 0, bends.Length - 1);
                int b1 = Math.Clamp(b0 + 1, 0, bends.Length - 1);
                double frac = bPos - Math.Floor(bPos);
                bendCents = bends[b0] * (1.0 - frac) + bends[b1] * frac;
            }
            double srcMidi = UtauParser.HzToMidi(srcF0Aligned[t]);
            double modSemis = (req.Modulation / 100.0) * (srcMidi - avgSrcMidi);
            double targetMidi = baseMidi + bendCents / 100.0 + modSemis;
            f0Out[t] = (float)Math.Clamp(UtauParser.MidiToHz(targetMidi), 45.0, 1400.0);
        }

        // 4. Construct exact 6-channel Renderer Guidance G-Buffer matching guidance.py!
        float gScale = (float)(flags.GuidanceScale / 100.0);
        float breathDelta = (float)((flags.Breathiness - 50.0) / 50.0);
        float tensionDelta = (float)(flags.Tension / 100.0);

        int hiS = (int)(NMels * 0.625);   // 80
        int midS = (int)(NMels * 0.1875); // 24
        int midE = (int)(NMels * 0.50);   // 64
        int loE = midS;                   // 24
        int thS = (int)(NMels * 0.3125);  // 40
        int thE = (int)(NMels * 0.703125);// 90

        for (int t = 0; t < outTotalF; t++)
        {
            int mOff = t * NMels;
            int gOff = t * GuidanceDim;

            // ch 0: delta_log_f0
            float df0 = 0.0f;
            if (t > 0)
            {
                double l1 = Math.Log2(Math.Max(f0Out[t], 1.0f) / 440.0);
                double l0 = Math.Log2(Math.Max(f0Out[t - 1], 1.0f) / 440.0);
                df0 = (float)Math.Clamp((l1 - l0) * 10.0, -3.0, 3.0);
            }

            // ch 1: pitch_shift (target_midi - source_midi) / 12.0
            double shiftSt = UtauParser.HzToMidi(f0Out[t]) - UtauParser.HzToMidi(srcF0Aligned[t]);
            float chShift = (float)Math.Clamp(shiftSt / 12.0, -2.0, 2.0);

            // ch 4 & ch 5: acoustic breathiness & tension cues + UTAU flag deltas
            float hiMean = MeanSlice(melFlat, mOff + hiS, NMels - hiS);
            float midMean = MeanSlice(melFlat, mOff + midS, midE - midS);
            float loMean = MeanSlice(melFlat, mOff, loE);
            float thMean = MeanSlice(melFlat, mOff + thS, thE - thS);

            float chBreath = Math.Clamp(((hiMean - midMean) + 2.5f) / 3.0f + breathDelta, -1.0f, 1.0f);
            float chTension = Math.Clamp(((thMean - loMean) + 1.5f) / 3.0f + tensionDelta, -1.0f, 1.0f);

            guidanceFlat[gOff + 0] = df0 * gScale;
            guidanceFlat[gOff + 1] = chShift * gScale;
            guidanceFlat[gOff + 2] = stretchLog2[t] * gScale;
            guidanceFlat[gOff + 3] = boundaryMask[t] * gScale;
            guidanceFlat[gOff + 4] = chBreath * gScale;
            guidanceFlat[gOff + 5] = chTension * gScale;
        }

        return new RenderPlan
        {
            MelFlat = melFlat,
            F0 = f0Out,
            GuidanceFlat = guidanceFlat,
            NumFrames = outTotalF,
            TargetSamples = Math.Max(HopSize, (int)Math.Round(targetMs * SampleRate / 1000.0)),
        };
    }

    private static void SampleMelAndF0(float[,] fullMel, float[] fullF0, double pos, float[] dstMel, int dstOff, out float f0Val)
    {
        int maxIdx = fullMel.GetLength(0) - 1;
        pos = Math.Clamp(pos, 0.0, maxIdx);
        int i0 = (int)Math.Floor(pos);
        int i1 = Math.Min(i0 + 1, maxIdx);
        float a = (float)(pos - i0);
        float ia = 1.0f - a;
        for (int m = 0; m < NMels; m++)
        {
            dstMel[dstOff + m] = fullMel[i0, m] * ia + fullMel[i1, m] * a;
        }
        int fMax = fullF0.Length - 1;
        f0Val = fullF0[Math.Min(i0, fMax)] * ia + fullF0[Math.Min(i1, fMax)] * a;
    }

    private static float MeanSlice(float[] arr, int start, int count)
    {
        float s = 0.0f;
        for (int i = 0; i < count; i++) s += arr[start + i];
        return s / Math.Max(1, count);
    }
}
