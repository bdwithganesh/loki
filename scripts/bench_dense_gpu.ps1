param(
    [string]$Loki = ".\target\release\loki.exe",
    [string]$ModelsDir = ".\models",
    [string[]]$Models = @(
        "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "Qwen3-0.6B-Q4_K_M.gguf"
    ),
    [ValidateSet("gpu", "cpu")]
    [string[]]$Devices = @("gpu", "cpu"),
    [ValidateSet("f16", "f32", "q8_0")]
    [string]$GpuWeights = "f16",
    [int]$CtxSize = 512,
    [int]$MaxTokens = 64,
    [int]$Runs = 5,
    [int]$WarmupRuns = 1,
    [string]$Prompt = "The capital of France is",
    [string]$PrefillPrompt = "The capital of France is Paris. It is the largest city in France and one of the most visited cities in the world. Paris sits on the Seine river and has many famous museums, parks and historic buildings.",
    [int]$PrefillMaxTokens = 4,
    [int]$PrefillRuns = -1,
    [int]$PrefillWarmupRuns = -1,
    [string]$JsonOut = ""
)

$ErrorActionPreference = "Stop"

if ($PrefillRuns -lt 0) { $PrefillRuns = $Runs }
if ($PrefillWarmupRuns -lt 0) { $PrefillWarmupRuns = $WarmupRuns }

if (-not (Test-Path -LiteralPath $Loki)) {
    throw "loki binary not found: $Loki (build with: cargo build --release -p loki-cli)"
}
if ($Runs -lt 1) { throw "-Runs must be at least 1" }
if ($WarmupRuns -lt 0) { throw "-WarmupRuns must be >= 0" }
if ($PrefillRuns -lt 1) { throw "-PrefillRuns must be at least 1" }
if ($PrefillWarmupRuns -lt 0) { throw "-PrefillWarmupRuns must be >= 0" }

function Get-Median {
    param([double[]]$Values)
    if ($null -eq $Values -or $Values.Count -eq 0) { return 0.0 }
    $sorted = @($Values | Sort-Object)
    $n = $sorted.Count
    if ($n % 2 -eq 1) {
        return [double]$sorted[[int](($n - 1) / 2)]
    }
    return ([double]$sorted[$n / 2 - 1] + [double]$sorted[$n / 2]) / 2.0
}

function Invoke-LokiBench {
    param(
        [string]$ModelPath,
        [string]$Device,
        [string]$PromptText,
        [int]$Tokens,
        [int]$TotalRuns
    )
    $argList = @(
        "bench", $ModelPath,
        "--device", $Device,
        "--ctx-size", "$CtxSize",
        "--max-tokens", "$Tokens",
        "--runs", "$TotalRuns",
        "--prompt", $PromptText,
        "--json"
    )
    if ($Device -eq "gpu" -and $GpuWeights -ne "f16") {
        $argList += @("--gpu-weights", $GpuWeights)
    }
    $stdoutFile = [IO.Path]::GetTempFileName()
    $stderrFile = [IO.Path]::GetTempFileName()
    $oldErrorAction = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Loki @argList 1> $stdoutFile 2> $stderrFile | Out-Null
        $exitCode = $LASTEXITCODE
        $raw = [IO.File]::ReadAllText($stdoutFile)
        $errText = [IO.File]::ReadAllText($stderrFile)
    } finally {
        $ErrorActionPreference = $oldErrorAction
        Remove-Item -LiteralPath $stdoutFile, $stderrFile -ErrorAction SilentlyContinue
    }
    if ($exitCode -ne 0) {
        throw "loki bench exited with code $exitCode for $ModelPath ($Device):`n$errText"
    }
    # The JSON report is the trailing object whose opening brace starts a line;
    # log lines before it may themselves contain braces.
    $jsonMatches = [regex]::Matches($raw, "(?m)^\{")
    if ($jsonMatches.Count -eq 0) {
        throw "loki bench produced no JSON for $ModelPath ($Device):`n$errText"
    }
    $start = $jsonMatches[$jsonMatches.Count - 1].Index
    return ($raw.Substring($start) | ConvertFrom-Json)
}

$results = New-Object System.Collections.ArrayList

foreach ($device in $Devices) {
    foreach ($model in $Models) {
        $modelPath = $model
        if (-not (Test-Path -LiteralPath $modelPath)) {
            $modelPath = Join-Path $ModelsDir $model
        }
        if (-not (Test-Path -LiteralPath $modelPath)) {
            throw "model not found: $model (looked up relative to $ModelsDir)"
        }
        $modelName = [IO.Path]::GetFileNameWithoutExtension($modelPath)

        # Warm decode + short-prompt prefill. Discard the first WarmupRuns runs.
        $decode = Invoke-LokiBench -ModelPath $modelPath -Device $device -PromptText $Prompt -Tokens $MaxTokens -TotalRuns ($Runs + $WarmupRuns)
        $decodeRuns = @($decode.runs | Select-Object -Skip $WarmupRuns)
        if ($decodeRuns.Count -eq 0) { $decodeRuns = @($decode.runs) }
        $decodeTps = @($decodeRuns | ForEach-Object { [double]$_.tokens_per_second })
        $decodePromptMs = @($decodeRuns | ForEach-Object { [double]$_.prompt_ms })
        $promptTokens = [int]$decodeRuns[0].prompt_tokens

        # Longer-prompt prefill measurement with a short decode tail. Use
        # distinct local names: PowerShell variables are case-insensitive, so
        # `$prefillRuns` would alias the typed `[int]$PrefillRuns` parameter.
        $prefill = Invoke-LokiBench -ModelPath $modelPath -Device $device -PromptText $PrefillPrompt -Tokens $PrefillMaxTokens -TotalRuns ($PrefillRuns + $PrefillWarmupRuns)
        $prefillSamples = @($prefill.runs | Select-Object -Skip $PrefillWarmupRuns)
        if ($prefillSamples.Count -eq 0) { $prefillSamples = @($prefill.runs) }
        $prefillMs = @($prefillSamples | ForEach-Object { [double]$_.prompt_ms })
        $prefillTokens = [int]$prefillSamples[0].prompt_tokens

        $decodeMedian = Get-Median $decodeTps
        $prefillMedianMs = Get-Median $prefillMs
        $prefillTps = if ($prefillMedianMs -gt 0) { $prefillTokens / ($prefillMedianMs / 1000.0) } else { 0.0 }
        $shortPrefillMedianMs = Get-Median $decodePromptMs
        $shortPrefillTps = if ($shortPrefillMedianMs -gt 0) { $promptTokens / ($shortPrefillMedianMs / 1000.0) } else { 0.0 }

        $row = [pscustomobject]@{
            Model = $modelName
            Device = $device
            Weights = if ($device -eq "gpu") { $GpuWeights } else { "q4_k_m" }
            PromptTokens = $promptTokens
            DecodeTokens = $MaxTokens
            DecodeTokPerSecMedian = [math]::Round($decodeMedian, 1)
            DecodeTokPerSecMin = [math]::Round(($decodeTps | Measure-Object -Minimum).Minimum, 1)
            DecodeTokPerSecMax = [math]::Round(($decodeTps | Measure-Object -Maximum).Maximum, 1)
            PrefillTokPerSec = [math]::Round($prefillTps, 1)
            PrefillPromptTokens = $prefillTokens
            PrefillMsMedian = [math]::Round($prefillMedianMs, 2)
            ShortPromptMsMedian = [math]::Round($shortPrefillMedianMs, 2)
            ShortPromptTokPerSec = [math]::Round($shortPrefillTps, 1)
            WarmRuns = $decodeRuns.Count
            WarmupRuns = $WarmupRuns
            PrefillWarmRuns = $prefillSamples.Count
            PrefillWarmupRuns = $PrefillWarmupRuns
            RunTokPerSec = @($decodeTps | ForEach-Object { [math]::Round($_, 1) })
        }
        [void]$results.Add($row)
        Write-Output ("{0,-40} {1,-3} {2,-5} decode {3,7:N1} tok/s (min {4,6:N1} max {5,6:N1}) | prefill {6,5} tok in {7,6:N2} ms = {8,7:N1} tok/s | short prompt {9,6:N2} ms ({10,6:N1} tok/s)" -f `
            $modelName, $device, $row.Weights, $row.DecodeTokPerSecMedian, $row.DecodeTokPerSecMin, $row.DecodeTokPerSecMax, `
            $prefillTokens, $prefillMedianMs, $row.PrefillTokPerSec, $shortPrefillMedianMs, $row.ShortPromptTokPerSec)
    }
}

if ($JsonOut) {
    $payload = [ordered]@{
        loki = (Resolve-Path -LiteralPath $Loki).Path
        ctx_size = $CtxSize
        max_tokens = $MaxTokens
        runs = $Runs
        warmup_runs = $WarmupRuns
        gpu_weights = $GpuWeights
        prompt = $Prompt
        prefill_prompt = $PrefillPrompt
        prefill_tokens = $PrefillMaxTokens
        prefill_runs = $PrefillRuns
        prefill_warmup_runs = $PrefillWarmupRuns
        results = $results
    }
    $payload | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $JsonOut -Encoding UTF8
    Write-Output "Wrote $JsonOut"
}
