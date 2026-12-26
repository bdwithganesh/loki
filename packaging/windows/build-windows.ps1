<#
.SYNOPSIS
Builds Loki's Windows packaging artifacts: a portable ZIP plus SHA256 checksum, and
optionally a WiX MSI and an NSIS installer when the corresponding tools are available.

.DESCRIPTION
Compatible with Windows PowerShell 5.1+ and PowerShell 7+.

Steps:
  1. Reads version, license and repository URL from [workspace.package] in Cargo.toml.
  2. Locates target\release\loki.exe (builds it with `cargo build --release -p loki-cli`
     when missing or when -Build is given), or uses -BinaryPath.
  3. Stages loki.exe, loki.ico, README.md, LICENSE and docs\PACKAGING.md under
     target\package-staging\windows\loki-<version>-<triple>\.
  4. Creates dist\loki-<version>-<triple>.zip (forward-slash entries, verified by listing,
     extraction and a loki --version / --help smoke run) and writes
     dist\loki-<version>-<triple>.zip.sha256.
  5. MSI: if WiX v4+ (`wix`) is found on PATH or in standard install locations, builds
     dist\loki-<version>-x64.msi from packaging\windows\loki.wxs and writes its .sha256.
     If WiX is missing, a clear skip message is printed instead (with -Msi it is a warning;
     with -Strict it is an error).
  6. NSIS: if `makensis` (NSIS 3.x) is found, builds dist\loki-<version>-x64-setup.exe from
     packaging\windows\loki.nsi and writes its .sha256. If missing, a clear skip message is
     printed instead (with -Nsis it is a warning; with -Strict it is an error).
  7. Any real build or verification failure terminates the script with exit code 1.

.PARAMETER Version
Artifact version label. Defaults to $env:LOKI_BUILD_VERSION (leading "v" stripped) and then
to the [workspace.package] version in Cargo.toml.

.PARAMETER BinaryPath
Path to an existing release loki.exe. Defaults to target\release\loki.exe (built if missing).

.PARAMETER OutputDir
Directory for finished artifacts. Defaults to dist\ at the repository root (git-ignored).

.PARAMETER TargetTriple
Target triple used in the portable ZIP name (for example x86_64-pc-windows-msvc or
x86_64-pc-windows-gnu). Defaults to $env:LOKI_TARGET_TRIPLE and then to the host triple
reported by rustc -vV (falling back to PROCESSOR_ARCHITECTURE).

.PARAMETER Msi
Explicitly request the WiX MSI. The MSI is built whenever the WiX Toolset v4+ `wix` CLI is
found (with or without this switch); if WiX is unavailable, -Msi turns the clear skip message
into a warning (and -Strict turns it into an error).

.PARAMETER Nsis
Explicitly request the NSIS installer. It is built whenever NSIS 3.x `makensis` is found (with
or without this switch); if NSIS is unavailable, -Nsis turns the clear skip message into a
warning (and -Strict turns it into an error).

.PARAMETER Strict
Treat a missing MSI/NSIS packager as an error instead of a skipped optional artifact.

.PARAMETER Build
Rebuild target\release\loki.exe with cargo even if the binary already exists.

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\build-windows.ps1

.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\build-windows.ps1 -Msi -Nsis -Strict

.NOTES
MSI and NSIS outputs target 64-bit x64 Windows. Neither loki.wxs nor loki.nsi was compiled in
the scaffolding environment (WiX and NSIS were not installed there); see docs/PACKAGING.md.
#>
[CmdletBinding()]
param(
    [string]$Version,
    [string]$BinaryPath,
    [string]$OutputDir,
    [string]$TargetTriple,
    [switch]$Msi,
    [switch]$Nsis,
    [switch]$Strict,
    [switch]$Build
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Find-Tool {
    param([Parameter(Mandatory = $true)][string]$Name)

    $command = Get-Command -Name $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $command) {
        return $command.Source
    }

    $exe = "$Name.exe"
    $candidates = New-Object System.Collections.Generic.List[string]

    if ($Name -eq 'wix') {
        if ($env:USERPROFILE) { $candidates.Add((Join-Path $env:USERPROFILE ".dotnet\tools\$exe")) }
        if ($env:ProgramFiles) { $candidates.Add((Join-Path $env:ProgramFiles "dotnet\tools\$exe")) }
    }
    if ($Name -eq 'makensis') {
        $pf86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
        if ($pf86) { $candidates.Add((Join-Path $pf86 "NSIS\$exe")) }
        if ($env:ProgramFiles) { $candidates.Add((Join-Path $env:ProgramFiles "NSIS\$exe")) }
    }
    if ($Name -eq 'cargo' -or $Name -eq 'rustc') {
        if ($env:CARGO_HOME) { $candidates.Add((Join-Path $env:CARGO_HOME "bin\$exe")) }
        if ($env:USERPROFILE) { $candidates.Add((Join-Path $env:USERPROFILE ".cargo\bin\$exe")) }
        if ($env:ProgramFiles) {
            $rustDirs = @(Get-ChildItem -Path (Join-Path $env:ProgramFiles 'Rust*') -Directory -ErrorAction SilentlyContinue | Sort-Object -Property Name)
            foreach ($dir in $rustDirs) {
                $candidates.Add((Join-Path $dir.FullName "bin\$exe"))
            }
        }
    }

    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return $candidate
        }
    }
    return $null
}

function Get-WorkspaceMetadata {
    param([Parameter(Mandatory = $true)][string]$CargoToml)

    if (-not (Test-Path -LiteralPath $CargoToml -PathType Leaf)) {
        throw "Cargo.toml not found: $CargoToml"
    }
    $metadata = @{}
    $inSection = $false
    foreach ($line in [System.IO.File]::ReadAllLines($CargoToml)) {
        $trimmed = $line.Trim()
        if ($trimmed -match '^\[([^\]]+)\]$') {
            $inSection = ($Matches[1] -eq 'workspace.package')
            continue
        }
        if ($inSection -and $trimmed -match '^([A-Za-z0-9_-]+)\s*=\s*"([^"]*)"') {
            $metadata[$Matches[1]] = $Matches[2]
        }
    }
    foreach ($key in @('version', 'license', 'repository')) {
        if (-not $metadata.ContainsKey($key) -or [string]::IsNullOrWhiteSpace([string]$metadata[$key])) {
            throw "Cargo.toml is missing a [workspace.package] '$key' string"
        }
    }
    return $metadata
}

function Resolve-BuildVersion {
    param(
        [string]$Requested,
        [Parameter(Mandatory = $true)][string]$CargoVersion
    )

    $value = $Requested
    if ([string]::IsNullOrWhiteSpace($value)) { $value = $env:LOKI_BUILD_VERSION }
    if ([string]::IsNullOrWhiteSpace($value)) { $value = $CargoVersion }
    $value = $value.Trim()
    if ($value.StartsWith('v') -or $value.StartsWith('V')) { $value = $value.Substring(1) }
    if ($value -notmatch '^[0-9A-Za-z][0-9A-Za-z.+_-]*$') {
        throw "Invalid version '$value': use only letters, digits, '.', '+', '_' and '-' (no spaces or path separators)."
    }
    return $value
}

function Resolve-TargetTriple {
    param([string]$Explicit)

    $value = $Explicit
    if ([string]::IsNullOrWhiteSpace($value)) { $value = $env:LOKI_TARGET_TRIPLE }
    if ([string]::IsNullOrWhiteSpace($value)) {
        $rustc = Find-Tool -Name 'rustc'
        if ($null -ne $rustc) {
            try {
                $previous = $ErrorActionPreference
                $ErrorActionPreference = 'Continue'
                try {
                    $rustcOutput = & $rustc -vV 2>$null | Out-String
                } finally {
                    $ErrorActionPreference = $previous
                }
                if ($rustcOutput -match '(?m)^host:\s*(\S+)') {
                    $value = $Matches[1]
                }
            } catch {
                $value = $null
            }
        }
    }
    if ([string]::IsNullOrWhiteSpace($value)) {
        $arch = [Environment]::GetEnvironmentVariable('PROCESSOR_ARCHITECTURE')
        if ($arch -eq 'ARM64') { $value = 'aarch64-pc-windows-msvc' } else { $value = 'x86_64-pc-windows-msvc' }
    }
    $value = $value.Trim()
    if ($value -notmatch '^[A-Za-z0-9_.-]+$') {
        throw "Invalid target triple '$value'."
    }
    return $value
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [string[]]$Arguments = @(),
        [Parameter(Mandatory = $true)][string]$What
    )

    # Native tools may write progress to stderr; keep ErrorActionPreference from turning
    # that into a terminating NativeCommandError while the exit code is checked explicitly.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & $Exe @Arguments 2>&1 | Out-String
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($exitCode -ne 0) {
        throw "$What failed (exit code $exitCode).`nCommand: $Exe $($Arguments -join ' ')`n$($output.Trim())"
    }
    return $output
}

function Write-ChecksumFile {
    param([Parameter(Mandatory = $true)][string]$Path)

    $hash = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    $name = [System.IO.Path]::GetFileName($Path)
    $checksumPath = "$Path.sha256"
    $line = "$hash  $name"
    [System.IO.File]::WriteAllText($checksumPath, $line + "`n", (New-Object System.Text.UTF8Encoding($false)))
    if (((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()) -ne $hash) {
        throw "SHA256 mismatch while re-reading ${Path}"
    }
    if ([System.IO.File]::ReadAllText($checksumPath).Trim() -ne $line) {
        throw "Checksum file verification failed: ${checksumPath}"
    }
    return $hash
}

function ConvertTo-FourPartVersion {
    param([Parameter(Mandatory = $true)][string]$InputVersion)

    $parts = @($InputVersion.Split('.'))
    if ($parts.Count -lt 1 -or $parts.Count -gt 4) {
        throw "NSIS VIProductVersion requires 1-4 numeric dot-separated parts (got '$InputVersion')."
    }
    foreach ($part in $parts) {
        if ($part -notmatch '^\d+$') {
            throw "NSIS VIProductVersion requires numeric parts only (got '$InputVersion')."
        }
        if ([int64]$part -gt 65535) {
            throw "NSIS VIProductVersion parts must be 0-65535 (got '$InputVersion')."
        }
    }
    while ($parts.Count -lt 4) { $parts += '0' }
    return ($parts -join '.')
}

function New-ZipFromStaging {
    param(
        [Parameter(Mandatory = $true)][string]$StageDir,
        [Parameter(Mandatory = $true)][string]$TopDirName,
        [Parameter(Mandatory = $true)][string]$ZipPath,
        [Parameter(Mandatory = $true)][string[]]$RelativeEntries
    )

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem

    if (Test-Path -LiteralPath $ZipPath) { Remove-Item -LiteralPath $ZipPath -Force }
    # Build entries explicitly so archive names always use '/' separators on every PowerShell version.
    $archive = [System.IO.Compression.ZipFile]::Open($ZipPath, [System.IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($relative in $RelativeEntries) {
            $sourceFile = Join-Path $StageDir ($relative -replace '/', '\')
            if (-not (Test-Path -LiteralPath $sourceFile -PathType Leaf)) {
                throw "Staging file missing: $sourceFile"
            }
            $entryName = "$TopDirName/$relative"
            [void][System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $archive, $sourceFile, $entryName, [System.IO.Compression.CompressionLevel]::Optimal)
        }
    } finally {
        $archive.Dispose()
    }
}

function Test-PortableZip {
    param(
        [Parameter(Mandatory = $true)][string]$ZipPath,
        [Parameter(Mandatory = $true)][string]$TopDirName,
        [Parameter(Mandatory = $true)][string[]]$RelativeEntries,
        [Parameter(Mandatory = $true)][string]$ExpectedVersion
    )

    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem

    $readArchive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        $actualEntries = @($readArchive.Entries | ForEach-Object { $_.FullName })
    } finally {
        $readArchive.Dispose()
    }

    $expectedEntries = @($RelativeEntries | ForEach-Object { "$TopDirName/$_" })
    foreach ($expected in $expectedEntries) {
        if ($actualEntries -notcontains $expected) {
            throw "ZIP verification failed: missing entry '$expected' (found: $($actualEntries -join ', '))"
        }
    }
    foreach ($actual in $actualEntries) {
        if ($actual -match '\\') {
            throw "ZIP verification failed: entry uses a backslash separator: $actual"
        }
    }
    Write-Host "zip listing OK: $($actualEntries -join ', ')"

    $extractDir = Join-Path ([System.IO.Path]::GetTempPath()) ("loki-zip-smoke-" + [Guid]::NewGuid().ToString('N'))
    try {
        [System.IO.Compression.ZipFile]::ExtractToDirectory($ZipPath, $extractDir)
        $extractedDir = Join-Path $extractDir $TopDirName
        foreach ($relative in $RelativeEntries) {
            $extractedFile = Join-Path $extractedDir ($relative -replace '/', '\')
            if (-not (Test-Path -LiteralPath $extractedFile -PathType Leaf)) {
                throw "ZIP extraction verification failed: missing $relative after extraction"
            }
        }
        $extractedExe = Join-Path $extractedDir 'loki.exe'
        $versionOutput = (Invoke-Checked -Exe $extractedExe -Arguments @('--version') -What 'ZIP smoke: loki --version').Trim()
        if ($versionOutput -notmatch [regex]::Escape($ExpectedVersion)) {
            throw "ZIP smoke: 'loki --version' printed '$versionOutput', expected it to contain '$ExpectedVersion'"
        }
        $helpOutput = Invoke-Checked -Exe $extractedExe -Arguments @('--help') -What 'ZIP smoke: loki --help'
        if ($helpOutput -notmatch '(?m)^Usage:') {
            throw "ZIP smoke: 'loki --help' output did not contain a Usage line"
        }
        Write-Host "smoke OK: $versionOutput"
        Write-Host "smoke OK: loki --help ($(@($helpOutput -split "`n").Count) lines)"
    } finally {
        if (Test-Path -LiteralPath $extractDir) {
            Remove-Item -LiteralPath $extractDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

try {
    $repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
    $metadata = Get-WorkspaceMetadata -CargoToml (Join-Path $repoRoot 'Cargo.toml')
    $Version = Resolve-BuildVersion -Requested $Version -CargoVersion ([string]$metadata['version'])
    $projectUrl = [string]$metadata['repository']
    $license = [string]$metadata['license']
    $manufacturer = 'Loki Contributors'

    $outputRoot = $OutputDir
    if ([string]::IsNullOrWhiteSpace($outputRoot)) { $outputRoot = Join-Path $repoRoot 'dist' }
    if (-not (Test-Path -LiteralPath $outputRoot -PathType Container)) {
        New-Item -ItemType Directory -Force -Path $outputRoot | Out-Null
    }
    $outputRoot = (Resolve-Path -LiteralPath $outputRoot).Path

    $binary = $BinaryPath
    if ([string]::IsNullOrWhiteSpace($binary)) {
        $defaultBinary = Join-Path $repoRoot 'target\release\loki.exe'
        if ($Build -or -not (Test-Path -LiteralPath $defaultBinary -PathType Leaf)) {
            $cargo = Find-Tool -Name 'cargo'
            if ($null -eq $cargo) {
                throw "Release binary '$defaultBinary' not found and cargo was not found. Build it with 'cargo build --release -p loki-cli' or pass -BinaryPath."
            }
            Write-Host "[build] $cargo build --release -p loki-cli"
            Push-Location -LiteralPath $repoRoot
            try {
                $previous = $ErrorActionPreference
                $ErrorActionPreference = 'Continue'
                try {
                    & $cargo build --release -p loki-cli
                    $buildExit = $LASTEXITCODE
                } finally {
                    $ErrorActionPreference = $previous
                }
                if ($buildExit -ne 0) {
                    throw "cargo build --release -p loki-cli failed (exit code $buildExit)"
                }
            } finally {
                Pop-Location
            }
        }
        $binary = $defaultBinary
    }
    if (-not (Test-Path -LiteralPath $binary -PathType Leaf)) {
        throw "Loki release binary not found: '$binary'. Build it with 'cargo build --release -p loki-cli' or pass -BinaryPath."
    }
    $binary = (Resolve-Path -LiteralPath $binary).Path

    $triple = Resolve-TargetTriple -Explicit $TargetTriple
    $topDirName = "loki-${Version}-${triple}"
    $stagingRoot = Join-Path $repoRoot 'target\package-staging\windows'
    $stageDir = Join-Path $stagingRoot $topDirName
    if (Test-Path -LiteralPath $stageDir) {
        Remove-Item -LiteralPath $stageDir -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $stageDir 'docs') | Out-Null

    $docSources = @(
        @{ Source = (Join-Path $repoRoot 'README.md'); Destination = (Join-Path $stageDir 'README.md') },
        @{ Source = (Join-Path $repoRoot 'LICENSE'); Destination = (Join-Path $stageDir 'LICENSE') },
        @{ Source = (Join-Path $repoRoot 'docs\PACKAGING.md'); Destination = (Join-Path $stageDir 'docs\PACKAGING.md') }
    )
    foreach ($doc in $docSources) {
        if (-not (Test-Path -LiteralPath $doc.Source -PathType Leaf)) {
            throw "Required documentation file not found: $($doc.Source)"
        }
        Copy-Item -LiteralPath $doc.Source -Destination $doc.Destination -Force
    }
    Copy-Item -LiteralPath $binary -Destination (Join-Path $stageDir 'loki.exe') -Force
    $iconSource = Join-Path $repoRoot 'assets\loki.ico'
    if (-not (Test-Path -LiteralPath $iconSource -PathType Leaf)) {
        throw "Icon asset not found: $iconSource"
    }
    Copy-Item -LiteralPath $iconSource -Destination (Join-Path $stageDir 'loki.ico') -Force

    Write-Host "Loki ${Version} ($license) - $projectUrl"
    Write-Host "binary:  $binary"
    Write-Host "staging: $stageDir"

    $artifacts = New-Object System.Collections.Generic.List[object]

    # --- Portable ZIP ---------------------------------------------------------
    $relativeEntries = @('loki.exe', 'loki.ico', 'README.md', 'LICENSE', 'docs/PACKAGING.md')
    $zipName = "loki-${Version}-${triple}.zip"
    $zipPath = Join-Path $outputRoot $zipName
    New-ZipFromStaging -StageDir $stageDir -TopDirName $topDirName -ZipPath $zipPath -RelativeEntries $relativeEntries
    Test-PortableZip -ZipPath $zipPath -TopDirName $topDirName -RelativeEntries $relativeEntries -ExpectedVersion $Version
    $zipHash = Write-ChecksumFile -Path $zipPath
    $artifacts.Add([pscustomobject]@{ Kind = 'portable-zip'; Path = $zipPath; Sha256 = $zipHash })

    # --- Optional MSI (WiX v4+) -----------------------------------------------
    $wix = Find-Tool -Name 'wix'
    if ($null -eq $wix) {
        $skipMessage = "MSI skipped: WiX CLI 'wix' (WiX Toolset v4+) was not found on PATH or in standard install locations. Install it with 'dotnet tool install -g wix' and re-run, or pass -Msi once available."
        if ($Strict) { throw $skipMessage }
        if ($Msi) { Write-Warning $skipMessage } else { Write-Host "[skip] $skipMessage" }
    } elseif ($triple -notmatch '^x86_64-') {
        throw "MSI (loki.wxs) targets 64-bit x64 Windows only, but the target triple is '${triple}'."
    } elseif ($Version -notmatch '^\d+(\.\d+){1,2}$') {
        throw "MSI build requires a numeric Major.Minor[.Build] version, but the version is '${Version}'."
    } else {
        $msiName = "loki-${Version}-x64.msi"
        $msiPath = Join-Path $outputRoot $msiName
        if (Test-Path -LiteralPath $msiPath) { Remove-Item -LiteralPath $msiPath -Force }
        $wixArgs = @(
            'build',
            '-arch', 'x64',
            '-d', "Version=${Version}",
            '-d', "StagingDir=${stageDir}",
            '-d', "ProjectUrl=${projectUrl}",
            '-d', "Manufacturer=${manufacturer}",
            '-o', $msiPath,
            (Join-Path $PSScriptRoot 'loki.wxs')
        )
        Write-Host "[msi] $wix build -> $msiName"
        $wixOutput = Invoke-Checked -Exe $wix -Arguments $wixArgs -What 'WiX MSI build'
        if ($wixOutput.Trim()) { Write-Host $wixOutput.Trim() }
        if (-not (Test-Path -LiteralPath $msiPath -PathType Leaf)) {
            throw "WiX finished without error but did not create '$msiPath'."
        }
        $msiHash = Write-ChecksumFile -Path $msiPath
        $artifacts.Add([pscustomobject]@{ Kind = 'msi'; Path = $msiPath; Sha256 = $msiHash })
    }

    # --- Optional NSIS installer ----------------------------------------------
    $makensis = Find-Tool -Name 'makensis'
    if ($null -eq $makensis) {
        $skipMessage = "NSIS installer skipped: 'makensis' (NSIS 3.x) was not found on PATH or in standard install locations. Install NSIS (for example 'choco install nsis -y') and re-run, or pass -Nsis once available."
        if ($Strict) { throw $skipMessage }
        if ($Nsis) { Write-Warning $skipMessage } else { Write-Host "[skip] $skipMessage" }
    } elseif ($triple -notmatch '^x86_64-') {
        throw "NSIS installer (loki.nsi) targets 64-bit x64 Windows only, but the target triple is '${triple}'."
    } else {
        $version4 = ConvertTo-FourPartVersion -InputVersion $Version
        $nsisName = "loki-${Version}-x64-setup.exe"
        $nsisPath = Join-Path $outputRoot $nsisName
        if (Test-Path -LiteralPath $nsisPath) { Remove-Item -LiteralPath $nsisPath -Force }
        $totalBytes = (Get-ChildItem -LiteralPath $stageDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
        $estimatedKb = [int][Math]::Ceiling([double]$totalBytes / 1024.0)
        $nsisArgs = @(
            '/V2',
            "/DVERSION=${Version}",
            "/DVERSION4=${version4}",
            "/DSTAGING_DIR=${stageDir}",
            "/DOUTFILE=${nsisPath}",
            "/DPROJECT_URL=${projectUrl}",
            "/DMANUFACTURER=${manufacturer}",
            "/DESTIMATED_SIZE_KB=${estimatedKb}",
            (Join-Path $PSScriptRoot 'loki.nsi')
        )
        Write-Host "[nsis] $makensis -> $nsisName"
        $nsisOutput = Invoke-Checked -Exe $makensis -Arguments $nsisArgs -What 'NSIS installer build'
        if ($nsisOutput.Trim()) { Write-Host $nsisOutput.Trim() }
        if (-not (Test-Path -LiteralPath $nsisPath -PathType Leaf)) {
            throw "makensis finished without error but did not create '$nsisPath'."
        }
        $nsisHash = Write-ChecksumFile -Path $nsisPath
        $artifacts.Add([pscustomobject]@{ Kind = 'nsis'; Path = $nsisPath; Sha256 = $nsisHash })
    }

    Write-Host ''
    Write-Host "Artifacts in ${outputRoot}:"
    foreach ($artifact in $artifacts) {
        $item = Get-Item -LiteralPath $artifact.Path
        Write-Host ("  {0}  ({1} bytes, sha256 {2})" -f $item.Name, $item.Length, $artifact.Sha256)
    }
    exit 0
} catch {
    [Console]::Error.WriteLine("ERROR: " + $_.Exception.Message)
    exit 1
}
