# ==============================================================================
# install.ps1 -- Rheumatology Terminology Search
# Windows PowerShell installation script
#
# Usage:
#   Right-click install.ps1 -> "Run with PowerShell"
#   -- OR --
#   Open PowerShell in this folder and run:
#       .\install.ps1              # zero-dependency (core search only)
#       .\install.ps1 -Embeddings  # include SapBERT / BiomedBERT support
#       .\install.ps1 -GPU         # include GPU (CUDA 12.1) support
#       .\install.ps1 -NoVenv      # skip venv, install globally
# ==============================================================================

param(
    [switch]$Embeddings,
    [switch]$GPU,
    [switch]$NoVenv,
    [string]$HFToken = ""      # optional: HuggingFace token for faster downloads
)

$ErrorActionPreference = "Stop"

# -- Colours -------------------------------------------------------------------
function Write-Header { param($msg)
    Write-Host ""
    Write-Host ("=" * 65) -ForegroundColor Cyan
    Write-Host "  $msg" -ForegroundColor Cyan
    Write-Host ("=" * 65) -ForegroundColor Cyan
}
function Write-Step { param($msg) Write-Host "`n  >> $msg" -ForegroundColor Yellow }
function Write-Ok   { param($msg) Write-Host "  [OK]   $msg" -ForegroundColor Green }
function Write-Warn { param($msg) Write-Host "  [WARN] $msg" -ForegroundColor Magenta }
function Write-Fail { param($msg) Write-Host "  [FAIL] $msg" -ForegroundColor Red }
function Write-Info { param($msg) Write-Host "         $msg" -ForegroundColor Gray }

# -- Script location -----------------------------------------------------------
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Header "Rheumatology Terminology Search -- Installer"
Write-Info "Folder     : $ScriptDir"
Write-Info "Embeddings : $Embeddings"
Write-Info "GPU (CUDA) : $GPU"
Write-Info "No venv    : $NoVenv"
Write-Info "HF Token   : $(if ($HFToken) { '(provided)' } else { '(not set)' })"


# ==============================================================================
# 1. Check Python
# ==============================================================================
Write-Step "Checking Python 3.10+ ..."

$PythonCmd = $null
foreach ($cmd in @("python", "python3", "py")) {
    try {
        $ver = & $cmd --version 2>&1
        if ($ver -match "Python (\d+)\.(\d+)") {
            $major = [int]$Matches[1]
            $minor = [int]$Matches[2]
            if ($major -ge 3 -and $minor -ge 10) {
                $PythonCmd = $cmd
                Write-Ok "$cmd -- $ver"
                break
            } else {
                Write-Warn "$cmd -- $ver  (need 3.10+, skipping)"
            }
        }
    } catch { }
}

if (-not $PythonCmd) {
    Write-Fail "Python 3.10+ not found on PATH."
    Write-Info ""
    Write-Info "Download from: https://www.python.org/downloads/"
    Write-Info "Tick 'Add Python to PATH' during install."
    Write-Info ""
    Read-Host "Press Enter to exit"
    exit 1
}


# ==============================================================================
# 2. Virtual environment
# ==============================================================================
$VenvDir = Join-Path $ScriptDir ".venv"
$VenvPy  = Join-Path $VenvDir "Scripts\python.exe"

if ($NoVenv) {
    Write-Step "Skipping virtual environment (-NoVenv)"
    $ActivePy = $PythonCmd
} else {
    Write-Step "Setting up virtual environment at .venv ..."

    if (Test-Path $VenvDir) {
        Write-Ok ".venv already exists -- reusing"
    } else {
        & $PythonCmd -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) {
            Write-Fail "Failed to create virtual environment."
            Read-Host "Press Enter to exit"
            exit 1
        }
        Write-Ok ".venv created"
    }

    if (-not (Test-Path $VenvPy)) {
        Write-Fail ".venv\Scripts\python.exe not found."
        Read-Host "Press Enter to exit"
        exit 1
    }

    $ActivePy = $VenvPy
}


# ==============================================================================
# 3. Upgrade pip
# ==============================================================================
Write-Step "Upgrading pip ..."
& $ActivePy -m pip install --upgrade pip --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Warn "pip upgrade failed -- continuing anyway"
} else {
    Write-Ok "pip up to date"
}


# ==============================================================================
# 4. Verify stdlib (no installs needed for core search)
# ==============================================================================
Write-Step "Verifying built-in dependencies ..."

$check = & $ActivePy -c "import sqlite3, csv, re, json, argparse; print('OK')" 2>&1
if ($check -eq "OK") {
    Write-Ok "sqlite3, csv, re, json, argparse -- all built-in"
} else {
    Write-Fail "Unexpected stdlib error: $check"
    Read-Host "Press Enter to exit"
    exit 1
}


# ==============================================================================
# 5. HuggingFace token (removes rate-limit warning, enables gated models)
# ==============================================================================
Write-Step "Checking HuggingFace token ..."

# Priority: -HFToken flag > HF_TOKEN env var > stored in HF CLI cache
$resolvedToken = $null

if ($HFToken) {
    $resolvedToken = $HFToken
    Write-Ok "HF token provided via -HFToken flag"
} elseif ($env:HF_TOKEN) {
    $resolvedToken = $env:HF_TOKEN
    Write-Ok "HF token found in HF_TOKEN environment variable"
} elseif ($env:HUGGING_FACE_HUB_TOKEN) {
    $resolvedToken = $env:HUGGING_FACE_HUB_TOKEN
    Write-Ok "HF token found in HUGGING_FACE_HUB_TOKEN environment variable"
} else {
    # Check huggingface-cli token cache (~/.cache/huggingface/token)
    $hfCache = Join-Path $env:USERPROFILE ".cache\huggingface\token"
    if (Test-Path $hfCache) {
        $resolvedToken = (Get-Content $hfCache -Raw).Trim()
        Write-Ok "HF token found in cache: $hfCache"
    }
}

if ($resolvedToken) {
    # Set for this session
    $env:HF_TOKEN = $resolvedToken

    # Persist to user environment (survives reboot)
    [System.Environment]::SetEnvironmentVariable("HF_TOKEN", $resolvedToken, "User")
    Write-Ok "HF_TOKEN set as permanent user environment variable"

    # Also save to HF cache file so huggingface-cli recognises it
    $hfCacheDir = Join-Path $env:USERPROFILE ".cache\huggingface"
    if (-not (Test-Path $hfCacheDir)) { New-Item -ItemType Directory -Path $hfCacheDir | Out-Null }
    $resolvedToken | Out-File -FilePath (Join-Path $hfCacheDir "token") -Encoding ascii -NoNewline
    Write-Ok "Token saved to $hfCacheDir\token"
} else {
    Write-Warn "No HuggingFace token found."
    Write-Info ""
    Write-Info "  Models will still download but at a lower rate limit."
    Write-Info "  To get a free token:"
    Write-Info "    1. Sign up at https://huggingface.co/join"
    Write-Info "    2. Go to https://huggingface.co/settings/tokens"
    Write-Info "    3. Create a token (Read access is enough)"
    Write-Info "    4. Re-run installer:"
    Write-Info "       .\install.ps1 -Embeddings -HFToken hf_xxxxxxxxxxxxxxxxxxxx"
    Write-Info ""
}


# ==============================================================================
# 6. Optional: embedding dependencies
# ==============================================================================
if ($Embeddings -or $GPU) {
    Write-Step "Installing torch + transformers ..."
    Write-Info "Downloading ~2.5 GB. This may take several minutes."

    if ($GPU) {
        Write-Info "Using CUDA 12.1 wheels (requires NVIDIA GPU)"
        & $ActivePy -m pip install torch torchvision `
            --index-url https://download.pytorch.org/whl/cu121 --quiet
    } else {
        Write-Info "Using CPU-only torch"
        & $ActivePy -m pip install torch --quiet
    }

    if ($LASTEXITCODE -ne 0) {
        Write-Fail "torch install failed."
        Read-Host "Press Enter to exit"
        exit 1
    }
    Write-Ok "torch installed"

    & $ActivePy -m pip install transformers --quiet
    if ($LASTEXITCODE -ne 0) {
        Write-Fail "transformers install failed."
        Read-Host "Press Enter to exit"
        exit 1
    }
    Write-Ok "transformers installed"

    $embedVer = & $ActivePy -c "import torch, transformers; print('torch ' + torch.__version__ + ', transformers ' + transformers.__version__)" 2>&1
    Write-Ok "Embedding stack ready -- $embedVer"
}


# ==============================================================================
# 7. Smoke test
# ==============================================================================
Write-Step "Running smoke test ..."

$smokeOut = & $ActivePy "$ScriptDir\search.py" --stats 2>&1
if ($smokeOut -match "Concepts") {
    Write-Ok "search.py passed"
    $smokeOut | Where-Object { $_ -match "Concepts|Surface|synonym|abbr" } | ForEach-Object {
        Write-Info $_
    }
} else {
    Write-Fail "Smoke test failed:"
    Write-Info $smokeOut
    Read-Host "Press Enter to exit"
    exit 1
}


# ==============================================================================
# 8. Generate run.ps1
# ==============================================================================
Write-Step "Creating run.ps1 ..."

$runContent = @'
# run.ps1 -- launch Rheumatology Search
# Usage:
#   .\run.ps1                     # interactive shell
#   .\run.ps1 "bamboo spine"      # single lookup
#   .\run.ps1 --demo              # full demo
#   .\run.ps1 --list              # all 30 concepts
#   .\run.ps1 --fuzzy spondy      # prefix search
#   .\run.ps1 --stats             # DB statistics
#   .\run.ps1 --embed sapbert "OA"  # semantic search (needs -Embeddings)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy    = Join-Path $ScriptDir ".venv\Scripts\python.exe"
$Python    = if (Test-Path $VenvPy) { $VenvPy } else { "python" }

& $Python "$ScriptDir\search.py" @args
'@

$runContent | Out-File -FilePath (Join-Path $ScriptDir "run.ps1") -Encoding UTF8
Write-Ok "run.ps1 created"


# ==============================================================================
# 9. Generate expand.ps1
# ==============================================================================
Write-Step "Creating expand.ps1 ..."

$expandContent = @'
# expand.ps1 -- expand a keyword CSV file
# Usage:
#   .\expand.ps1 my_keywords.csv
#   .\expand.ps1 my_keywords.csv --format flat
#   .\expand.ps1 my_keywords.csv --format wide --out results.csv
#   .\expand.ps1 my_keywords.csv --unknown drop
#   .\expand.ps1 sample_keywords.csv --demo

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy    = Join-Path $ScriptDir ".venv\Scripts\python.exe"
$Python    = if (Test-Path $VenvPy) { $VenvPy } else { "python" }

if ($args.Count -eq 0) {
    Write-Host "Usage: .\expand.ps1 <input.csv> [--format long|wide|flat] [--out output.csv]" -ForegroundColor Yellow
    Write-Host "       .\expand.ps1 sample_keywords.csv --demo" -ForegroundColor Yellow
} else {
    & $Python "$ScriptDir\expand_keywords.py" @args
}
'@

$expandContent | Out-File -FilePath (Join-Path $ScriptDir "expand.ps1") -Encoding UTF8
Write-Ok "expand.ps1 created"


# ==============================================================================
# Done
# ==============================================================================
Write-Host ""
Write-Host ("=" * 65) -ForegroundColor Green
Write-Host "  Installation complete!" -ForegroundColor Green
Write-Host ("=" * 65) -ForegroundColor Green
Write-Host ""
Write-Host "  Quick start:" -ForegroundColor White
Write-Host "    .\run.ps1                          # interactive shell" -ForegroundColor Gray
Write-Host "    .\run.ps1 `"bamboo spine`"           # single lookup" -ForegroundColor Gray
Write-Host "    .\run.ps1 --demo                   # full demo" -ForegroundColor Gray
Write-Host "    .\run.ps1 --list                   # all 30 concepts" -ForegroundColor Gray
Write-Host "    .\run.ps1 --fuzzy spondy            # prefix search" -ForegroundColor Gray
Write-Host ""
Write-Host "  CSV expansion:" -ForegroundColor White
Write-Host "    .\expand.ps1 sample_keywords.csv --demo" -ForegroundColor Gray
Write-Host "    .\expand.ps1 my_terms.csv --format flat" -ForegroundColor Gray
Write-Host ""

if ($Embeddings -or $GPU) {
    Write-Host "  Semantic search:" -ForegroundColor White
    Write-Host "    .\run.ps1 --embed sapbert `"bamboo spine`"" -ForegroundColor Gray
    Write-Host "    Note: SapBERT model (~440 MB) downloads on first use." -ForegroundColor DarkGray
    Write-Host ""
}

Write-Host "  Files in this folder:" -ForegroundColor White
Write-Host "    search.py           core synonym DB + interactive search" -ForegroundColor Gray
Write-Host "    expand_keywords.py  CSV keyword expansion script" -ForegroundColor Gray
Write-Host "    run.ps1             launcher for search.py" -ForegroundColor Gray
Write-Host "    expand.ps1          launcher for expand_keywords.py" -ForegroundColor Gray
Write-Host "    INSTALL.md          full documentation" -ForegroundColor Gray
Write-Host "    sample_keywords.csv 20 sample keywords" -ForegroundColor Gray
Write-Host ""

Read-Host "Press Enter to close"
