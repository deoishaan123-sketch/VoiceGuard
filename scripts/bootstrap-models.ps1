[CmdletBinding()]
param(
    [string]$AasistRevision = "main",
    [string]$SileroRevision = "v5.1",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$modelRoot = Join-Path $projectRoot "models"
$sourceDir = Join-Path $modelRoot "aasist-source"
$weightDir = Join-Path $modelRoot "weights"
$manifestPath = Join-Path $modelRoot "MODEL_MANIFEST.json"

function Require-Command([string]$Name) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "'$Name' is required but was not found on PATH."
    }
}

function Resolve-GitRevision([string]$Repository, [string]$Revision) {
    $result = & git ls-remote $Repository $Revision "refs/heads/$Revision" "refs/tags/$Revision" 2>$null
    if (-not $result) { throw "Unable to resolve '$Revision' from $Repository." }
    return ($result | Select-Object -First 1).Split("`t")[0]
}

Require-Command git
New-Item -ItemType Directory -Force -Path $weightDir | Out-Null

if ((Test-Path -LiteralPath $sourceDir) -and $Force) {
    Remove-Item -LiteralPath $sourceDir -Recurse -Force
}
if (-not (Test-Path -LiteralPath $sourceDir)) {
    & git clone --filter=blob:none https://github.com/clovaai/aasist.git $sourceDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to clone the official AASIST repository." }
}
Push-Location $sourceDir
try {
    & git fetch --tags --force origin
    & git checkout --detach $AasistRevision
    if ($LASTEXITCODE -ne 0) { throw "Unable to checkout AASIST revision '$AasistRevision'." }
    $aasistCommit = (& git rev-parse HEAD).Trim()
} finally {
    Pop-Location
}

$sileroCommit = Resolve-GitRevision "https://github.com/snakers4/silero-vad.git" $SileroRevision
$weightPath = Join-Path $weightDir "AASIST-L.pth"
$vadPath = Join-Path $weightDir "silero_vad.jit"
if ((Test-Path -LiteralPath $weightPath) -and -not $Force) { throw "AASIST-L weights already exist. Re-run with -Force to replace them." }
if ((Test-Path -LiteralPath $vadPath) -and -not $Force) { throw "Silero VAD artifact already exists. Re-run with -Force to replace it." }

$aasistWeightUrl = "https://raw.githubusercontent.com/clovaai/aasist/$aasistCommit/models/weights/AASIST-L.pth"
$sileroWeightUrl = "https://raw.githubusercontent.com/snakers4/silero-vad/$sileroCommit/src/silero_vad/data/silero_vad.jit"
Write-Host "Downloading AASIST-L from the checked-out official commit..."
Invoke-WebRequest -Uri $aasistWeightUrl -OutFile $weightPath
Write-Host "Downloading Silero VAD JIT from the resolved official commit..."
Invoke-WebRequest -Uri $sileroWeightUrl -OutFile $vadPath

$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
$manifest.verification_state = "LOCAL_ARTIFACTS_VERIFIED"
$manifest.last_verified_at = (Get-Date).ToUniversalTime().ToString("o")
foreach ($artifact in $manifest.artifacts) {
    switch ($artifact.id) {
        "aasist_source" { $artifact.git_commit = $aasistCommit }
        "aasist_l_checkpoint" { $artifact.sha256 = (Get-FileHash -LiteralPath $weightPath -Algorithm SHA256).Hash.ToLowerInvariant() }
        "silero_vad_jit" {
            $artifact.sha256 = (Get-FileHash -LiteralPath $vadPath -Algorithm SHA256).Hash.ToLowerInvariant()
            $artifact | Add-Member -NotePropertyName source_commit -NotePropertyValue $sileroCommit -Force
        }
    }
}
$manifest.models.aasist_l.version = "clovaai/aasist@$aasistCommit"
$manifest.models.silero_vad.version = "snakers4/silero-vad@$sileroCommit"
$manifest | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $manifestPath -Encoding utf8

Write-Host "Model artifacts are locally checksum-recorded in models/MODEL_MANIFEST.json. Review and commit that manifest before reporting detector output."
