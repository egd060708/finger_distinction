param(
    [string]$OutputRoot = "outputs\deep_experiments",
    [int]$TinyEpochs = 30,
    [int]$ResNet18Epochs = 40,
    [int]$TinyBatchSize = 32,
    [int]$ResNet18BatchSize = 16
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

$LogDir = Join-Path $RepoRoot "outputs\deep_experiments\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$LogFile = Join-Path $LogDir "roi5_$Stamp.combined.log"

"ROI5 experiment started at $(Get-Date -Format o)" | Tee-Object -FilePath $LogFile
"Repository: $RepoRoot" | Tee-Object -FilePath $LogFile -Append

& "D:\Anaconda3\python.exe" -u scripts\run_deep_experiments.py `
    --stages normalized deep_rect deep_soft_mask `
    --backbones tiny resnet18 `
    --skip-normalized-tiny `
    --epochs $TinyEpochs `
    --resnet18-epochs $ResNet18Epochs `
    --tiny-batch-size $TinyBatchSize `
    --resnet18-batch-size $ResNet18BatchSize `
    --output-root $OutputRoot *>> $LogFile

$ExitCode = $LASTEXITCODE
"ROI5 experiment finished at $(Get-Date -Format o) with exit code $ExitCode" | Tee-Object -FilePath $LogFile -Append
exit $ExitCode
