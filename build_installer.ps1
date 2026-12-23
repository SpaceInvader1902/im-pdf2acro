$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Path $MyInvocation.MyCommand.Path -Parent
$BuildConfigPath = Join-Path $ProjectDir "build_config.json"
if (-not (Test-Path -LiteralPath $BuildConfigPath)) {
    throw "build_config.json nicht gefunden: $BuildConfigPath"
}

$Config = Get-Content -LiteralPath $BuildConfigPath -Raw | ConvertFrom-Json

$PythonExe = Join-Path $ProjectDir $Config.python_exe
$EntryScript = Join-Path $ProjectDir $Config.entry_script
$RuntimeConfig = Join-Path $ProjectDir $Config.runtime_config
$AssetsDir = Join-Path $ProjectDir $Config.assets_dir
$KeywordsDir = Join-Path $ProjectDir $Config.keywords_dir
$IconFile = Join-Path $ProjectDir $Config.icon_file
$DistDir = Join-Path $ProjectDir $Config.dist_dir
$WorkDir = Join-Path $ProjectDir $Config.work_dir
$SpecDir = Join-Path $ProjectDir $Config.spec_dir
$NsisScript = Join-Path $ProjectDir $Config.nsis_script
$AppDistDir = (Join-Path $DistDir $Config.app_name).TrimEnd('\')
$ExeName = "$($Config.app_name).exe"
$InstallerOutFile = Join-Path $DistDir $Config.installer_name

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "venv-Python nicht gefunden: $PythonExe"
}
if (-not (Test-Path -LiteralPath $EntryScript)) {
    throw "Entry-Script nicht gefunden: $EntryScript"
}
if (-not (Test-Path -LiteralPath $RuntimeConfig)) {
    throw "Runtime-Config nicht gefunden: $RuntimeConfig"
}
if (-not (Test-Path -LiteralPath $AssetsDir)) {
    throw "Assets-Ordner nicht gefunden: $AssetsDir"
}
if (-not (Test-Path -LiteralPath $KeywordsDir)) {
    throw "Keywords-Ordner nicht gefunden: $KeywordsDir"
}
if (-not (Test-Path -LiteralPath $IconFile)) {
    throw "Icon-Datei nicht gefunden: $IconFile"
}
if (-not (Test-Path -LiteralPath $NsisScript)) {
    throw "NSIS-Skript nicht gefunden: $NsisScript"
}

$MakensisExe = $null
if ($Config.nsis_exe -and (Test-Path -LiteralPath $Config.nsis_exe)) {
    $MakensisExe = $Config.nsis_exe
} else {
    $Cmd = Get-Command "makensis.exe" -ErrorAction SilentlyContinue
    if ($Cmd) {
        $MakensisExe = $Cmd.Source
    } else {
        $Candidates = @()
        if (${env:ProgramFiles(x86)}) {
            $Candidates += (Join-Path ${env:ProgramFiles(x86)} "NSIS\makensis.exe")
        }
        if ($env:ProgramFiles) {
            $Candidates += (Join-Path $env:ProgramFiles "NSIS\makensis.exe")
        }
        foreach ($Candidate in $Candidates) {
            if (Test-Path -LiteralPath $Candidate) {
                $MakensisExe = $Candidate
                break
            }
        }
    }
}

if (-not $MakensisExe) {
    throw "makensis.exe nicht gefunden. Bitte NSIS installieren: winget install NSIS.NSIS"
}

$SwTotal = [System.Diagnostics.Stopwatch]::StartNew()
$SwPy = [System.Diagnostics.Stopwatch]::StartNew()

Push-Location $ProjectDir
try {
    $PyArgs = @(
        "-m", "PyInstaller",
        "--name", $Config.app_name,
        "--distpath", $DistDir,
        "--workpath", $WorkDir,
        "--specpath", $SpecDir,
        "--icon", $IconFile
    ) + @($Config.pyinstaller_args)
    if ($Config.include_opencv -and $Config.opencv_pyinstaller_args) {
        $PyArgs += @($Config.opencv_pyinstaller_args)
    }
    $PyArgs += @($EntryScript)

    & $PythonExe @PyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller-Build fehlgeschlagen (Exit-Code: $LASTEXITCODE)."
    }
}
finally {
    Pop-Location
}
$SwPy.Stop()

$BuiltExe = Join-Path $AppDistDir $ExeName
if (-not (Test-Path -LiteralPath $BuiltExe)) {
    throw "Gebaute EXE nicht gefunden: $BuiltExe"
}

Copy-Item -LiteralPath $RuntimeConfig -Destination (Join-Path $AppDistDir (Split-Path $RuntimeConfig -Leaf)) -Force

$DistAssetsDir = Join-Path $AppDistDir (Split-Path $AssetsDir -Leaf)
if (Test-Path -LiteralPath $DistAssetsDir) {
    Remove-Item -LiteralPath $DistAssetsDir -Recurse -Force
}
New-Item -ItemType Directory -Path $DistAssetsDir -Force | Out-Null
Copy-Item -Path (Join-Path $AssetsDir "*") -Destination $DistAssetsDir -Recurse -Force

$DistKeywordsDir = Join-Path $AppDistDir (Split-Path $KeywordsDir -Leaf)
if (Test-Path -LiteralPath $DistKeywordsDir) {
    Remove-Item -LiteralPath $DistKeywordsDir -Recurse -Force
}
New-Item -ItemType Directory -Path $DistKeywordsDir -Force | Out-Null
Copy-Item -Path (Join-Path $KeywordsDir "*") -Destination $DistKeywordsDir -Recurse -Force

$TotalBytes = (Get-ChildItem -LiteralPath $AppDistDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
$EstimatedSizeKB = [math]::Ceiling($TotalBytes / 1024)

if (Test-Path -LiteralPath $InstallerOutFile) {
    Remove-Item -LiteralPath $InstallerOutFile -Force
}

$SwNsis = [System.Diagnostics.Stopwatch]::StartNew()
& $MakensisExe `
    "/DAPP_NAME=$($Config.app_name)" `
    "/DDISPLAY_NAME=$($Config.display_name)" `
    "/DAPP_VERSION=$($Config.version)" `
    "/DPUBLISHER=$($Config.publisher)" `
    "/DINSTALL_DIR_NAME=$($Config.install_dir_name)" `
    "/DEXE_NAME=$ExeName" `
    "/DICON_FILE=$IconFile" `
    "/DICON_REL_PATH=$($Config.icon_file)" `
    "/DSOURCE_DIR=$AppDistDir" `
    "/DOUTPUT_FILE=$InstallerOutFile" `
    "/DESTIMATED_SIZE_KB=$EstimatedSizeKB" `
    $NsisScript

if ($LASTEXITCODE -ne 0) {
    throw "NSIS-Build fehlgeschlagen (Exit-Code: $LASTEXITCODE)."
}
$SwNsis.Stop()
$SwTotal.Stop()

$SetupMB = [math]::Round((Get-Item -LiteralPath $InstallerOutFile).Length / 1MB, 2)
Write-Host "[BUILD OK] $InstallerOutFile ($SetupMB MB) | PyInstaller=$($SwPy.Elapsed.TotalSeconds.ToString('F2'))s | NSIS=$($SwNsis.Elapsed.TotalSeconds.ToString('F2'))s | Gesamt=$($SwTotal.Elapsed.TotalSeconds.ToString('F2'))s"
