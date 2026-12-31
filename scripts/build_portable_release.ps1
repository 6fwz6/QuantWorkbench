param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^\d+\.\d+\.\d+$')]
    [string]$Version
)

$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$distRoot = Join-Path $repoRoot 'dist'
$tempRoot = Join-Path $env:TEMP ('quantworkbench-portable-' + [guid]::NewGuid().ToString('N'))
$stageRoot = Join-Path $tempRoot "QuantWorkbench-$Version-Windows-x64-portable"
$runtimeRoot = Join-Path $stageRoot 'runtime'
$pythonArchive = Join-Path $tempRoot 'python-3.12.10-embed-amd64.zip'
$pythonUrl = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip'
$pythonSha256 = '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3'
$outputZip = Join-Path $distRoot "QuantWorkbench-$Version-Windows-x64-portable.zip"
$sitePackages = Join-Path $runtimeRoot 'Lib\site-packages'

try {
    & py -3.12 -c "import struct,sys; assert sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8"
    if ($LASTEXITCODE -ne 0) {
        throw 'Building the portable package requires Python 3.12 x64 and the Windows Python Launcher.'
    }

    New-Item -ItemType Directory -Path $tempRoot, $distRoot, $sitePackages -Force | Out-Null

    Write-Host 'Downloading the official Python 3.12.10 embeddable runtime...'
    Invoke-WebRequest -UseBasicParsing -Uri $pythonUrl -OutFile $pythonArchive
    $actualSha256 = (Get-FileHash -LiteralPath $pythonArchive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualSha256 -ne $pythonSha256) {
        throw "Python runtime SHA-256 mismatch: expected $pythonSha256, got $actualSha256"
    }

    Expand-Archive -LiteralPath $pythonArchive -DestinationPath $runtimeRoot
    $pthPath = Join-Path $runtimeRoot 'python312._pth'
    if (-not (Test-Path -LiteralPath $pthPath)) {
        throw 'The downloaded Python runtime did not contain python312._pth.'
    }
    [System.IO.File]::WriteAllText(
        $pthPath,
        "python312.zip`r`n.`r`nLib\site-packages`r`nimport site`r`n",
        [System.Text.Encoding]::ASCII
    )

    $rootFiles = @(
        'app.py',
        'CHANGELOG.md',
        'LICENSE',
        'README.md',
        'SECURITY.md',
        'requirements.txt',
        'requirements-win-py312.lock',
        '启动工作台.bat'
    )
    foreach ($relativePath in $rootFiles) {
        Copy-Item -LiteralPath (Join-Path $repoRoot $relativePath) -Destination $stageRoot
    }
    foreach ($relativePath in @('scripts', 'workbench', '.streamlit')) {
        Copy-Item -LiteralPath (Join-Path $repoRoot $relativePath) -Destination $stageRoot -Recurse
    }

    Write-Host 'Installing hash-locked dependencies into the portable runtime...'
    & py -3.12 -m pip install `
        --disable-pip-version-check `
        --no-warn-script-location `
        --ignore-installed `
        --target $sitePackages `
        --only-binary=:all: `
        --no-binary=jsonpath `
        --require-hashes `
        -r (Join-Path $repoRoot 'requirements-win-py312.lock')
    if ($LASTEXITCODE -ne 0) {
        throw 'Installing the locked dependencies failed.'
    }

    $portablePython = Join-Path $runtimeRoot 'python.exe'
    & $portablePython -c "import struct,sys,streamlit,pandas,numpy,scipy,plotly,duckdb,pyarrow,lightgbm; assert sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8"
    if ($LASTEXITCODE -ne 0) {
        throw 'The portable Python runtime failed its dependency import check.'
    }

    if (Test-Path -LiteralPath $outputZip) {
        Remove-Item -LiteralPath $outputZip -Force
    }
    Compress-Archive `
        -Path (Join-Path $stageRoot '*') `
        -DestinationPath $outputZip `
        -CompressionLevel Optimal `
        -Force

    $archive = Get-Item -LiteralPath $outputZip
    Write-Host ("Portable package created: {0} ({1:N1} MiB)" -f $archive.FullName, ($archive.Length / 1MB))
}
finally {
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force
    }
}
