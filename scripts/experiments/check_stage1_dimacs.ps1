param(
    [Parameter(Mandatory)] [string] $Jdk,
    [string] $Checker = 'tools/SolutionChecker_E-VRP',
    [string] $Solution = 'results/v2/stage1/correctness/fresh_export/tc0c10s2cf1.xml',
    [string] $Output = 'results/v2/replay_stage1/dimacs_checker'
)

$ErrorActionPreference = 'Stop'
$jdkPath = (Resolve-Path -LiteralPath $Jdk).Path
$checkerPath = (Resolve-Path -LiteralPath $Checker).Path
$solutionPath = (Resolve-Path -LiteralPath $Solution).Path
$instanceId = [IO.Path]::GetFileNameWithoutExtension($solutionPath)
$instancePath = (Resolve-Path -LiteralPath "dataset/montoya-et-al-2017/$instanceId.xml").Path
$outputPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
$scratch = Join-Path (Get-Location).Path ('.stage1-scratch/dimacs-' + [Guid]::NewGuid().ToString('N'))
$jar = Join-Path $checkerPath 'lib/jdom-2.0.6.1.jar'
$sources = @(Get-ChildItem -LiteralPath (Join-Path $checkerPath 'src') -Recurse -File -Filter '*.java' |
    ForEach-Object FullName)
foreach ($directory in @('classes', 'config', 'instances', 'solutions', 'results')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $scratch $directory) | Out-Null
}
Copy-Item -LiteralPath (Join-Path $checkerPath 'config/parametersGlobal.xml') -Destination (Join-Path $scratch 'config')
Copy-Item -LiteralPath $instancePath -Destination (Join-Path $scratch 'instances')
Copy-Item -LiteralPath $solutionPath -Destination (Join-Path $scratch 'solutions')
New-Item -ItemType Directory -Path $outputPath | Out-Null

$oldPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    & (Join-Path $jdkPath 'bin/javac.exe') -encoding UTF-8 -classpath $jar -d (Join-Path $scratch 'classes') @sources 2>&1 |
        ForEach-Object { $_.ToString().Replace($checkerPath, '<checker>') } |
        Set-Content -LiteralPath (Join-Path $outputPath 'compile.log') -Encoding utf8
    if ($LASTEXITCODE -ne 0) { throw 'DIMACS checker compilation failed' }
    Push-Location -LiteralPath $scratch
    try {
        & (Join-Path $jdkPath 'bin/java.exe') -cp ("classes" + [IO.Path]::PathSeparator + $jar) massiveChecking.Main_Checker 2>&1 |
            ForEach-Object { $_.ToString().Replace($scratch, '<scratch>') } |
            Set-Content -LiteralPath (Join-Path $outputPath 'checker.log') -Encoding utf8
        if ($LASTEXITCODE -ne 0) { throw 'DIMACS checker execution failed' }
    } finally { Pop-Location }
} finally { $ErrorActionPreference = $oldPreference }

$reports = @(Get-ChildItem -LiteralPath (Join-Path $scratch 'results') -File)
if ($reports.Count -eq 0) { throw 'DIMACS checker produced no reports' }
foreach ($report in $reports) {
    Copy-Item -LiteralPath $report.FullName -Destination $outputPath
}
$reports | Select-Object Name, Length
