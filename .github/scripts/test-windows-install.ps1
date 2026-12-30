# Exercise the published installer against this job's local release assets.
$ErrorActionPreference = 'Stop'
$dist = (Resolve-Path dist).Path
$cli = Get-Item "$dist\*-windows-x64-sm*.zip"
$version = $cli.Name.Split('-')[1]
$runtime = Get-ChildItem "$dist\xinfer-cuda-*-windows-x64.zip"
$installer = Get-Content -Raw "$PSScriptRoot\install.ps1"
$installer = $installer.Replace('__VERSION__', $version).Replace(
    'https://github.com/__REPO__/releases/download/v$version', [uri]::new($dist, 'Absolute').AbsoluteUri)
$install = [scriptblock]::Create($installer)
$env:LOCALAPPDATA = Join-Path $env:RUNNER_TEMP 'installer-test'
$env:XINFER_PLATFORM = "sm$env:CUDA_COMPUTE_CAP"
$bin = Join-Path $env:LOCALAPPDATA 'xInfer\bin'
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')

try {
    # No runtime checksum available. An attempted runtime download must fail.
    $cliSum = "$((Get-FileHash $cli.FullName).Hash)  ./$($cli.Name)"
    $cliSum | Set-Content "$dist\SHA256SUMS" -Encoding ascii
    & $install
    if (Get-ChildItem "$bin\*.dll") { throw 'Expected system CUDA libraries' }
    if ($runtime) {
        # Simulate a driver-only installation, then an offline runtime upgrade.
        $env:Path = "$bin;$env:SystemRoot\System32;$env:SystemRoot"
        "$((Get-FileHash $runtime.FullName).Hash)  ./$($runtime.Name)" | Add-Content "$dist\SHA256SUMS" -Encoding ascii
        & $install
        $cliSum | Set-Content "$dist\SHA256SUMS" -Encoding ascii
        & $install
        $manifest = Get-Content -Raw "$bin\cuda-runtime.json" | ConvertFrom-Json
        foreach ($dll in $manifest.dlls.PSObject.Properties) {
            if ((Get-FileHash (Join-Path $bin $dll.Name)).Hash -ne $dll.Value) {
                throw "Incorrect installed CUDA library $($dll.Name)"
            }
        }
    }
    & "$bin\xinfer.exe" --help | Out-Null
    if ($LASTEXITCODE) { throw 'CLI smoke test failed' }
} finally {
    [Environment]::SetEnvironmentVariable('Path', $userPath, 'User')
}
