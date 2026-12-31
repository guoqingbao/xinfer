# Native Windows x64 installer. The release workflow fills in the repository and version.
& {
    $ErrorActionPreference = 'Stop'
    if ($env:OS -ne 'Windows_NT' -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'Run this installer in x64 PowerShell on Windows.'
    }

    $version = '__VERSION__'
    $base = "https://github.com/__REPO__/releases/download/v$version"
    $platform = $env:XINFER_PLATFORM
    if (!$platform) {
        if (!(Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) {
            throw 'Install the NVIDIA driver or set XINFER_PLATFORM explicitly.'
        }
        $cap = & nvidia-smi.exe --id=0 --query-gpu=compute_cap --format=csv,noheader,nounits
        if ($LASTEXITCODE -ne 0 -or "$cap".Trim() -notmatch '^(\d+)\.(\d)$') {
            throw 'Cannot read the compute capability of GPU 0. Check nvidia-smi or set XINFER_PLATFORM.'
        }
        $platform = "sm$($Matches[1])$($Matches[2])"
    }
    if ($platform -notin 'sm75', 'sm86', 'sm89', 'sm120') {
        throw "Unsupported target $platform. Set XINFER_PLATFORM to sm75, sm86, sm89 or sm120."
    }

    $asset = "xinfer-$version-windows-x64-$($platform.ToLowerInvariant()).zip"
    $root = Join-Path $env:LOCALAPPDATA 'xInfer'
    $bin = Join-Path $root 'bin'
    $stage = Join-Path $root ([guid]::NewGuid().ToString())
    $new = Join-Path $stage 'new'
    $old = Join-Path $stage 'old'

    function Install-Archive($name) {
        $pattern = '(?m)^([0-9a-f]{64})  \./' + [regex]::Escape($name) + '\r?$'
        if ($sums -notmatch $pattern) { throw "Missing checksum for $name" }
        $expected = $Matches[1]
        $archive = Join-Path $stage $name
        Write-Host "Downloading $name"
        $curl = Join-Path $env:SystemRoot 'System32\curl.exe'
        if (Test-Path -LiteralPath $curl) {
            & $curl --fail --location --progress-bar --retry 3 --output $archive "$base/$name"
            if ($LASTEXITCODE) { throw "Download failed for $name" }
        } else {
            $ProgressPreference = 'Continue'
            Invoke-WebRequest -UseBasicParsing -Uri "$base/$name" -OutFile $archive
        }
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $expected) {
            throw "SHA256 mismatch for $name"
        }
        Expand-Archive -LiteralPath $archive -DestinationPath $new -Force
    }

    function Test-SystemCuda {
        # --version alone misses libraries loaded dynamically during inference.
        # Probe in a child so DLLs are released before we replace the old install.
        $probe = Start-Job -ArgumentList $new, $bin -ScriptBlock {
            param($dir, $previous)
            $ErrorActionPreference = 'Stop'
            Set-Location -LiteralPath $dir
            [Environment]::CurrentDirectory = $dir
            $env:Path = (($env:Path -split ';') | Where-Object {
                $_.Trim('"').TrimEnd('\') -ne $previous
            }) -join ';'
            Add-Type -Name Loader -Namespace XInfer -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll", CharSet=System.Runtime.InteropServices.CharSet.Unicode)]
public static extern System.IntPtr LoadLibrary(string name);
'@
            $runtime = Get-Content -Raw -LiteralPath 'cuda-runtime.json' | ConvertFrom-Json
            foreach ($dll in $runtime.dlls.PSObject.Properties.Name) {
                if ([XInfer.Loader]::LoadLibrary($dll) -eq [IntPtr]::Zero) { return $false }
            }
            & .\xinfer.exe --version | Out-Null
            return ($LASTEXITCODE -eq 0)
        }
        Receive-Job -Job $probe -Wait -AutoRemoveJob
    }

    function Test-PreviousCuda {
        if (!(Test-Path -LiteralPath (Join-Path $bin 'CUDA-LICENSE.txt') -PathType Leaf)) { return $false }
        foreach ($dll in $runtime.dlls.PSObject.Properties) {
            $file = Join-Path $bin $dll.Name
            if (!(Test-Path -LiteralPath $file -PathType Leaf) -or
                (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $dll.Value) { return $false }
        }
        return $true
    }

    New-Item -ItemType Directory -Path $stage -Force | Out-Null
    $client = New-Object System.Net.WebClient
    try {
        if (Test-Path -LiteralPath $bin) {
            $marker = Join-Path $bin 'build.txt'
            if (!(Test-Path -LiteralPath $marker -PathType Leaf) -or
                (Get-Content -LiteralPath $marker -TotalCount 1) -notlike 'xInfer *') {
                throw "Refusing to replace an unrecognized directory at $bin"
            }
        }
        $sums = $client.DownloadString("$base/SHA256SUMS")
        Install-Archive $asset
        $runtime = Get-Content -Raw -LiteralPath (Join-Path $new 'cuda-runtime.json') | ConvertFrom-Json
        if (Test-SystemCuda) {
            Write-Host 'Using system CUDA libraries.'
        } elseif (Test-PreviousCuda) {
            Write-Host 'Reusing verified CUDA libraries from the previous xInfer installation.'
            foreach ($file in @($runtime.dlls.PSObject.Properties.Name) + 'CUDA-LICENSE.txt') {
                Copy-Item -LiteralPath (Join-Path $bin $file) -Destination $new
            }
        } else {
            Install-Archive $runtime.archive
        }
        & (Join-Path $new 'xinfer.exe') --version
        if ($LASTEXITCODE -ne 0) {
            throw 'Cannot launch xInfer. Check the x64 Visual C++ Redistributable.'
        }
        if (Test-Path -LiteralPath $bin) {
            Move-Item -LiteralPath $bin -Destination $old
        }
        Move-Item -LiteralPath $new -Destination $bin
    } finally {
        $client.Dispose()
        if ((Test-Path -LiteralPath $old) -and !(Test-Path -LiteralPath $bin)) {
            Move-Item -LiteralPath $old -Destination $bin
        }
        Remove-Item -LiteralPath $stage -Recurse -Force
    }

    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if ($bin -notin ($userPath -split ';')) {
        [Environment]::SetEnvironmentVariable('Path', ("$userPath;$bin").TrimStart(';'), 'User')
    }
    if ($bin -notin ($env:Path -split ';')) { $env:Path = "$bin;$env:Path" }
    Write-Host "Installed in $bin. Run xinfer --help to get started."
}
