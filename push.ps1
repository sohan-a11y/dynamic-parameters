# Run this on YOUR Windows computer. It copies the demo to the server and installs it.
#   powershell -ExecutionPolicy Bypass -File push.ps1 -Key C:\path\private.key -Server ubuntu@SERVER_IP -Public
# Leave out -Public to keep it reachable only from the server. Run it again after any change: memories and settings are kept.
param([Parameter(Mandatory)][string]$Key, [Parameter(Mandatory)][string]$Server, [switch]$Public)
if (-not (Test-Path -LiteralPath $Key)) { Write-Host "No key file at: $Key"; exit 1 }
$tgz = Join-Path ([IO.Path]::GetTempPath()) "dynamic-parameters.tgz"
$opt = @("-i", $Key, "-o", "IdentitiesOnly=yes", "-o", "PasswordAuthentication=no", "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=15")
tar -czf $tgz -C $PSScriptRoot --exclude ./venv --exclude ./models --exclude ./data --exclude ./build --exclude ./bin --exclude ./.env --exclude "*.log" .
if ($LASTEXITCODE) { Write-Host "Could not pack the files."; exit 1 }
Write-Host "Copying the demo to $Server"
scp @opt $tgz "${Server}:dynamic-parameters.tgz"
if ($LASTEXITCODE) { Write-Host "Could not reach the server. Check the address, the user name (ubuntu or opc) and the key. If it says the key file is too open, move the key into your own user folder. If you just reinstalled the server, its identity changed: run ssh-keygen -R SERVER_IP once and try again."; exit 1 }
Remove-Item $tgz
$run = "mkdir -p dynamic-parameters && tar -xzf dynamic-parameters.tgz -C dynamic-parameters --no-same-owner && rm dynamic-parameters.tgz && cd dynamic-parameters && bash go.sh"
if ($Public) { $run += " && ./public.sh" }
ssh @opt $Server $run
exit $LASTEXITCODE
