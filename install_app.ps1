$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(ValueFromRemainingArguments = $true)][string[]]$ArgumentList
    )
    $global:LASTEXITCODE = 0
    & $FilePath @ArgumentList
    if ($LASTEXITCODE -ne 0) {
        $argSummary = ($ArgumentList | ForEach-Object { if ($_.Length -gt 80) { $_.Substring(0, 77) + "..." } else { $_ } }) -join ' '
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $argSummary"
    }
}

$PyExe = Join-Path $Root ".venv\Scripts\python.exe"
$PywExe = Join-Path $Root ".venv\Scripts\pythonw.exe"
$MainPy = Join-Path $Root "main.py"
$IcoPath = Join-Path $Root "data\hextech_tft.ico"

if (-not (Test-Path $PyExe)) {
    $UvExe = "$env:USERPROFILE\.local\bin\uv.exe"
    if (Test-Path $UvExe) {
        Invoke-Checked $UvExe "venv" ".venv" "--python" "3.12"
    } else {
        Invoke-Checked "python" "-m" "venv" ".venv"
    }
    if (-not (Test-Path $PyExe)) {
        throw "Virtual environment creation succeeded but Python executable was not found at: $PyExe"
    }
}

$UvExe = "$env:USERPROFILE\.local\bin\uv.exe"
if (Test-Path $UvExe) {
    Invoke-Checked $UvExe "pip" "install" "--python" $PyExe "-r" (Join-Path $Root "requirements.txt")
} else {
    Invoke-Checked $PyExe "-m" "pip" "install" "-r" (Join-Path $Root "requirements.txt")
}

Invoke-Checked $PyExe "-m" "compileall" "-q" (Join-Path $Root "hextech") $MainPy

# Generate crisp multi-resolution Hextech cyan-gold .ico icon
$env:HEXTECH_ICO_OUT = $IcoPath
$IconGen = @'
import math, os
from pathlib import Path
from PIL import Image, ImageDraw

out = Path(os.environ['HEXTECH_ICO_OUT'])
out.parent.mkdir(parents=True, exist_ok=True)
sz = 256
img = Image.new('RGBA', (sz, sz), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)

def hex_pts(cx, cy, r):
    return [(cx + r * math.cos(math.radians(60 * i - 30)), cy + r * math.sin(math.radians(60 * i - 30))) for i in range(6)]

draw.rounded_rectangle([12, 12, sz - 12, sz - 12], radius=54, fill=(8, 18, 36, 255), outline=(56, 189, 248, 255), width=8)
draw.polygon(hex_pts(128, 128, 86), fill=(14, 34, 62, 255), outline=(56, 189, 248, 255))
for w_off in range(-4, 5):
    draw.polygon(hex_pts(128, 128, 86 + w_off * 0.5), outline=(56, 189, 248, 255))
draw.polygon(hex_pts(128, 128, 52), fill=(24, 60, 96, 255), outline=(251, 191, 36, 255))
draw.polygon(hex_pts(128, 128, 49), outline=(251, 191, 36, 255))
draw.polygon(hex_pts(128, 128, 24), fill=(56, 189, 248, 255))
draw.ellipse([116, 116, 140, 140], fill=(254, 243, 199, 255))

img.save(out, format='ICO', sizes=[(16,16),(24,24),(32,32),(48,48),(64,64),(128,128),(256,256)])
print('Saved icon:', out, out.stat().st_size, 'bytes')
'@
Invoke-Checked $PyExe "-c" $IconGen

$WshShell = New-Object -ComObject WScript.Shell
$Targets = @(
    (Join-Path $env:USERPROFILE "Desktop\Hextech TFT.lnk"),
    (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Hextech TFT.lnk")
)
foreach ($LnkPath in $Targets) {
    $sc = $WshShell.CreateShortcut($LnkPath)
    $sc.TargetPath = $PywExe
    $sc.Arguments = "`"$MainPy`""
    $sc.WorkingDirectory = $Root
    $sc.IconLocation = "$IcoPath,0"
    $sc.Description = "Hextech TFT - Set 19 Autoplay & AI Coach"
    $sc.Save()
    Write-Host "Installed shortcut: $LnkPath"
}
