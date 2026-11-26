$ErrorActionPreference = 'Stop'

# Windows inclut le compilateur du .NET Framework sur les postes cibles.
# Retenir la version 64 bits si disponible, puis celle du Framework 32 bits.
$emplacements = @(
    (Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe')
    (Join-Path $env:WINDIR 'Microsoft.NET\Framework\v4.0.30319\csc.exe')
)
$compilateur = $emplacements | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $compilateur) {
    throw 'Compilateur C# du .NET Framework introuvable.'
}

$racine = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
$source = Join-Path $PSScriptRoot 'Lanceur.cs'
$destination = Join-Path $racine 'StudioTablette.exe'

# winexe active le double-clic sans console. AnyCPU couvre les deux architectures.
& $compilateur /nologo /target:winexe /platform:anycpu /optimize+ /codepage:65001 '/reference:System.Windows.Forms.dll' "/out:$destination" $source
if ($LASTEXITCODE -ne 0) {
    throw "Compilation echouee avec le code $LASTEXITCODE."
}
Get-Item -LiteralPath $destination
