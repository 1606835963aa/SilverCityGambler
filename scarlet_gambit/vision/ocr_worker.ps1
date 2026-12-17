# Persistent Windows.Media.Ocr worker (reads JSON commands on stdin, writes JSON lines on stdout)
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Foundation, ContentType=WindowsRuntime]

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}

$engines = @{}
function Get-OcrEngine([string]$langTag) {
    if (-not $langTag) { $langTag = 'zh-Hans-CN' }
    if ($engines.ContainsKey($langTag)) { return $engines[$langTag] }
    $lang = [Windows.Globalization.Language]::new($langTag)
    $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
    if ($null -eq $eng) { $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
    if ($null -eq $eng) { throw "No available Windows OCR engine for $langTag" }
    $engines[$langTag] = $eng
    return $eng
}

[Console]::Out.WriteLine('{"ready":true}')
[Console]::Out.Flush()

while ($null -ne ($rawLine = [Console]::In.ReadLine())) {
    if (-not $rawLine.Trim()) { continue }
    try {
        $req = $rawLine | ConvertFrom-Json
        if ($req.cmd -eq 'quit') { break }
        $imgPath = [string]$req.path
        $langTag = if ($req.lang) { [string]$req.lang } else { 'zh-Hans-CN' }
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $resolved = (Resolve-Path -LiteralPath $imgPath).Path
        $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($resolved)) ([Windows.Storage.StorageFile])
        $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
        try {
            $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $engine = Get-OcrEngine $langTag
            $result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $sw.Stop()
            $imgW = [double]$decoder.PixelWidth
            $imgH = [double]$decoder.PixelHeight
            $angleDeg = 0.0
            if ($null -ne $result.TextAngle) { $angleDeg = [double]$result.TextAngle }
            $useRot = ([math]::Abs($angleDeg) -gt 0.25)
            $rad = $angleDeg * [math]::PI / 180.0
            $cosA = [math]::Cos($rad)
            $sinA = [math]::Sin($rad)
            $midX = $imgW / 2.0
            $midY = $imgH / 2.0
            $lines = @()
            foreach ($line in $result.Lines) {
                $words = @()
                foreach ($w in $line.Words) {
                    $wx = [double]$w.BoundingRect.X
                    $wy = [double]$w.BoundingRect.Y
                    $ww = [double]$w.BoundingRect.Width
                    $wh = [double]$w.BoundingRect.Height
                    if ($useRot) {
                        $cx = $wx + $ww / 2.0 - $midX
                        $cy = $wy + $wh / 2.0 - $midY
                        $rx = $midX + ($cx * $cosA - $cy * $sinA)
                        $ry = $midY + ($cx * $sinA + $cy * $cosA)
                        $wx = $rx - $ww / 2.0
                        $wy = $ry - $wh / 2.0
                    }
                    $words += [pscustomobject]@{
                        text = $w.Text
                        x = [int][math]::Round($wx)
                        y = [int][math]::Round($wy)
                        w = [int][math]::Round($ww)
                        h = [int][math]::Round($wh)
                    }
                }
                $lines += [pscustomobject]@{
                    text = ($line.Text -replace '\s+', ' ').Trim()
                    words = $words
                }
            }
            $out = [pscustomobject]@{
                ok = $true
                engine = 'Windows.Media.Ocr'
                language = $engine.RecognizerLanguage.LanguageTag
                width = [int]$decoder.PixelWidth
                height = [int]$decoder.PixelHeight
                text_angle = [math]::Round($angleDeg, 3)
                ocr_ms = [int]$sw.ElapsedMilliseconds
                lines = $lines
            }
        } finally {
            $stream.Dispose()
        }
        [Console]::Out.WriteLine(($out | ConvertTo-Json -Depth 6 -Compress))
        [Console]::Out.Flush()
    } catch {
        $err = [pscustomobject]@{ ok = $false; error = $_.Exception.Message }
        [Console]::Out.WriteLine(($err | ConvertTo-Json -Compress))
        [Console]::Out.Flush()
    }
}
