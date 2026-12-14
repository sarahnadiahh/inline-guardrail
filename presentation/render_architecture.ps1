$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$slides = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'architecture_layout.json') -Raw -Encoding UTF8 | ConvertFrom-Json
function Color([string]$hex) { [System.Drawing.ColorTranslator]::FromHtml($hex) }
foreach ($slide in $slides) {
    $bitmap = New-Object System.Drawing.Bitmap 2400,1350
    $g = [System.Drawing.Graphics]::FromImage($bitmap)
    $g.ScaleTransform(1.5,1.5)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    $g.Clear([System.Drawing.Color]::White)
    function Write-Text([string]$text,[float]$x,[float]$y,[float]$width,[float]$height,[int]$size,[string]$hex,[bool]$bold,[string]$align) {
        $style = if ($bold) { [System.Drawing.FontStyle]::Bold } else { [System.Drawing.FontStyle]::Regular }
        $font = New-Object System.Drawing.Font('Arial',$size,$style,[System.Drawing.GraphicsUnit]::Pixel)
        $brush = New-Object System.Drawing.SolidBrush (Color $hex)
        $format = New-Object System.Drawing.StringFormat
        $format.Alignment = [System.Drawing.StringAlignment]::$align
        $format.LineAlignment = [System.Drawing.StringAlignment]::Center
        $g.DrawString($text,$font,$brush,(New-Object System.Drawing.RectangleF($x,$y,$width,$height)),$format)
        $format.Dispose(); $brush.Dispose(); $font.Dispose()
    }
    Write-Text $slide.title 60 18 1460 49 34 '#70458A' $true 'Far'
    Write-Text $slide.subtitle 60 64 1460 37 18 '#697386' $false 'Far'
    foreach ($edge in $slide.edges) {
        $pen = New-Object System.Drawing.Pen ((Color '#243345'),3)
        for ($i=1;$i -lt $edge.Count;$i++) {
            $g.DrawLine($pen,[float]$edge[$i-1][0],[float]$edge[$i-1][1],[float]$edge[$i][0],[float]$edge[$i][1])
        }
        $last=$edge[$edge.Count-1]; $prev=$edge[$edge.Count-2]
        $dx=[double]$last[0]-$prev[0]; $dy=[double]$last[1]-$prev[1]; $len=[Math]::Sqrt($dx*$dx+$dy*$dy)
        $ux=$dx/$len; $uy=$dy/$len
        $points=[System.Drawing.PointF[]]@(
            (New-Object System.Drawing.PointF([float]$last[0],[float]$last[1])),
            (New-Object System.Drawing.PointF([float]($last[0]-13*$ux+5*$uy),[float]($last[1]-13*$uy-5*$ux))),
            (New-Object System.Drawing.PointF([float]($last[0]-13*$ux-5*$uy),[float]($last[1]-13*$uy+5*$ux))))
        $brush=New-Object System.Drawing.SolidBrush (Color '#243345'); $g.FillPolygon($brush,$points)
        $brush.Dispose();$pen.Dispose()
    }
    foreach ($n in $slide.nodes) {
        $brush=New-Object System.Drawing.SolidBrush (Color $n.fill)
        $pen=New-Object System.Drawing.Pen ((Color $n.border),1.5)
        $rect=New-Object System.Drawing.RectangleF($n.x,$n.y,$n.w,$n.h)
        $g.FillRectangle($brush,$rect);$g.DrawRectangle($pen,[float]$n.x,[float]$n.y,[float]$n.w,[float]$n.h)
        $step=$n.size*1.5
        $first=$n.y+$n.h/2-($n.lines.Count-1)*$step/2
        for ($i=0;$i -lt $n.lines.Count;$i++) {
            Write-Text $n.lines[$i] $n.x ($first+$i*$step-$step/2) $n.w $step $n.size '#243345' ($i -eq 0) 'Center'
        }
        $brush.Dispose();$pen.Dispose()
    }
    foreach ($a in $slide.annotations) { Write-Text $a.text $a.x ($a.y-17) 510 25 $a.size $a.color $true 'Near' }
    $pen=New-Object System.Drawing.Pen ((Color '#DFE3E8'),1)
    $g.DrawLine($pen,75,746,1520,746);$pen.Dispose()
    for ($i=0;$i -lt $slide.footers.Count;$i++) { Write-Text $slide.footers[$i] 75 (770+$i*30) 1445 30 18 '#697386' $false 'Near' }
    Write-Text 'ipadkidz · Methodology' 75 860 1445 35 20 '#70458A' $true 'Far'
    $bitmap.Save((Join-Path $PSScriptRoot ($slide.name+'.png')),[System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose();$bitmap.Dispose()
}
Write-Output 'Created two presentation PNGs (2400 x 1350).'
