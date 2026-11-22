param([string]$ProjectRoot = (Split-Path $PSScriptRoot -Parent))
$ErrorActionPreference = 'Stop'
$culture = [Globalization.CultureInfo]::InvariantCulture
$output = $PSScriptRoot
$trainPath = Join-Path $ProjectRoot 'data/splits/train.csv'
$metadata = Get-Content -LiteralPath (Join-Path $ProjectRoot 'data/splits/split_metadata.json') -Raw | ConvertFrom-Json
$expected = $metadata.splits | Where-Object split -eq 'train'
if ((Get-FileHash -LiteralPath $trainPath -Algorithm SHA256).Hash -ne $expected.sha256) { throw 'Training file checksum mismatch.' }
$data = @(Import-Csv -LiteralPath $trainPath)
$cancelCount = 0
foreach ($row in $data) {
    $cancelCount += [int]$row.is_canceled
    $days = [int]$row.lead_time
    $bin = if ($days -le 7) { '0-7' } elseif ($days -le 30) { '8-30' } elseif ($days -le 90) { '31-90' } elseif ($days -le 180) { '91-180' } elseif ($days -le 365) { '181-365' } else { '366+' }
    $row | Add-Member -NotePropertyName lead_time_band -NotePropertyValue $bin
}
$baseline = 100.0 * $cancelCount / $data.Count
function Get-Summary([string]$Column, [string[]]$Order) {
    $groups = @($data | Group-Object -Property $Column)
    if ($Order) { $groups = @($groups | Sort-Object { [array]::IndexOf($Order, $_.Name) }) }
    else { $groups = @($groups | Sort-Object Count -Descending) }
    foreach ($group in $groups) {
        $canceled = 0
        foreach ($row in $group.Group) { $canceled += [int]$row.is_canceled }
        [pscustomobject]@{
            category = $group.Name
            bookings = $group.Count
            canceled = $canceled
            not_canceled = $group.Count - $canceled
            cancellation_percent = [math]::Round(100.0 * $canceled / $group.Count, 4)
        }
    }
}
$months = @('January','February','March','April','May','June','July','August','September','October','November','December')
$definitions = @(
    @{name='hotel'; column='hotel'; title='Otel türüne göre iptal'; order=@('City Hotel','Resort Hotel')},
    @{name='month'; column='arrival_date_month'; title='Varış ayına göre iptal'; order=$months},
    @{name='lead_time'; column='lead_time_band'; title='Rezervasyondan varışa kadar gün'; order=@('0-7','8-30','31-90','91-180','181-365','366+')},
    @{name='market_segment'; column='market_segment'; title='Pazar segmentine göre iptal'; order=$null},
    @{name='distribution_channel'; column='distribution_channel'; title='Dağıtım kanalına göre iptal'; order=$null}
)
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
Add-Type -AssemblyName System.Drawing
$summaries = [ordered]@{}
foreach ($definition in $definitions) {
    $table = @(Get-Summary $definition.column $definition.order)
    if (($table | Measure-Object bookings -Sum).Sum -ne $data.Count -or ($table | Measure-Object canceled -Sum).Sum -ne $cancelCount) { throw 'Aggregation reconciliation failed.' }
    $summaries[$definition.name] = $table
    $table | Export-Csv -LiteralPath (Join-Path $output ($definition.name + '.csv')) -NoTypeInformation -Encoding UTF8
    $chart = New-Object System.Windows.Forms.DataVisualization.Charting.Chart
    try {
        $chart.Width = 1600
        $chart.Height = [math]::Max(560, 200 + 48 * $table.Count)
        $chart.BackColor = [Drawing.Color]::White
        $title = $chart.Titles.Add($definition.title)
        $title.Font = New-Object Drawing.Font('Segoe UI',20,[Drawing.FontStyle]::Bold)
        $subtitle = $chart.Titles.Add('Eğitim verisi | n = ' + $data.Count + ' | Genel iptal = ' + $baseline.ToString('F2',$culture) + '%')
        $subtitle.Font = New-Object Drawing.Font('Segoe UI',12)
        foreach ($panel in @('bookings','cancellation_percent')) {
            $area = New-Object System.Windows.Forms.DataVisualization.Charting.ChartArea($panel)
            $area.BackColor = [Drawing.Color]::White
            $area.Position.Auto = $false
            $area.Position.X = if ($panel -eq 'bookings') { 0 } else { 50 }
            $area.Position.Y = 16
            $area.Position.Width = 49
            $area.Position.Height = 80
            $area.AxisX.Interval = 1
            $area.AxisX.IsReversed = $true
            $area.AxisX.MajorGrid.Enabled = $false
            $area.AxisX.LabelStyle.Font = New-Object Drawing.Font('Segoe UI',11)
            $area.AxisY.MajorGrid.LineColor = [Drawing.Color]::FromArgb(230,234,238)
            $area.AxisY.Minimum = 0
            $area.AxisY.LabelStyle.Font = New-Object Drawing.Font('Segoe UI',10)
            $area.AxisY.Title = if ($panel -eq 'bookings') { 'Rezervasyon sayısı' } else { 'İptal oranı (%)' }
            $area.AxisY.TitleFont = New-Object Drawing.Font('Segoe UI',12)
            if ($panel -eq 'cancellation_percent') { $area.AxisY.Maximum = 110; $area.AxisY.Interval=20 }
            else {
                $upper = ($table | Measure-Object bookings -Maximum).Maximum * 1.30
                $unit = [math]::Pow(10, [math]::Floor([math]::Log10($upper / 5)))
                $step = [math]::Ceiling($upper / 5 / $unit) * $unit
                $area.AxisY.Interval = $step
                $area.AxisY.Maximum = [math]::Ceiling($upper / $step) * $step
                $area.AxisY.LabelStyle.Format = '#,##0'
            }
            $chart.ChartAreas.Add($area)
            $series = New-Object System.Windows.Forms.DataVisualization.Charting.Series($panel)
            $series.ChartArea = $panel
            $series.ChartType = [System.Windows.Forms.DataVisualization.Charting.SeriesChartType]::Bar
            $series.IsValueShownAsLabel = $true
            $series.Font = New-Object Drawing.Font('Segoe UI',11,[Drawing.FontStyle]::Bold)
            $series.Color = if ($panel -eq 'bookings') { [Drawing.Color]::FromArgb(30,65,93) } else { [Drawing.Color]::FromArgb(0,132,137) }
            foreach ($item in $table) {
                $pointIndex = $series.Points.AddY([double]$item.$panel)
                $series.Points[$pointIndex].AxisLabel = $item.category
                $series.Points[$pointIndex].Label = if ($panel -eq 'bookings') { $item.bookings.ToString('N0',$culture) } else { $item.cancellation_percent.ToString('F1',$culture) + '%' }
            }
            $chart.Series.Add($series)
        }
        $chart.SaveImage((Join-Path $output ($definition.name + '.png')), [System.Windows.Forms.DataVisualization.Charting.ChartImageFormat]::Png)
    } finally { $chart.Dispose() }
}
$yearMonths = @($data | Group-Object arrival_date_year,arrival_date_month | ForEach-Object {
    $first = $_.Group[0]
    $canceled = 0
    foreach ($row in $_.Group) { $canceled += [int]$row.is_canceled }
    [pscustomobject]@{
        year=[int]$first.arrival_date_year
        month=$first.arrival_date_month
        month_number=1+[array]::IndexOf($months,$first.arrival_date_month)
        bookings=$_.Count
        canceled=$canceled
        cancellation_percent=[math]::Round(100.0*$canceled/$_.Count,4)
    }
} | Sort-Object year,month_number)
$yearMonths | Export-Csv -LiteralPath (Join-Path $output 'year_month.csv') -NoTypeInformation -Encoding UTF8
$result = [ordered]@{
    training_rows=$data.Count
    canceled=$cancelCount
    cancellation_percent=$baseline
    train_sha256=$expected.sha256
    source='data/splits/train.csv'
    summaries=$summaries
    year_month=$yearMonths
}
$result | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $output 'eda_results.json') -Encoding UTF8
$result | ConvertTo-Json -Depth 8 -Compress
