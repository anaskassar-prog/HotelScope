param(
    [string]$InputPath = (Join-Path $PSScriptRoot 'data/hotel_bookings.csv'),
    [string]$OutputDirectory = (Join-Path $PSScriptRoot 'data/splits'),
    [int]$Seed = 42
)
$ErrorActionPreference = 'Stop'
$inputFile = Get-Item -LiteralPath $InputPath
$lines = [System.IO.File]::ReadAllLines($inputFile.FullName)
$rows = @(Import-Csv -LiteralPath $inputFile.FullName)
if ($lines.Count -ne ($rows.Count + 1)) {
    throw 'This splitter requires one CSV record per physical line.'
}
if ($rows.Count -eq 0) { throw 'The input contains no records.' }
$groups = [System.Collections.Generic.Dictionary[string,object]]::new([System.StringComparer]::Ordinal)
$orderedGroups = [System.Collections.Generic.List[object]]::new()
for ($index = 0; $index -lt $rows.Count; $index++) {
    $label = $rows[$index].is_canceled
    if ($label -notin @('0', '1')) { throw "Invalid label at row $index" }
    $key = $lines[$index + 1]
    if (-not $groups.ContainsKey($key)) {
        $group = [pscustomobject]@{
            Label = $label
            Indices = [System.Collections.Generic.List[int]]::new()
            RandomOrder = 0
            FirstIndex = $index
        }
        $groups.Add($key, $group)
        $orderedGroups.Add($group)
    }
    $groups[$key].Indices.Add($index)
}
$random = [System.Random]::new($Seed)
foreach ($group in $orderedGroups) { $group.RandomOrder = $random.Next() }
$assignments = [string[]]::new($rows.Count)
foreach ($label in @('0', '1')) {
    $stratum = @($orderedGroups | Where-Object Label -eq $label | Sort-Object RandomOrder,FirstIndex)
    $stratumSize = ($stratum | ForEach-Object { $_.Indices.Count } | Measure-Object -Sum).Sum
    if ($stratum.Count -lt 3) { throw 'Each class needs at least three distinct groups.' }
    $cumulative = 0
    foreach ($group in $stratum) {
        # Whole duplicate groups are assigned by their midpoint in a shuffled stratum.
        $midpoint = ($cumulative + $group.Indices.Count / 2.0) / $stratumSize
        $split = if ($midpoint -lt 0.70) { 'train' } elseif ($midpoint -lt 0.85) { 'validation' } else { 'test' }
        foreach ($index in $group.Indices) { $assignments[$index] = $split }
        $cumulative += $group.Indices.Count
    }
}
foreach ($group in $orderedGroups) {
    $splitNames = @($group.Indices | ForEach-Object { $assignments[$_] } | Select-Object -Unique)
    if ($splitNames.Count -ne 1) { throw 'Duplicate group overlaps multiple splits.' }
}
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$summary = foreach ($split in @('train', 'validation', 'test')) {
    $selected = [System.Collections.Generic.List[string]]::new()
    $selected.Add($lines[0])
    $canceled = 0
    for ($index = 0; $index -lt $rows.Count; $index++) {
        if ($assignments[$index] -eq $split) {
            $selected.Add($lines[$index + 1])
            $canceled += [int]$rows[$index].is_canceled
        }
    }
    $count = $selected.Count - 1
    if ($count -eq 0 -or $canceled -eq 0 -or $canceled -eq $count) {
        throw "Both classes must be present in $split."
    }
    $outputPath = Join-Path $OutputDirectory "$split.csv"
    [System.IO.File]::WriteAllLines($outputPath, $selected, [System.Text.UTF8Encoding]::new($false))
    $readBack = @(Import-Csv -LiteralPath $outputPath)
    if ($readBack.Count -ne $count) { throw "Row count mismatch in $split." }
    [pscustomobject]@{
        split = $split
        rows = $count
        percent = [math]::Round(100.0 * $count / $rows.Count, 4)
        canceled = $canceled
        cancellation_percent = [math]::Round(100.0 * $canceled / $count, 4)
        sha256 = (Get-FileHash -LiteralPath $outputPath -Algorithm SHA256).Hash
    }
}
if (($summary | Measure-Object rows -Sum).Sum -ne $rows.Count) {
    throw 'The splits do not cover the entire source.'
}
$manifest = for ($index = 0; $index -lt $rows.Count; $index++) {
    [pscustomobject]@{ source_row = $index; split = $assignments[$index] }
}
$manifest | Export-Csv -LiteralPath (Join-Path $OutputDirectory 'split_manifest.csv') -NoTypeInformation -Encoding utf8
$metadata = [pscustomobject]@{
    source_sha256 = (Get-FileHash -LiteralPath $inputFile.FullName -Algorithm SHA256).Hash
    seed = $Seed
    group_rule = 'Exact complete CSV data lines; all duplicate copies stay together.'
    stratification = 'is_canceled'
    method = 'Shuffle whole groups within each class, assign by cumulative row midpoint at 70% and 85%.'
    unique_groups = $orderedGroups.Count
    duplicate_extra_rows = $rows.Count - $orderedGroups.Count
    group_overlap = 0
    source_row_index = 'Zero-based data row, excluding the header.'
    splits = @($summary)
}
$metadata | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $OutputDirectory 'split_metadata.json') -Encoding utf8
$metadata | ConvertTo-Json -Depth 5 -Compress

