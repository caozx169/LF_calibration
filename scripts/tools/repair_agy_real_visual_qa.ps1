param(
    [string]$QaRoot = "scratch\agy_real_visual_qa",
    [switch]$RebuildManifest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "../..")
$qaRootAbs = Join-Path $repoRoot.Path $QaRoot
$manifestPath = Join-Path $qaRootAbs "manifest.json"

if (-not $RebuildManifest -and -not (Test-Path -LiteralPath $manifestPath)) {
    throw "Missing manifest: $manifestPath"
}

$realSets = @(
    [pscustomobject]@{
        Key = "1031_real1"; Dataset = "20251031"; DatasetLabel = "1031"; Set = "real1";
        Dir = "D:\BBNC\Dataset\20251031\noscan3\real_remap"
    },
    [pscustomobject]@{
        Key = "1109_real2"; Dataset = "20251031"; DatasetLabel = "1109"; Set = "real2";
        Dir = "D:\BBNC\Dataset\20251031\noscan3\real2_remap"
    },
    [pscustomobject]@{
        Key = "1222_real1"; Dataset = "20251222"; DatasetLabel = "1222"; Set = "real1";
        Dir = "D:\BBNC\Dataset\20251222\real_remap"
    },
    [pscustomobject]@{
        Key = "0524_real1"; Dataset = "20260524"; DatasetLabel = "0524"; Set = "real1";
        Dir = "D:\BBNC\Dataset\20260524\real_remap"
    },
    [pscustomobject]@{
        Key = "0526_real1"; Dataset = "20260526"; DatasetLabel = "0526"; Set = "real1";
        Dir = "D:\BBNC\Dataset\20260526\real_remap"
    },
    [pscustomobject]@{
        Key = "0526_2_real1"; Dataset = "20260526_2"; DatasetLabel = "0526_2"; Set = "real1";
        Dir = "D:\BBNC\Dataset\20260526_2\real_remap"
    }
)

function Get-SampleId {
    param([string]$FileName)
    if ($FileName -match "^(.*)_interp\.tif$") {
        return $Matches[1]
    }
    return [System.IO.Path]::GetFileNameWithoutExtension($FileName)
}

function Build-ManifestRecords {
    $records = New-Object System.Collections.Generic.List[object]
    foreach ($realSet in $realSets) {
        if (-not (Test-Path -LiteralPath $realSet.Dir)) {
            continue
        }
        $files = Get-ChildItem -LiteralPath $realSet.Dir -Filter "*_interp.tif" -File | Sort-Object Name
        foreach ($file in $files) {
            $sampleId = Get-SampleId -FileName $file.Name
            $outDir = Join-Path $qaRootAbs $realSet.Key
            $outPath = Join-Path $outDir "$sampleId.json"
            $records.Add([pscustomobject]@{
                key = $realSet.Key
                dataset = $realSet.Dataset
                dataset_label = $realSet.DatasetLabel
                set = $realSet.Set
                sample_id = $sampleId
                image_path = $file.FullName
                output_path = $outPath
                status = "unknown"
            }) | Out-Null
        }
    }
    return $records.ToArray()
}

function Read-JsonOrNull {
    param([string]$Path)
    try {
        return Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    } catch {
        return $null
    }
}

function Has-Property {
    param([object]$Object, [string]$Name)
    if ($null -eq $Object) {
        return $false
    }
    return @($Object.PSObject.Properties.Name) -contains $Name
}

function Get-PropertyOrDefault {
    param([object]$Object, [string]$Name, [object]$Default)
    if (Has-Property -Object $Object -Name $Name) {
        return $Object.$Name
    }
    return $Default
}

function Normalize-Array {
    param([object]$Value)
    if ($null -eq $Value) {
        return @()
    }
    if ($Value -is [array]) {
        return @($Value)
    }
    return @($Value)
}

function Normalize-QaObject {
    param([object]$Original, [object]$Record)

    $sceneSummary = [string](Get-PropertyOrDefault -Object $Original -Name "scene_summary" -Default "")
    $canView = Get-PropertyOrDefault -Object $Original -Name "can_view_image" -Default ($sceneSummary.Trim().Length -gt 0)
    $confidence = Get-PropertyOrDefault -Object $Original -Name "confidence" -Default ($(if ($canView) { 0.75 } else { 0.0 }))

    $viewQualityOriginal = Get-PropertyOrDefault -Object $Original -Name "view_quality" -Default $null
    $viewQuality = [ordered]@{
        blank_or_corrupt = Get-PropertyOrDefault -Object $viewQualityOriginal -Name "blank_or_corrupt" -Default $null
        exposure = Get-PropertyOrDefault -Object $viewQualityOriginal -Name "exposure" -Default "unknown"
        vignetting = Get-PropertyOrDefault -Object $viewQualityOriginal -Name "vignetting" -Default "unknown"
        blur_or_motion = Get-PropertyOrDefault -Object $viewQualityOriginal -Name "blur_or_motion" -Default "unknown"
        occlusion_or_crop = Get-PropertyOrDefault -Object $viewQualityOriginal -Name "occlusion_or_crop" -Default "unknown"
    }

    $normalized = [ordered]@{
        schema_version = "real_visual_qa.v1"
        dataset = [string]$Record.dataset
        dataset_label = [string]$Record.dataset_label
        set = [string]$Record.set
        sample_id = [string]$Record.sample_id
        image_path = [string]$Record.image_path
        can_view_image = [bool]$canView
        scene_summary = $sceneSummary
        primary_objects = Normalize-Array (Get-PropertyOrDefault -Object $Original -Name "primary_objects" -Default @())
        content_tags = Normalize-Array (Get-PropertyOrDefault -Object $Original -Name "content_tags" -Default @())
        material_tags = Normalize-Array (Get-PropertyOrDefault -Object $Original -Name "material_tags" -Default @())
        difficulty_tags = Normalize-Array (Get-PropertyOrDefault -Object $Original -Name "difficulty_tags" -Default @())
        qa_flags = Normalize-Array (Get-PropertyOrDefault -Object $Original -Name "qa_flags" -Default @())
        view_quality = $viewQuality
        usable_for = Normalize-Array (Get-PropertyOrDefault -Object $Original -Name "usable_for" -Default @())
        confidence = [double]$confidence
        notes = [string](Get-PropertyOrDefault -Object $Original -Name "notes" -Default "")
    }

    return [pscustomobject]$normalized
}

$records = if ($RebuildManifest) {
    Build-ManifestRecords
} else {
    @(Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json)
}
$updatedRecords = New-Object System.Collections.Generic.List[object]
$summaryRows = New-Object System.Collections.Generic.List[object]

foreach ($record in $records) {
    $status = "missing_or_invalid_json"
    if (Test-Path -LiteralPath $record.output_path) {
        $original = Read-JsonOrNull -Path $record.output_path
        if ($null -ne $original) {
            $normalized = Normalize-QaObject -Original $original -Record $record
            $normalized | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $record.output_path -Encoding UTF8
            $status = "ok"
            $summaryRows.Add([pscustomobject]@{
                key = $record.key
                dataset = [string]$record.dataset
                dataset_label = [string]$record.dataset_label
                set = [string]$record.set
                sample_id = [string]$record.sample_id
                scene_summary = $normalized.scene_summary
                primary_objects = ($normalized.primary_objects -join "; ")
                content_tags = ($normalized.content_tags -join "; ")
                material_tags = ($normalized.material_tags -join "; ")
                difficulty_tags = ($normalized.difficulty_tags -join "; ")
                qa_flags = ($normalized.qa_flags -join "; ")
                confidence = $normalized.confidence
            }) | Out-Null
        }
    }

    $updatedRecords.Add([pscustomobject]@{
        key = $record.key
        dataset = [string]$record.dataset
        dataset_label = [string]$record.dataset_label
        set = [string]$record.set
        sample_id = [string]$record.sample_id
        image_path = [string]$record.image_path
        output_path = [string]$record.output_path
        status = $status
    }) | Out-Null
}

$updatedRecords | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
$summaryRows | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $qaRootAbs "summary_rows.json") -Encoding UTF8
$summaryRows | Export-Csv -LiteralPath (Join-Path $qaRootAbs "summary_rows.csv") -NoTypeInformation -Encoding UTF8

$updatedRecords | Group-Object status | Select-Object Name, Count | Format-Table -AutoSize
Write-Host ("Wrote normalized manifest: {0}" -f $manifestPath)
Write-Host ("Wrote summary rows: {0}" -f (Join-Path $qaRootAbs "summary_rows.json"))
