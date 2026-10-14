param(
    [string[]]$Dataset = @(),
    [int]$MaxSamples = 0,
    [string]$OutputRoot = "scratch\agy_real_center_visual_qa",
    [string]$CenterViewRoot = "",
    [int]$CenterFrameIndex = 40,
    [string]$PrintTimeout = "8m",
    [switch]$Force,
    [switch]$DryRun,
    [int]$SleepSeconds = 0,
    [string]$PythonExe = "C:\ProgramData\Miniconda3\python.exe",
    [string]$AgyExe = "agy",
    [switch]$SkipPermissions,
    [string[]]$SampleSpec = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "../..")
$repoRootPath = $repoRoot.Path
$outputRootAbs = Join-Path $repoRootPath $OutputRoot
$centerViewRootAbs = if ($CenterViewRoot.Trim().Length -gt 0) {
    if ([System.IO.Path]::IsPathRooted($CenterViewRoot)) {
        $CenterViewRoot
    } else {
        Join-Path $repoRootPath $CenterViewRoot
    }
} else {
    Join-Path $outputRootAbs "center_views"
}
$repoCachePath = Join-Path $repoRootPath "cache"
$repoCacheExisted = Test-Path -LiteralPath $repoCachePath
$agySettingsPath = Join-Path $env:USERPROFILE ".gemini\antigravity-cli\settings.json"

if (Test-Path -LiteralPath $agySettingsPath) {
    try {
        $agySettings = Get-Content -LiteralPath $agySettingsPath -Raw | ConvertFrom-Json
        if ($agySettings.PSObject.Properties.Name -contains "model") {
            Write-Host ("Antigravity configured model: {0}" -f $agySettings.model)
        }
    } catch {
        Write-Warning "Could not read Antigravity CLI settings model from $agySettingsPath"
    }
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

function Matches-DatasetFilter {
    param(
        [object]$RealSet,
        [string[]]$Filters
    )
    if ($Filters.Count -eq 0) {
        return $true
    }
    foreach ($filter in $Filters) {
        if (
            $filter -eq $RealSet.Key -or
            $filter -eq $RealSet.Dataset -or
            $filter -eq $RealSet.DatasetLabel -or
            $filter -eq $RealSet.Set
        ) {
            return $true
        }
    }
    return $false
}

function Get-SampleId {
    param([string]$FileName)
    if ($FileName -match "^(.*)_interp\.tif$") {
        return $Matches[1]
    }
    return [System.IO.Path]::GetFileNameWithoutExtension($FileName)
}

function Ensure-CenterViewPng {
    param(
        [string]$TiffPath,
        [string]$OutputPngPath,
        [int]$FrameIndex
    )

    if (Test-Path -LiteralPath $OutputPngPath) {
        return
    }

    if (-not (Test-Path -LiteralPath $PythonExe)) {
        throw "PythonExe not found: $PythonExe"
    }

    New-Item -ItemType Directory -Force -Path ([System.IO.Path]::GetDirectoryName($OutputPngPath)) | Out-Null

    $python = @'
import sys
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

tiff_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
frame_index = int(sys.argv[3])

arr = tifffile.imread(tiff_path)
if arr.ndim == 2:
    frame = arr
elif arr.ndim == 3:
    frame = arr[min(max(frame_index, 0), arr.shape[0] - 1)]
else:
    raise ValueError(f"unexpected TIFF shape: {arr.shape}")

f = frame.astype(np.float32)
lo, hi = np.percentile(f, [1, 99])
if hi <= lo:
    img = np.zeros_like(f, dtype=np.uint8)
else:
    img = np.clip((f - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)

output_path.parent.mkdir(parents=True, exist_ok=True)
Image.fromarray(img, mode="L").save(output_path)
'@

    & $PythonExe -c $python $TiffPath $OutputPngPath $FrameIndex
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $OutputPngPath)) {
        throw "Failed to create center-view PNG: $OutputPngPath"
    }
}

function Matches-SampleSpec {
    param(
        [object]$WorkItem,
        [string[]]$Specs
    )
    if ($Specs.Count -eq 0) {
        return $true
    }
    foreach ($spec in $Specs) {
        $normalized = $spec.Trim()
        if ($normalized.Length -eq 0) {
            continue
        }
        $keySampleSlash = "{0}/{1}" -f $WorkItem.RealSet.Key, $WorkItem.SampleId
        $keySampleColon = "{0}:{1}" -f $WorkItem.RealSet.Key, $WorkItem.SampleId
        if (
            $normalized -eq $keySampleSlash -or
            $normalized -eq $keySampleColon -or
            $normalized -eq $WorkItem.SampleId
        ) {
            return $true
        }
    }
    return $false
}

function New-QaPrompt {
    param(
        [object]$RealSet,
        [string]$ImagePath,
        [string]$SourceImagePath,
        [string]$SampleId,
        [string]$OutputPath
    )

@"
You are a pure center-view visual QA annotator for light-field real-scene datasets.

Task:
- Inspect only this local center-view PNG: $ImagePath
- This PNG was extracted from frame index $CenterFrameIndex of the source TIFF stack: $SourceImagePath
- Write exactly one JSON file to: $OutputPath
- Do not modify any other file.
- Do not evaluate calibration accuracy, depth metric quality, or algorithm performance.
- Only describe visible center-view scene content and obvious center-view image-quality issues.
- Do not assess peripheral sub-aperture views, stack consistency, heavy vignetting, or edge-view noise.
- If you cannot view or decode the image, still write valid JSON with can_view_image=false and explain why.

Context:
- dataset: $($RealSet.Dataset)
- dataset_label: $($RealSet.DatasetLabel)
- set: $($RealSet.Set)
- sample_id: $SampleId
- expected model selection: current Antigravity selected model from CLI settings.

Output schema, as strict valid JSON:
{
  "schema_version": "real_center_visual_qa.v1",
  "dataset": "$($RealSet.Dataset)",
  "dataset_label": "$($RealSet.DatasetLabel)",
  "set": "$($RealSet.Set)",
  "sample_id": "$SampleId",
  "image_path": "$ImagePath",
  "source_image_path": "$SourceImagePath",
  "center_frame_index": $CenterFrameIndex,
  "can_view_image": true,
  "scene_summary": "",
  "primary_objects": [],
  "content_tags": [],
  "material_tags": [],
  "difficulty_tags": [],
  "qa_flags": [],
  "view_quality": {
    "blank_or_corrupt": null,
    "exposure": "",
    "blur_or_motion": "",
    "occlusion_or_crop": ""
  },
  "usable_for": [],
  "confidence": 0.0,
  "notes": ""
}

Hard requirements:
- The JSON object must include every top-level key shown above.
- The nested view_quality object must include every nested key shown above.
- Do not shorten the schema.
- Do not wrap the JSON in Markdown.
- Preserve dataset, dataset_label, set, sample_id, image_path, source_image_path, and center_frame_index exactly as provided.
- Use empty arrays or "unknown" when a field is uncertain.

Tag guidance:
- content_tags: object or scene categories, e.g. statue, transparent_object, reflective_object, planar_board, calibration_board, optical_table, fabric, low_texture, high_texture, cluttered_scene.
- material_tags: glass, metal, ceramic, plastic, paper, stone, wood, textile, unknown.
- difficulty_tags: specular, transparent, thin_structure, low_texture, repetitive_texture, depth_discontinuity, background_far, occlusion, planar_target, clutter.
- qa_flags: overexposed, underexposed, blur, cropped_subject, transparent_occluder, planar_target, blank_view, none.

Keep scene_summary and notes concise. Use confidence from 0 to 1. Prefer "unknown" over guessing.
"@
}

function Read-QaJson {
    param([string]$Path)
    try {
        return Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
    } catch {
        return $null
    }
}

function Test-QaSchema {
    param([object]$QaObject)
    if ($null -eq $QaObject) {
        return $false
    }
    $required = @(
        "schema_version", "dataset", "dataset_label", "set", "sample_id", "image_path",
        "source_image_path", "center_frame_index", "can_view_image", "scene_summary", "primary_objects", "content_tags",
        "material_tags", "difficulty_tags", "qa_flags", "view_quality",
        "usable_for", "confidence", "notes"
    )
    $names = @($QaObject.PSObject.Properties.Name)
    foreach ($name in $required) {
        if ($names -notcontains $name) {
            return $false
        }
    }
    $viewQualityNames = @($QaObject.view_quality.PSObject.Properties.Name)
    foreach ($name in @("blank_or_corrupt", "exposure", "blur_or_motion", "occlusion_or_crop")) {
        if ($viewQualityNames -notcontains $name) {
            return $false
        }
    }
    return $true
}

function Remove-TransientAgyCache {
    if ($repoCacheExisted) {
        return
    }
    if (-not (Test-Path -LiteralPath $repoCachePath)) {
        return
    }
    $cacheFiles = @(Get-ChildItem -LiteralPath $repoCachePath -Recurse -File -ErrorAction SilentlyContinue)
    $cacheDirs = @(Get-ChildItem -LiteralPath $repoCachePath -Recurse -Directory -ErrorAction SilentlyContinue)
    if ($cacheFiles.Count -eq 1 -and $cacheDirs.Count -eq 0 -and $cacheFiles[0].Name -eq "projects.json") {
        Remove-Item -LiteralPath $cacheFiles[0].FullName -Force
        Remove-Item -LiteralPath $repoCachePath -Force
    }
}

$selectedSets = @($realSets | Where-Object { Matches-DatasetFilter -RealSet $_ -Filters $Dataset })
if ($selectedSets.Count -eq 0) {
    throw "No real sets matched Dataset filter: $($Dataset -join ', ')"
}

New-Item -ItemType Directory -Force -Path $outputRootAbs | Out-Null
New-Item -ItemType Directory -Force -Path $centerViewRootAbs | Out-Null
$workItems = New-Object System.Collections.Generic.List[object]

foreach ($realSet in $selectedSets) {
    if (-not (Test-Path -LiteralPath $realSet.Dir)) {
        Write-Warning "Missing real set directory: $($realSet.Dir)"
        continue
    }
    $files = Get-ChildItem -LiteralPath $realSet.Dir -Filter "*_interp.tif" -File | Sort-Object Name
    foreach ($file in $files) {
        $sampleId = Get-SampleId -FileName $file.Name
        $outDir = Join-Path $outputRootAbs $realSet.Key
        $outPath = Join-Path $outDir "$sampleId.json"
        $centerPath = Join-Path $centerViewRootAbs ("{0}__{1}.png" -f $realSet.Key, $sampleId)
        $workItems.Add([pscustomobject]@{
            RealSet = $realSet
            SourceImagePath = $file.FullName
            ImagePath = $centerPath
            SampleId = $sampleId
            OutputDir = $outDir
            OutputPath = $outPath
        }) | Out-Null
    }
}

if ($MaxSamples -gt 0) {
    $workItems = [System.Collections.Generic.List[object]]@($workItems | Select-Object -First $MaxSamples)
}

if ($SampleSpec.Count -gt 0) {
    $workItems = [System.Collections.Generic.List[object]]@($workItems | Where-Object { Matches-SampleSpec -WorkItem $_ -Specs $SampleSpec })
}

Write-Host ("Prepared {0} QA work item(s)." -f $workItems.Count)
if ($DryRun) {
    $preview = $workItems | Select-Object @{Name="key"; Expression={$_.RealSet.Key}}, SampleId, SourceImagePath, ImagePath, OutputPath
    Write-Host ($preview | Format-Table -AutoSize | Out-String)
    return
}

$records = New-Object System.Collections.Generic.List[object]
$index = 0
foreach ($item in $workItems) {
    $index += 1
    New-Item -ItemType Directory -Force -Path $item.OutputDir | Out-Null

    if ((Test-Path -LiteralPath $item.OutputPath) -and -not $Force) {
        $parsed = Read-QaJson -Path $item.OutputPath
        $status = if ($null -eq $parsed) {
            "existing_invalid_json"
        } elseif (-not (Test-QaSchema -QaObject $parsed)) {
            "existing_invalid_schema"
        } else {
            "skipped_existing"
        }
        Write-Host ("[{0}/{1}] {2}/{3}: {4}" -f $index, $workItems.Count, $item.RealSet.Key, $item.SampleId, $status)
        $records.Add([pscustomobject]@{
            key = $item.RealSet.Key
            dataset = $item.RealSet.Dataset
            dataset_label = $item.RealSet.DatasetLabel
            set = $item.RealSet.Set
            sample_id = $item.SampleId
            source_image_path = $item.SourceImagePath
            image_path = $item.ImagePath
            output_path = $item.OutputPath
            status = $status
        }) | Out-Null
        continue
    }

    Ensure-CenterViewPng -TiffPath $item.SourceImagePath -OutputPngPath $item.ImagePath -FrameIndex $CenterFrameIndex

    $prompt = New-QaPrompt -RealSet $item.RealSet -ImagePath $item.ImagePath -SourceImagePath $item.SourceImagePath -SampleId $item.SampleId -OutputPath $item.OutputPath
    Write-Host ("[{0}/{1}] QA {2}/{3}" -f $index, $workItems.Count, $item.RealSet.Key, $item.SampleId)

    $args = @("--print", $prompt, "--print-timeout", $PrintTimeout)
    if ($SkipPermissions) {
        $args = @("--dangerously-skip-permissions") + $args
    }

    Push-Location $repoRootPath
    try {
        & $AgyExe @args | Out-Null
    } finally {
        Pop-Location
        Remove-TransientAgyCache
    }
    $exitCode = $LASTEXITCODE
    $parsedAfter = if (Test-Path -LiteralPath $item.OutputPath) { Read-QaJson -Path $item.OutputPath } else { $null }
    $statusAfter = if ($exitCode -ne 0) {
        "agy_exit_$exitCode"
    } elseif ($null -eq $parsedAfter) {
        "missing_or_invalid_json"
    } elseif (-not (Test-QaSchema -QaObject $parsedAfter)) {
        "invalid_schema"
    } else {
        "ok"
    }

    $records.Add([pscustomobject]@{
        key = $item.RealSet.Key
        dataset = $item.RealSet.Dataset
        dataset_label = $item.RealSet.DatasetLabel
        set = $item.RealSet.Set
        sample_id = $item.SampleId
        source_image_path = $item.SourceImagePath
        image_path = $item.ImagePath
        output_path = $item.OutputPath
        status = $statusAfter
    }) | Out-Null

    if ($statusAfter -ne "ok") {
        Write-Warning ("{0}/{1} ended with status {2}" -f $item.RealSet.Key, $item.SampleId, $statusAfter)
    }
    if ($SleepSeconds -gt 0) {
        Start-Sleep -Seconds $SleepSeconds
    }
}

$manifestPath = Join-Path $outputRootAbs "manifest.json"
$records | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
Write-Host ("Wrote manifest: {0}" -f $manifestPath)
