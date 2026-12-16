$ErrorActionPreference = "Stop"
$dataDir = Join-Path $PSScriptRoot 'data'
$checksums = @{}
foreach ($line in Get-Content -LiteralPath (Join-Path $dataDir 'SHA256.txt')) {
    if ($line -match '^([A-Fa-f0-9]{64})\s+(.+)$') {
        $checksums[$Matches[2]] = $Matches[1]
    }
}

function Get-Archive($url, $name) {
    $file = Join-Path $dataDir $name
    if (-not $checksums.ContainsKey($name)) { throw "Missing checksum for $name" }
    if ((Test-Path -LiteralPath $file) -and (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -eq $checksums[$name]) {
        Write-Host "Verified $name"
        return
    }
    curl.exe -fLsS --retry 3 -o "$file.part" $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $url" }
    if ((Get-FileHash -LiteralPath "$file.part" -Algorithm SHA256).Hash -ne $checksums[$name]) {
        throw "SHA256 mismatch for $name. Check $file.part before replacing the original."
    }
    Move-Item -Force -LiteralPath "$file.part" -Destination $file
}

if ((Get-FileHash -LiteralPath (Join-Path $dataDir 'votes2016.csv') -Algorithm SHA256).Hash -ne $checksums['votes2016.csv']) {
    throw 'Check votes2016.csv against the version in Git (CRLF line endings).'
}
Get-Archive "https://api.kaggle.com/v1/datasets/download/surajkarakulath/labelled-corpus-political-bias-hugging-face" "corpus.zip"
foreach ($year in 2016..2019) {
    Get-Archive "https://github.com/Cerpint4xt/All_the_News_2_0_Component_One/releases/download/data_$year/news_data_${year}_10.csv.gz" "oct$year.csv.gz"
}
Get-Archive "https://www.fec.gov/resources/cms-content/documents/federalelections2016.pdf" "fec2016.pdf"
