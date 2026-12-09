$root = Split-Path $PSScriptRoot
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open("$root\Weed_vs_Crop_Report.docx", $false, $true)
    $doc.ExportAsFixedFormat("$root\Weed_vs_Crop_Report.pdf", 17)
    "pages: " + $doc.ComputeStatistics(2)
    $doc.Close($false)
} finally {
    $word.Quit()
}
