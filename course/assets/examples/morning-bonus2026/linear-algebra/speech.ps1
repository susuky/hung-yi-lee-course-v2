param([string]$PlanPath)
Add-Type -AssemblyName System.Speech
$bonusPlan = Get-Content -Raw -Encoding UTF8 $PlanPath | ConvertFrom-Json
$bonusSpeaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
$bonusSpeaker.SelectVoice("Microsoft Zira Desktop")
$bonusSpeaker.Rate = 0
$bonusFormat = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($bonusSlide in $bonusPlan.slides) {
    $bonusPath = Join-Path (Split-Path $PlanPath) ($bonusSlide.id + ".wav")
    $bonusSpeaker.SetOutputToWaveFile($bonusPath, $bonusFormat)
    $bonusSpeaker.Speak($bonusSlide.narration)
    $bonusSpeaker.SetOutputToNull()
}
$bonusSpeaker.Dispose()
