param(
    [switch]$ListVoices,
    [string]$TextBase64,
    [string]$OutputPath,
    [string]$Voice,
    [ValidateRange(-10, 10)][int]$Rate = 0
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$synthesizer = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    if ($ListVoices) {
        foreach ($installed in $synthesizer.GetInstalledVoices()) {
            if ($installed.Enabled) {
                [Console]::Out.WriteLine($installed.VoiceInfo.Name)
            }
        }
        exit 0
    }
    if ([string]::IsNullOrWhiteSpace($TextBase64)) {
        throw 'TextBase64 is required.'
    }
    if ([string]::IsNullOrWhiteSpace($OutputPath)) {
        throw 'OutputPath is required.'
    }
    if ([string]::IsNullOrWhiteSpace($Voice)) {
        throw 'Voice is required.'
    }
    $text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($TextBase64))
    if ([string]::IsNullOrWhiteSpace($text)) {
        throw 'Decoded narration text is empty.'
    }
    $synthesizer.SelectVoice($Voice)
    $synthesizer.Rate = $Rate
    $synthesizer.SetOutputToWaveFile($OutputPath)
    $synthesizer.Speak($text)
}
finally {
    $synthesizer.Dispose()
}
