# =============================================================================
# copy_files.ps1  —  Audio Liveness Detection repo file copier
#
# Run this script ONCE from PowerShell to copy all your source files from
# D:\Samsung Research paper HELL YEAH\code into this repo folder.
#
# HOW TO RUN:
#   1. Open PowerShell
#   2. If you see a "running scripts is disabled" error, run:
#        Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
#   3. Then run:
#        & "C:\Users\shive\OneDrive\Desktop\audio-liveness-detection\copy_files.ps1"
#
# SAFE: Only copies files. Never deletes anything.
# =============================================================================

$src  = 'D:\Samsung Research paper HELL YEAH\code'
$dest = "$PSScriptRoot"   # wherever this script lives = the repo root

# ── Colour helpers ────────────────────────────────────────────────────────────
function OK   { param($m) Write-Host "  [OK]   $m" -ForegroundColor Green  }
function SKIP { param($m) Write-Host "  [SKIP] $m" -ForegroundColor Yellow }
function ERR  { param($m) Write-Host "  [MISS] $m" -ForegroundColor Red    }

function CopyFile {
    param([string]$from, [string]$to)
    $srcPath  = Join-Path $src  $from
    $destPath = Join-Path $dest $to

    if (-not (Test-Path $srcPath)) {
        ERR "$from  →  NOT FOUND"
        return
    }
    $destDir = Split-Path $destPath -Parent
    if (-not (Test-Path $destDir)) { New-Item -ItemType Directory -Path $destDir -Force | Out-Null }

    Copy-Item -Path $srcPath -Destination $destPath -Force
    OK "$from  →  $to"
}

# ── Root ──────────────────────────────────────────────────────────────────────
Write-Host "`n[Root]" -ForegroundColor Cyan
CopyFile 'requirements.txt'  'requirements.txt'

# ── baselines/cqcc_gmm ───────────────────────────────────────────────────────
Write-Host "`n[baselines/cqcc_gmm]" -ForegroundColor Cyan
CopyFile '2021-main\2021-main\PA\Baseline-CQCC-GMM\python\asvspoof2021_baseline.py'  'baselines\cqcc_gmm\asvspoof2021_baseline.py'
CopyFile '2021-main\2021-main\PA\Baseline-CQCC-GMM\python\gmm.py'                    'baselines\cqcc_gmm\gmm.py'
CopyFile '2021-main\2021-main\PA\Baseline-CQCC-GMM\python\gmm_scoring_asvspoof21.py' 'baselines\cqcc_gmm\gmm_scoring_asvspoof21.py'

# ── baselines/rawnet2 ─────────────────────────────────────────────────────────
Write-Host "`n[baselines/rawnet2]" -ForegroundColor Cyan
CopyFile 'RAWNET testing\model.py'      'baselines\rawnet2\model.py'
CopyFile 'RAWNET testing\main.py'       'baselines\rawnet2\main.py'
CopyFile 'RAWNET testing\data_utils.py' 'baselines\rawnet2\data_utils.py'
CopyFile 'RAWNET testing\INFER.py'      'baselines\rawnet2\infer.py'

# ── models ────────────────────────────────────────────────────────────────────
Write-Host "`n[models]" -ForegroundColor Cyan
CopyFile 'SPEAKER ENCODER TESTS\train_classifier_dasheng.py'   'models\dasheng_classifier.py'
CopyFile 'SPEAKER ENCODER TESTS\ECAPA_TDNN.py'                 'models\ecapa_tdnn.py'
CopyFile 'SPEAKER ENCODER TESTS\dasheng_ecapa_recxi_model.py'  'models\dasheng_ecapa_classifier.py'

# ── training ──────────────────────────────────────────────────────────────────
Write-Host "`n[training]" -ForegroundColor Cyan
CopyFile 'TSNE codes\Tsne of Dasheng with direction.py'            'training\train_dasheng.py'
CopyFile 'SPEAKER ENCODER TESTS\train_classifier_dasheng_ecapa.py' 'training\train_dasheng_ecapa.py'
CopyFile 'Eval on 2019 eval\train wav2vec2.py'                     'training\train_wav2vec2.py'
CopyFile 'Eval on 2019 eval\msclap_train.py'                       'training\train_msclap.py'

# ── evaluation ────────────────────────────────────────────────────────────────
Write-Host "`n[evaluation]" -ForegroundColor Cyan
CopyFile 'infer on flac dasheng new classifer wala.py'   'evaluation\infer_dasheng.py'
CopyFile 'Eval on 2019 eval\eval wav2vec2.py'            'evaluation\infer_wav2vec2.py'
CopyFile 'Eval on 2019 eval\msclap test.py'              'evaluation\infer_msclap.py'
CopyFile 'Eval on 2019 eval\msclap test 2021.py'         'evaluation\infer_msclap_2021.py'
CopyFile 'eer calc formal.py'                            'evaluation\calc_eer.py'

# ── direction_alignment ───────────────────────────────────────────────────────
Write-Host "`n[direction_alignment]" -ForegroundColor Cyan
CopyFile 'TSNE codes\Tsne of Dasheng with direction.py'          'direction_alignment\train_direction_alignment.py'
CopyFile 'Eval on 2019 eval\Tsne_of_wav2vec2_with_direction.py'  'direction_alignment\test_wav2vec2_direction.py'

# test file — search multiple likely spots
$testCandidates = @(
    'Tsne of Dasheng with direction test .py',
    'Tsne of Dasheng with direction test.py',
    'TSNE codes\Tsne of Dasheng with direction test .py',
    'TSNE codes\Tsne of Dasheng with direction test.py'
)
$found = $false
foreach ($c in $testCandidates) {
    if (Test-Path (Join-Path $src $c)) {
        Copy-Item (Join-Path $src $c) (Join-Path $dest 'direction_alignment\test_direction_alignment.py') -Force
        OK "$c  →  direction_alignment\test_direction_alignment.py"
        $found = $true; break
    }
}
if (-not $found) {
    SKIP "test_direction_alignment.py not found automatically."
    Write-Host "       → Find 'Tsne of Dasheng with direction test .py' and copy it manually" -ForegroundColor DarkYellow
    Write-Host "         into:  $dest\direction_alignment\" -ForegroundColor DarkYellow
}

# ── visualization ─────────────────────────────────────────────────────────────
Write-Host "`n[visualization]" -ForegroundColor Cyan
CopyFile 'TSNE codes\dataset tsne Dasheng.py'                       'visualization\tsne_dataset_comparison.py'
CopyFile 'SPEAKER ENCODER TESTS\dataset tsne Dasheng_SpeakerEncoder.py' 'visualization\tsne_dasheng_speaker_enc.py'
CopyFile 'TSNE codes\Tsne of Dasheng with direction AUG.py'         'visualization\tsne_alignment_plot.py'

# ── utils ─────────────────────────────────────────────────────────────────────
Write-Host "`n[utils]" -ForegroundColor Cyan
CopyFile 'Eval on 2019 eval\dataset.py'                      'utils\dataset.py'
CopyFile 'Eval on 2019 eval\data_utils.py'                   'utils\data_utils.py'
CopyFile 'Idempotent idea\generate_asvspoof_pa_spoofs.py'    'utils\augmentation.py'

# ── experiments (optional) ────────────────────────────────────────────────────
Write-Host "`n[experiments — optional]" -ForegroundColor Cyan
CopyFile 'TSNE codes\Tsne of VAE GMM.py'                                    'experiments\vae_gmm_baseline.py'
CopyFile 'TSNE codes\Tsne of Msclap push apart.py'                           'experiments\msclap_contrastive.py'
CopyFile 'SPEAKER ENCODER PRE TRAIN\train_dasheng_bottleneck_pipeline.py'    'experiments\dasheng_bottleneck.py'
CopyFile 'loss_framework_test.py'                                             'experiments\loss_ablation.py'

# ── git init & first commit ───────────────────────────────────────────────────
Write-Host "`n[git]" -ForegroundColor Cyan
Push-Location $dest
if (-not (Test-Path '.git')) {
    git init
    Write-Host "  git init done" -ForegroundColor Green
} else {
    Write-Host "  git already initialised" -ForegroundColor Yellow
}
git add .
git commit -m "Initial commit: audio liveness detection MTP (Shiven Patel, IIT Madras 2024-25)"
Pop-Location

# ── Done ──────────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " All done!  Repo is at:" -ForegroundColor Cyan
Write-Host "   $dest" -ForegroundColor White
Write-Host ""
Write-Host " To push to GitHub:" -ForegroundColor Cyan
Write-Host "   cd `"$dest`"" -ForegroundColor White
Write-Host "   git remote add origin <your-github-url>" -ForegroundColor White
Write-Host "   git push -u origin main" -ForegroundColor White
Write-Host "============================================================" -ForegroundColor Cyan
