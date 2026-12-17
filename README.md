# Recovering car shapes from millimeter-wave radar (ECSE-4560)
Author: Amaan Mahammad

[Final report](HawkEye_Final_Report.pdf) · [Presentation](HawkEye_Presentation.pdf) · [Original HawkEye paper](sources/hawkeye_cvpr2020.pdf)

I trained a compact version of HawkEye to predict a car's outline from a 3D millimeter-wave radar heatmap. My first conditional generative adversarial network (cGAN) produced nearly black images even as the mean absolute pixel error (L1) decreased. Since most pixels were background, I tried giving the car and background equal weight. I tested each loss with and without a discriminator.

![Radar input, stereo target, predictions and mask errors for three test captures](work/paper/examples.png)

In the mask columns, blue marks correctly identified car pixels, orange marks missed car pixels and yellow marks background labeled as car. On file 252, the L1 model included only 4.47% of the background, but those 1,329 pixels outnumbered the 1,298 car pixels it identified correctly.

## Test results

I scored each image separately, took the median over 53 test captures and averaged the medians from three training runs. I evaluated each baseline once. Intersection over union (IoU) divides the area shared by both masks by the total area covered by either mask. The false negative rate (FNR) is the fraction of car pixels I missed. The false positive rate (FPR) is the fraction of background pixels I labeled as car.

| Method | IoU | FNR | FPR |
| --- | ---: | ---: | ---: |
| Thresholded radar | 21.1% | 12.2% | 41.7% |
| Mean training image | 33.5% | 13.7% | 16.2% |
| L1 | 38.4% | 38.6% | 5.3% |
| L1 with discriminator | 34.5% | 40.0% | 7.4% |
| Balanced L1 | 34.9% | 29.2% | 11.2% |
| Balanced L1 with discriminator | 36.7% | 30.1% | 7.3% |

Ordinary L1 gave me the highest average IoU. With the discriminator, IoU fell by 3.9 percentage points for ordinary L1 and rose by 1.8 points for balanced L1. The balanced cGAN improved on balanced L1 in two of the three runs.

I averaged the stereo training targets pixel by pixel and used that same prediction for every car. It scored 33.5% without using radar. To check whether the correct radar capture mattered, I shifted the predictions by one file in ID order and scored them again. L1 dropped from 38.4% to 32.6%. The correct pairing helped, but a fixed guess about where cars usually appeared already accounted for much of the overlap.

## Setup

Run the commands from the project root in a macOS or Linux shell. I used Python 3.12.16 and PyTorch 2.15.0 with four CPU threads. No GPU is required. MATLAB is only needed to generate a new simulated scene.

I used [uv](https://docs.astral.sh/uv/) to install the versions in [requirements.txt](requirements.txt), including NumPy, SciPy, Pillow and Matplotlib.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip check
```

## Reproduce the report figures and scores

These commands use saved predictions and training histories, so you can run them before downloading the radar data. They replace the generated summaries and plots in their original folders. Allow about 10 seconds, plus extra time on the first run for imports and font caching.

```bash
python scripts/summarize_final.py
python work/paper/figures.py
```

| Report item | Output or source data |
| --- | --- |
| Figure 1. Generator and discriminator | [System diagram](work/paper/system.pdf) |
| Figure 2. Validation IoU over 30 epochs | [Training curves](work/paper/curves.pdf) |
| Figure 3. Predictions and mask errors for files 180, 241 and 252 | [Test examples](work/paper/examples.pdf) |
| Table I. Capture dates and radar formats | [Data split](results/final/split.csv) and [radar formats](results/dataset_audit.csv), matched by file ID |
| Table II. Selected epochs and thresholds | The first row with the highest `val_iou` in each `*_history.csv` under [main runs](results/final/) and [balanced L1 runs](results/final_balanced_l1/) |
| Table III. Test scores and range across seeds | [Method summary](results/final/method_summary.csv) |
| Table IV. Correct and shifted pairings by method, plus scores by date | [Per-file scores](results/final/test_metrics.csv), [balanced L1 scores](results/final_balanced_l1/test_metrics.csv) and [date summary](results/final/by_date.csv) |

`summarize_final.py` writes the two summary CSVs, [test scores](results/final/test_rates.png), [validation curves](results/final/validation_curves.png) and [two example reconstructions](results/final/test_examples.png). The report uses the figures from `work/paper/figures.py`. The raw scores are fractions, while the summary tables use percentages.

## Download the measurements

For inference, training and independent checks, download [Guan et al.'s data and simulator](https://github.com/JaydenG1019/HawkEye-Data-Code) separately. Skip the clone if `HawkEye-Data-Code/Dataset` is already present. Keep the original folder names and the RGB photographs because the split uses their capture dates.

```bash
git clone https://github.com/JaydenG1019/HawkEye-Data-Code.git HawkEye-Data-Code
python scripts/audit_data.py
```

The audit takes about 15 seconds and writes [the file counts](results/audit_summary.json), [per-file checks](results/dataset_audit.csv) and [sample pairs](results/paired_examples.png). I found 284 radar files and 252 stereo images with 252 matching IDs. I excluded 17 pairs without usable timestamps.

| Split | Capture dates in 2019 | Pairs |
| --- | --- | ---: |
| Training | Eight remaining dates | 147 |
| Validation | January 11 | 35 |
| Test | February 3 and November 9 | 35 and 18 |

I found no identical stereo images across splits, although the same vehicle could appear on different dates. All February test arrays were complex and all November test arrays were real. I could not separate the effect of radar format from other differences between dates or verify the weather for each capture.

## Reconstruct one car

This example uses the balanced cGAN from seed 4560. Keep `config.json` beside the checkpoint and choose a new output directory for each run.

```bash
python scripts/predict_radar.py \
  HawkEye-Data-Code/Dataset/radar/radar_heatmap_180.mat \
  results/final/balanced_cgan_4560.pt demo_180
```

Open `demo_180/intensity.png` to see the reconstruction and `demo_180/foreground.png` to see the mask. The array in `intensity.npy` contains the predicted grayscale values from 0 to 1. It uses the same scale as the normalized stereo images. These values do not directly give distance in meters. Allow up to a minute for the first run.

## Verify the saved results

```bash
python scripts/check_final.py
python work/paper/evidence.py
```

The first command checks for shared dates and duplicate targets, then recomputes all 636 test predictions from 12 checkpoints. It took 12 to 20 seconds. The second prints the split counts, selected epochs, thresholds and IoUs for each seed in under a second. It checks Table III against the per-file scores. For the shifted column in Table IV, average each model's three medians from the rows ending in `_mismatched`.

## Repeat training

I ran three model configurations together and trained the balanced L1 generator separately. These commands use new output folders to preserve the original checkpoints. The first run took 222 seconds and the second took 52 seconds. Use different folder names if you run them again.

```bash
python scripts/final_experiment.py --output results/repeat_main
python scripts/final_experiment.py --models balanced_l1 --output results/repeat_control
python scripts/summarize_final.py --main results/repeat_main --control results/repeat_control
```

Compare `results/repeat_main/method_summary.csv` with [the original scores](results/final/method_summary.csv). The report figure and verification scripts always read `results/final/` and `results/final_balanced_l1/`. For a quick check of the training loop, add `--epochs 1 --seeds 4560` to both training commands. The reported scores use all 30 epochs and seeds 4560, 4561 and 4562.

### Model and evaluation

I treated complex radar samples as amplitudes and squared their magnitudes. I used nonnegative real samples as stored power. I normalized each volume by its peak, clipped it at −60 dB and reversed azimuth to match the front view. The [generator](scripts/final_model.py) compresses the radar volume to 32 features. To retain range information, I also pass the decoder eight maps containing the range bin indices of the eight strongest returns in each direction.

I used the same initial generator weights and batch order across methods for each seed. I used batches of four and Adam with a learning rate of 0.0005 and decay coefficients of 0.5 and 0.999. Ordinary L1 averages absolute intensity error over all valid pixels. Balanced L1 gives half the weight to the car and half to the background within each image. I multiplied either reconstruction loss by 1,000 and added the adversarial loss with weight 1 for the cGAN runs.

I marked stereo pixels above 16/255 as foreground and excluded the top five rows from reconstruction loss and mask scores because they lie outside the radar's field of view. I chose the checkpoint and prediction threshold with the highest median validation IoU for each run. I also chose the radar and mean-image cutoffs on the validation date.

## Earlier experiments

### Why I tried balanced L1

```bash
python scripts/train_cgan_pretest.py --steps 100
python scripts/compare_losses.py --output-dir results/repeat_losses
```

The first command updates the initial diagnostic files in `results/` and takes about 10 seconds. The second needs a new directory and took about two minutes. It caps each run by time, so check `common_comparison_step` in `summary.json` before comparing results.

I first fit the smaller generator to file 1 alone and obtained 73.9% training IoU after 1,000 updates. For the loss comparison I trained on files 1 through 8 and monitored files 9, 10, 13 and 14. After 2,000 updates the ordinary cGAN missed every foreground pixel. Its mean absolute error was 0.0741, the same as a black image to four decimal places. Balancing the loss raised the error to 0.1340 but recovered 36.4% median IoU. I kept these [monitoring scores](results/2026-11-30_loss_comparison/comparison.csv) separate from the final test results.

### One simulated car

I used seed 4560, rotated the first car model by 30 degrees and translated it by (0, 7, −1.25) meters. To regenerate `results/synthetic_scene.mat`, run the following from the project root in MATLAB with Communications Toolbox (`awgn`) and Statistics and Machine Learning Toolbox (`datasample`). Skip this step if the saved file is present. The simulation itself took about three seconds, excluding startup and file export.

```matlab
run('scripts/run_synthesis_pretest.m')
```

Back in the shell, these commands take a few seconds and regenerate the [simulation views](results/synthesis_report.png) and [power comparison](results/final/synthesis_comparison.json).

```bash
python scripts/plot_synthesis.py
python scripts/compare_synthesis.py
```

I found that 6.80% of simulated voxels were within 20 dB of the peak, compared with a median of 0.405% across the 147 training captures. I used this single scene to check the simulator and trained the models entirely on measured data.

## Sources and acknowledgments
J. Guan, S. Madani, S. Jog, S. Gupta and H. Hassanieh, “[Through Fog High-Resolution Imaging Using Millimeter Wave Radar](sources/hawkeye_cvpr2020.pdf),” *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2020, pp. 11464–11473. [Supplementary material](sources/hawkeye_supplement.pdf).

I used the authors' [dataset and MATLAB simulator](https://github.com/JaydenG1019/HawkEye-Data-Code) without modifying their functions. My [MATLAB script](scripts/run_synthesis_pretest.m) sets the car's pose and saves one scene. I implemented the smaller networks in PyTorch and omitted synthetic pretraining and the VGG16 loss. I evaluated masks derived from stereo JPEGs, so my scores cannot be compared directly with the paper's clear-weather results.
