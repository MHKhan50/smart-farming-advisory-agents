# Smart Farming Advisory: Leaf-Disease Advice That Knows When to Refer

**A farmer sends a photo of a leaf from the field. Should the system name the disease, or say "not sure, ask an
agronomist"? And how often is a confident answer still wrong?**

Version `0.1.0` · Python 3.9+ · numpy, scikit-learn, scikit-image · CPU baseline here, GPU model on Kaggle

Most plant-disease models are trained and tested on clean lab photos (PlantVillage) and report very high accuracy. Field
photos are harder: mixed backgrounds, several leaves, poor light. This project uses field photos and evaluates
**selective advice**: the system answers only when it is confident and refers the rest. It reports advice at three
levels (crop, healthy vs diseased, exact disease) and the costly error, **a diseased leaf called healthy**.

## Data
**PlantDoc** (Singh et al., 2020, CODS-COMAD; CC BY 4.0): 2,576 field photos, 13 crops, 28 classes (10 healthy, 18
diseased). Downloaded from the authors' GitHub repository into `data/`; not committed.

### Leak in the official split
16 of the 236 official test photos are copies of training photos (difference hash within 4 of 64 bits), and **11 of
those are filed under a different class in train**. For example, the same `tomato_V8.jpg` is "Septoria leaf spot" in
train and "bacterial spot" in test. These 16 are removed. The test set used here is **220 photos**; the list is in
`results/removed_test_duplicates.txt`. Sensitivity: an exact match removes 14 (9 with a label conflict); a looser
distance of 8 removes 43.

## Method
- **CPU baseline:** an HSV colour histogram and HOG features on a 128×128 image, then logistic regression with C
  chosen by 5-fold cross-validation on train.
- **GPU model** (`notebooks/kaggle_plantdoc_advisory_gpu.ipynb`): EfficientNet-B0 pretrained on ImageNet and
  fine-tuned for 15 epochs, three seeds averaged. 15% of train is held out to set the thresholds.
- **Advice layer** (the same for both): rank photos by confidence and answer the top share. A threshold for a target
  accuracy is set on held-out training predictions, then applied to the test set. Healthy vs diseased uses the summed
  probability of all disease classes.

## Results: CPU baseline (floor)
Test set: 220 photos. Interval: bootstrap over photos.

| Answered | Exact disease | Crop | Healthy vs diseased | Missed disease |
|---|---|---|---|---|
| 100% | 0.200 [0.150, 0.259] | 0.382 | 0.805 | 5.3% |
| 80% | 0.222 | 0.409 | 0.818 | 6.7% |
| 60% | 0.258 | 0.424 | 0.848 | 1.4% |
| 40% | 0.318 | 0.455 | 0.875 | 2.3% |

References: majority class 0.045; the largest crop (tomato) 0.291; always answering "diseased" 0.605.

**What the numbers say**
1. **Hand-made features cannot name a disease in the field** (20% on 28 classes), but they do separate healthy from
   diseased leaves (0.805 against 0.605 for "always diseased"), mostly from colour.
2. **Confidence helps but does not rescue a weak model.** The 40% most confident answers are better (0.318), but no
   threshold set on training data reaches 80% accuracy with useful coverage: the 80% target answers 2.3% of photos.
   A system like this should refer almost every photo, and say so.
3. **The leak matters more than it looks.** Eleven test photos carry the opposite label to their identical training
   copy, so any model that memorises them is marked wrong on a mislabelled test item, and any model scored on the
   official split is scored partly on noise.

The GPU model's results will be added here, with the same table, when the Kaggle run is finished.

## Run
```bash
bash scripts/run.sh            # data download, tests, CPU baseline (about 4 minutes)
```
Kaggle: notebook **"PlantDoc Field Advisory Abstention (GPU)"**, imported from
`notebooks/kaggle_plantdoc_advisory_gpu.ipynb`; GPU T4 x2, Internet on, Secret `GITHUB_TOKEN`.
Output: `farmadvice_gpu_results.zip`.

## Limits
One dataset and one test split of 220 photos; several classes have fewer than five test photos; labels come from the
dataset and were not re-checked by an agronomist; the advice levels are fixed, not learned from farmer needs.

## Related work
- Singh et al. (2020). PlantDoc: a dataset for visual plant disease detection. CODS-COMAD.
- Hughes and Salathé (2015). An open access repository of images on plant health (PlantVillage). arXiv:1511.08060.
- Geifman and El-Yaniv (2017). Selective classification for deep neural networks. NeurIPS.

## Licence and citation
Code: MIT. See `CITATION.cff`. PlantDoc keeps its own licence (CC BY 4.0).
