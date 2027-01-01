# Smart Farming Advisory: Leaf-Disease Advice That Knows When to Refer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128660.svg)](https://doi.org/10.5281/zenodo.25128660)
[![tests](https://github.com/MHKhan50/smart-farming-advisory-agents/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/smart-farming-advisory-agents/actions/workflows/tests.yml)

**A farmer sends a photo of a leaf from the field. Should the system name the disease, or say "not sure, ask an
agronomist"? And how often is a confident answer still wrong?**

Version `0.1.0` · Python 3.9+ · numpy, scikit-learn, scikit-image · CPU baseline here, GPU model on Kaggle

Most plant-disease models are trained and tested on clean lab photos (PlantVillage) and report very high accuracy. Field
photos are harder: mixed backgrounds, several leaves, poor light. This project uses field photos and evaluates
**selective advice**: the system answers only when it is confident and refers the rest. It reports advice at three
levels (crop, healthy vs diseased, exact disease) and the costly error, **a diseased leaf called healthy**.

## Farm planning around the leaf check

`farmadvice.farm` adds the work around a diagnosis; the study and its results are unchanged.

```bash
python -m farmadvice.farm_cli plan --lat 29.4 --lon 72.6 --crop wheat --sown 2026-11-10 --lang ur
python -m farmadvice.farm_cli fertiliser --n 46 --p 46 --k 25 --acres 12   # kg nutrient per acre from your soil lab
python -m farmadvice.farm_cli ushr --kg 24000 --irrigation tubewell
python -m farmadvice.farm_cli prices mandi.csv        # date, price per 40 kg
python -m farmadvice.farm_cli reports reports.csv     # district, disease, date: what is spreading
python -m farmadvice.advisor leaf.jpg --lang ur       # the leaf check, now also in Urdu script
```

| Part | What it does |
|---|---|
| Weather | Open-Meteo forecast (free, no key): spray windows (daylight, no rain for 6 hours, wind under 15 km/h, 10–30 °C) and frost, heat and heavy-rain alerts with what to do |
| Calendar | sowing and harvest months for irrigated Punjab crops (general guidance; the Agriculture Department's advice comes first) |
| Irrigation | irrigation dates by crop stage for wheat, cotton and maize, with a note to skip after heavy rain |
| Fertiliser | bags of DAP, urea and SOP (or others) from a recommendation in kg of N, P2O5 and K2O per acre |
| Prices | the last four weeks' change and the month prices are usually highest, from mandi rates you record |
| Ushr | a tenth for rain-fed land, half a tenth for tube-well or paid water; the Hanafi difference on a minimum amount is an option, and an 'alim decides each case |
| Reports | farmer reports per district and disease, with what is rising against the two weeks before |
| Language | farm reports in English, Roman Urdu and Urdu; leaf-check messages in Urdu script too |

## Easy start (no terminal needed)

1. Download this repository (green **Code** button → **Download ZIP**) and unzip it, or clone it.
2. On a Mac, double-click **`start.command`** (the first time, right-click → Open, because it was downloaded).
   On Windows or Linux, run `python -m farmadvice.ui` after `pip install -e ".[advisor]"`.
3. A page opens in your browser. Pick the task, choose your files, press **Run**. The result and every file it
   writes appear on the page, with download links.

The page runs only on your computer and needs the private link printed in the window; nothing is uploaded anywhere.
It is built from the command line, so it always offers exactly what the tool can do.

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

![Accuracy by share of photos answered](figures/selective_answering.png)

References: majority class 0.045; the largest crop (tomato) 0.291; always answering "diseased" 0.605.

**What the numbers say**
1. **Hand-made features cannot name a disease in the field** (20% on 28 classes), but they do separate healthy from
   diseased leaves (0.805 against 0.605 for "always diseased"), mostly from colour.
2. **Confidence helps but does not rescue a weak model** (CPU baseline). The 40% most confident answers are better (0.318), but no
   threshold set on training data reaches 80% accuracy with useful coverage: the 80% target answers 2.3% of photos.
   A system like this should refer almost every photo, and say so.
3. **The leak matters more than it looks.** Eleven test photos carry the opposite label to their identical training
   copy, so any model that memorises them is marked wrong on a mislabelled test item, and any model scored on the
   official split is scored partly on noise.

## Results: GPU model
EfficientNet-B0 (ImageNet-pretrained), fine-tuned three times (seeds 0-2), probabilities averaged; same 220 clean test
photos. Single seeds: 0.65, 0.70, 0.70. Output: `results/kaggle-2026-12-06-gpu/summary_gpu.json`.

| Answered | Exact disease | Crop | Healthy vs diseased | Missed disease |
|---|---|---|---|---|
| 100% | 0.714 [0.655, 0.768] | 0.868 | 0.932 | 2.3% |
| 80% | 0.795 | 0.915 | 0.983 | 0.9% |
| 60% | 0.886 | 0.962 | 0.992 | 1.3% |
| 40% | 0.898 | 0.966 | 1.000 | 0.0% |

Thresholds set on held-out training photos and applied once to the test set:

| Target accuracy | Share of photos answered | Accuracy on answered photos |
|---|---|---|
| 70% | 99.5% | 0.717 |
| 80% | 74.5% | 0.841 |
| 90% | 52.7% | 0.897 |

**What the GPU model shows**
1. **Pretraining changes everything.** Exact-disease accuracy rises from 0.20 (hand-made features) to 0.71 on field
   photos with 28 classes, and healthy-versus-diseased from 0.81 to 0.93.
2. **Abstention now works as intended.** A threshold set for 90% accuracy on training data gives 0.897 on the test set
   while still answering half of the photos; set for 80%, it answers three photos in four at 0.84. The other photos go
   to an agronomist.
3. **The costly error is rare.** Only 2.3% of diseased leaves are called healthy when every photo is answered, and none
   among the 40% the model is most sure about.
4. **Crop is easy, disease is hard.** The model knows the crop in 87% of photos; about half of the remaining errors are
   between diseases of the same crop (for example, two leaf spots on tomato).

## Use it: a leaf photo in, advice out

The evaluated model, as a tool a farmer or a field officer can use. It runs on a laptop, offline after a one-time
50 MB download, and prints a message ready to paste into WhatsApp.

```bash
pip install -e ".[advisor]"
python -m farmadvice.advisor leaf.jpg                    # English
python -m farmadvice.advisor leaf.jpg --lang ur-roman    # Roman Urdu
python -m farmadvice.advisor --examples                  # 3 test photos + a check against the exported model
```

- **The decision is the evaluated one.** The ONNX export of the 3-seed ensemble and its thresholds come from the
  same files as the browser demo (Space `MHkhan50/leaf-check`). At or above the 90% threshold the disease is named
  (right 90% of the time on the clean test set, half of the photos); above the 80% threshold it says "probably,
  confirm with an agronomist"; below, it does not name a disease and refers the photo.
- **Advice cards** for all 28 classes, in English and Roman Urdu (`src/farmadvice/advice_cards.json`): what it is
  (fungus, bacterium, virus, water mould or pest) and the first steps that need no chemical. For sprays, every card
  sends the farmer to an agronomist or a registered dealer and the product label; no product or dose is named.
- **Late blight is urgent**, even when the model is unsure between it and a milder disease (probability 0.2 or
  more), because it can destroy a field in days.
- Every message says what the model does **not** know: it has not been trained on wheat, cotton or rice.

### Fit for Pakistan: what is missing
PlantDoc covers tomato, potato, maize and pepper, which are grown in Pakistan, but not the main field crops.
Before offering this to farmers in Punjab, the next steps are: wheat rust and cotton leaf curl photos with
agronomist labels, Urdu-script and voice messages, and delivery through WhatsApp (the business agent ULAK can
carry the message).

### On WhatsApp

The same adviser answers farmers on WhatsApp through
[ULAK](https://github.com/MHKhan50/ulak-whatsapp-agent), the WhatsApp business agent: a seed or fertiliser
dealer's pack with `photo_advice: leaf` turns a farmer's leaf photo into a drafted reply in the farmer's language,
which a person at the dealer checks and sends. Nothing goes to the farmer without that approval.

## Version 2: wheat, cotton and rice (training)

Version 1 does not know the crops Punjab farmers grow most. Version 2 trains one model on PlantDoc's 13 crops plus
wheat, cotton and rice, with the same recipe (EfficientNet-B0, three seeds, the same "ask an agronomist"
thresholds), so both versions are compared on the same PlantDoc test photos. Its results will be added here once
the run has finished and been checked; until then the adviser and the demo use version 1.

| Crop | Dataset (CC BY 4.0) | Original photos | Classes |
|---|---|---|---|
| Wheat | Disease Dataset of Wheat, [doi:10.17632/5gc7hwydwg.1](https://doi.org/10.17632/5gc7hwydwg.1) | 1,603 | black point, fusarium foot rot, leaf blight, wheat blast, healthy |
| Cotton | SAR-CLD-2024, [doi:10.17632/b3jy2p6k8w.2](https://doi.org/10.17632/b3jy2p6k8w.2) | 2,137 | bacterial blight, leaf curl virus, herbicide damage, jassid damage, leaf reddening, leaf variegation, healthy |
| Rice | RiceLeafBD, [doi:10.17632/kx9rx8p2mz.1](https://doi.org/10.17632/kx9rx8p2mz.1) | 1,555 | bacterial leaf blight, brown spot, tungro virus, healthy |

Only the original photos are used: the published augmented copies are flips and rotations of the same photos and
would put one leaf in both training and test. Near-duplicate photos are removed before the 70/15/15 split, and
classes are read from folder names by fixed rules (`src/farmadvice/pkcrops.py`); folders that match no rule are
reported, not guessed. All three datasets were photographed in Bangladesh, so results on Pakistani fields still need
checking with local photos. Every new class has an advice card in English and Roman Urdu; wheat blast is always
marked urgent.

```bash
bash scripts/launch_kaggle_v2.sh       # Kaggle notebook leaf-advisor-v2-gpu (GPU T4, about 2 hours)
python3 scripts/train_v2.py leaf_v2    # or on a Mac or another GPU
```

## Run
```bash
bash scripts/run.sh            # data download, tests, CPU baseline (about 4 minutes)
```
Kaggle: notebook **"PlantDoc Field Advisory Abstention (GPU)"**, imported from
`notebooks/kaggle_plantdoc_advisory_gpu.ipynb`; GPU T4 x2, Internet on.
Output: `farmadvice_gpu_results.zip`.

## Limits
One dataset and one test split of 220 photos; several classes have fewer than five test photos; labels come from the
dataset and were not re-checked by an agronomist; the advice levels are fixed, not learned from farmer needs.

## Related work
- Singh et al. (2020). PlantDoc: a dataset for visual plant disease detection. CODS-COMAD.
- Hughes and Salathé (2015). An open access repository of images on plant health (PlantVillage). arXiv:1511.08060.
- Geifman and El-Yaniv (2017). Selective classification for deep neural networks. NeurIPS.

## Datasets, models and demos

- PlantDoc model (Hugging Face): <https://huggingface.co/MHkhan50/plantdoc-efficientnet-b0-selective-advice>
- Demo (Hugging Face Space): <https://huggingface.co/spaces/MHkhan50/leaf-check>

## Licence and citation
Code: MIT. See `CITATION.cff`. PlantDoc keeps its own licence (CC BY 4.0).

### Command line

```bash
pip install -e .
farmadvice --help
```

`farmadvice` is installed as a command; the page (`app.py` or `start.command`) works as before.


## Use it as an MCP server

MCP (Model Context Protocol) is the open standard agents and AI apps use to find and call each other's tools.
`farmadvice-mcp` (or `python -m farmadvice.mcp_server`) starts farmadvice as an MCP server over stdio, with no extra packages:
its commands become tools that MUAVİN, other agents, or any MCP client can call. Commands that serve, send, publish
or delete are not offered, so a person still takes those steps. A client configuration looks like:

```json
{"mcpServers": {"farmadvice": {"command": "farmadvice-mcp"}}}
```

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
