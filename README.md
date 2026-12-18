# How much does subject overlap change MRI classification scores?

Aira Jethani · FAU Pattern Recognition Lab internship exercise

On the same pool of 10,695 MRI slices, subject accuracy fell from **99.71% to 78.85%** when I held out entire people. In the random image split, every test subject also appeared in training. Only the subject split evaluates new people.

## Leakage audit

| Test metric | A · random images | B · held-out subjects | A − B |
|---|---:|---:|---:|
| Slice accuracy | 98.32% | 72.33% | 25.99 points |
| Slice macro F1 | 0.9763 | 0.5146 | 0.4617 |
| Subject accuracy | 99.71% | 78.85% | 20.86 points |
| Subject macro F1 | 0.9965 | 0.6388 | 0.3577 |

I averaged test-slice probabilities per person before choosing a class. A had 1,605 slices from 345 people. B had 1,612 slices from 52 people, with 31 per person. A also trained on more distinct people. These differences limit how much of the gap I can attribute to memorisation alone.

B got 41 of 52 subjects right. Always predicting Non Demented would get 40 right. Macro F1 gives each class equal weight. Only three test subjects had Mild Dementia. The [95% intervals](results/confidence_intervals.csv) use 2,000 bootstrap samples of subjects within classes and exclude variation across training runs.

## Reproduce on Kaggle

1. Import [Task 1](notebooks/OASIS_Task1.ipynb) and attach [Ninad Aithal’s OASIS Alzheimer's Detection](https://www.kaggle.com/datasets/ninadaithal/imagesoasis). For a fresh run set **TRAIN = True** in the first code cell, enable GPU and internet for pretrained weights, and run all cells. The default False is for replay with the author's original extracted five-epoch archive, which is excluded from this repository.
2. Save the full B_seed0_rotationFalse_* output folder including latest.pth, and test_B.csv from /kaggle/working. Keep both from the same run. OASIS_Final_Results.zip contains the prediction tables and metrics, while the model folder is separate.
3. Import [Tasks 2 and 3](notebooks/OASIS_Tasks_2_3.ipynb). Attach the images, one B model folder and one matching test_B.csv as Kaggle inputs. Run all cells on CPU. The notebook creates OASIS_Task2.zip and OASIS_Task3.zip.
4. Compare aggregate outputs with [results](results). Fresh runs sort filenames before splitting. The original runs used filesystem order, so even with seed 0, membership and scores may differ. For the original split, check 345 overlapping train/test subjects in A and zero in B.

The notebooks use Python with PyTorch, torchvision, Pillow, pandas, NumPy, scikit-learn, Matplotlib and tqdm. The repository omits MRI images, individual predictions and weights.

## Decisions and limitations

I excluded Moderate Dementia because its two subjects could not populate three disjoint sets. A full-data pilot took 46 minutes for one epoch. I switched to MR1, mpr-2 and every second index from 100 through 160 because all 345 remaining subjects had those slices. This gave each person equal representation and reduced computation.

Both protocols used stratified 70/15/15 splits, an ImageNet-pretrained ResNet-18, 224 × 224 input, batch size 64, AdamW at 0.0001, inverse-frequency training weights and no rotation. I compared epoch five for equal training budgets. B's validation macro F1 peaked at epoch one, so later overfitting may widen the gap.

## Slice position and border sensitivity

![Accuracy and macro F1 across 31 slice positions](results/slice_position_B.png)

Indices 136 and 138 tied at 41/52 correct. The same 52 people appear at every index. These exploratory peaks cannot establish an anatomical biomarker.

[Grad-CAM](results/attribution_analysis.png) targeted the Mild Dementia score across all classes. I excluded 205 zero maps from attribution fractions. The outer 10% on each edge covered 35.43% of pixels and received 42.31% of mean attribution.

Masking 5% and 10% along each edge reduced subject accuracy to 37/52 and 36/52. Neither mask corrected an original error. The masks can remove anatomy and introduce sharp edges, so the experiment shows sensitivity to border changes without proving a background shortcut.

## AI use and sources

I used ChatGPT for coding, debugging, checking metrics and drafting documentation. An AI-assisted cleanup left a class-weight preview dependent on train_B when training was disabled. I removed the preview and kept weight calculation inside training. The reported results come from the original runs.

- FAU Pattern Recognition Lab, OASIS-1 dementia staging starter notebook, supplied with the assignment.
- [Kaggle dataset](https://www.kaggle.com/datasets/ninadaithal/imagesoasis)
- [He et al., Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) and [Torchvision ResNet-18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [Selvaraju et al., Grad-CAM](https://arxiv.org/abs/1610.02391)
