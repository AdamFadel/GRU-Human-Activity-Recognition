# Human Activity Recognition Using GRU on MotionSense

A team project to re-implement a published Gated Recurrent Unit (GRU) model for human activity recognition and evaluate it on the MotionSense smartphone-sensor dataset. The project also includes a simple course baseline and, after the required reproduction is complete, the optional bonus tasks: model improvement and a demo application.

## Team

| Student | Main responsibility |
|---|---|
| **Adam Fadel** | Dataset exploration, preprocessing, data documentation, and repository coordination |
| **Shahd Abdelhay** | Original GRU implementation and training; modified GRU for the improvement bonus |
| **Jomana El-Saghier** | MLP baseline, model evaluation, results comparison, and demo application |

All students must understand the complete project, review one another's work, and make their own Git commits.

## Research paper

Saeed Mohsen, “Recognition of Human Activity Using GRU Deep Learning Algorithm,” *Multimedia Tools and Applications*, vol. 82, pp. 47733–47749, 2023.

- DOI: https://doi.org/10.1007/s11042-023-15571-y
- Original dataset used in the paper: WISDM
- Task: six-class human activity recognition from smartphone sensor time-series data.

The paper reports a 97.08% test accuracy on WISDM. This is a result on the paper's dataset and must not be treated as a directly comparable MotionSense result.

## New dataset: MotionSense

MotionSense is a public smartphone-sensor dataset collected from 24 participants using an iPhone 6s carried in the front pocket. It contains six activities and time-series data from device-motion sensors.

- Kaggle dataset: https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset
- Dataset paper: Mohammad Malekzadeh, Richard G. Clegg, Andrea Cavallaro, and Hamed Haddadi, “Mobile Sensor Data Anonymization,” *Proceedings of the International Conference on Internet of Things Design and Implementation (IoTDI '19)*, 2019, pp. 49–58.
- DOI: https://doi.org/10.1145/3302505.3310068

### Activities

| Dataset label | Activity |
|---|---|
| `dws` | Downstairs |
| `ups` | Upstairs |
| `sit` | Sitting |
| `std` | Standing |
| `wlk` | Walking |
| `jog` | Jogging |

### Initial feature selection

The initial experiment uses three user-acceleration features:

- `userAcceleration.x`
- `userAcceleration.y`
- `userAcceleration.z`

The dataset documentation reports a sampling frequency of 50 Hz. The project uses windows of 225 consecutive time steps, corresponding to approximately 4.5 seconds.

**Initial model input shape:** `(225, 3)`

The other nine sensor features and demographic attributes are excluded from the initial reproduction experiment.

## Initial experiment: paper-inspired GRU reproduction

The first phase reproduces the paper's two-layer GRU configuration as closely as the available paper details allow, adapted to the MotionSense input data.

| Setting | Initial configuration |
|---|---:|
| Recurrent architecture | 2 GRU layers |
| GRU units | 32 per layer |
| Input shape | `(225, 3)` |
| Number of output classes | 6 |
| Output layer | Dense with 6 units and Softmax |
| Optimizer | Adam |
| Learning rate | 0.0025 |
| Batch size | 64 |
| Epochs | 50 |
| Loss | Cross-entropy |
| Additional Dropout layers | None in the initial reproduction |

The paper reports a learning rate of 0.0025, batch size 64, and 50 epochs for its best reported configuration. The 225-step window is a project adaptation: at 50 Hz it represents approximately 4.5 seconds. It is not the paper's original input-window length. The paper does not clearly report every implementation detail, including an exact dropout value and the complete GridSearchCV search space. Missing values must not be invented or attributed to the paper.

## Experimental protocol

1. Start from the original MotionSense CSV files; do not use ready-made arrays as the source dataset.
2. Inspect the files, columns, activity labels, trial structure, and sample counts.
3. Select the three user-acceleration axes for the initial experiment.
4. Split the time-series chronologically into training, validation, and test portions, as required by the course guidelines. Document the exact split procedure and counts.
5. Create 225-step windows within the appropriate split and within a single activity/trial sequence. Do not create windows that cross split boundaries or combine different activity labels.
6. Preserve participant, trial, and time identifiers so the split and windowing can be audited.
7. Fit normalization parameters on training data only, then apply the same transformation to validation and test data.
8. Use validation data for model monitoring and model/configuration selection. Keep the test set untouched until final evaluation.
9. Train the simple MLP baseline using the same split and input examples as the GRU.
10. Fix and report random seeds and package versions.

The exact chronological split strategy, participant/trial handling, and resulting sample counts must be documented in the report. Do not claim a subject-independent evaluation unless the actual split is designed and executed that way.

## Required baseline and evaluation

A simple MLP baseline from the course will be trained on the same MotionSense split as the GRU.

For the classification task, report:

- Test accuracy
- Confusion matrix
- Per-class precision, recall, and F1-score
- Macro and weighted F1-score (additional useful summaries)
- Training and validation accuracy curves
- Training and validation loss curves

Present the paper's WISDM metrics, the reproduced GRU's MotionSense metrics, and the MLP baseline's MotionSense metrics in a comparison table. Clearly label the dataset used for every result.

## Team responsibilities

### Adam Fadel — Dataset, preprocessing, and repository coordination

**Required work**
- Download and inspect the original MotionSense dataset.
- Explore the folder structure, CSV files, 12 sensor features, and six activity labels.
- Calculate dataset size and class distribution.
- Select the three user-acceleration axes for the initial experiment.
- Check missing values and invalid records.
- Implement normalization using training-set statistics only.
- Implement chronological splitting and 225-step window generation without crossing split boundaries or activity/trial boundaries.
- Preserve labels and participant/trial/time identifiers.
- Document dataset size, classes, and training/validation/test sizes.
- Coordinate the GitHub repository structure and dataset download instructions.

**Bonus support**
- Ensure the same preprocessing and split are used for original and modified GRU comparisons.
- Help prepare consistent sensor-input preprocessing for the demo.

**Expected files and outputs**
- `src/preprocessing.py`
- `notebooks/data_exploration.ipynb`
- `notebooks/preprocessing.ipynb`
- `dataset/README.md`
- Dataset statistics and preprocessing documentation.

### Shahd Abdelhay — GRU implementation, training, and model-improvement bonus

**Required work**
- Study and document the paper's GRU architecture and hyperparameters.
- Implement the original two-layer GRU with 32 units per layer.
- Configure the model for input shape `(225, 3)` and six Softmax output classes.
- Use Adam, learning rate 0.0025, batch size 64, and 50 epochs for the initial reproduction.
- Train using the training set and monitor validation performance.
- Save the model, training history, and training/validation curves.
- Prepare the GRU architecture diagram and model description.

**Bonus: model improvement**
- Propose and implement a modification to the original GRU as a separate model.
- Select the modification and its settings using validation results only.
- Compare the modified model with the original GRU using exactly the same data split and preprocessing.
- Run each GRU model three times with different random seeds.
- Report the three individual runs and the average results for each model.
- Explain what changed and why it may have helped.
- Do not use test results to select or tune the modification.

If the team wants to claim that it beats the paper itself, both the original and modified models must also be evaluated on the paper's WISDM dataset under a clearly documented and fair protocol.

**Expected files and outputs**
- `src/model.py`
- `src/train.py`
- `src/improved_model.py` (bonus)
- Saved model checkpoints and training histories.
- Architecture diagrams and training curves.
- Three-seed experiment results and model discussion.

### Jomana El-Saghier — Baseline, evaluation, results, and demo

**Required work**
- Implement a simple MLP baseline from the course.
- Train it using the same data split and preprocessing as the GRU.
- Evaluate the GRU and MLP on the held-out test set after model selection is complete.
- Generate the confusion matrix and classification report.
- Calculate accuracy and per-class precision, recall, and F1-score.
- Prepare the required comparison table: paper results, MotionSense GRU, and MotionSense MLP.
- Compare the results and help explain differences between WISDM and MotionSense.

**Bonus: evaluation**
- Collect the original and modified GRU results from three seeds each.
- Calculate and report average performance for both models.
- Prepare comparison tables and plots showing results with and without the modification.
- Ensure the test set is used only for the final evaluation.

**Bonus: demo application**
- Build a simple application using Gradio or Streamlit.
- Load the selected trained GRU model.
- Accept a valid sensor-data window or sample file.
- Apply exactly the same feature order, windowing assumptions, and normalization used during training.
- Display the predicted activity and class probabilities.
- Include instructions for installing dependencies and launching the application.

**Expected files and outputs**
- `src/baseline.py`
- `src/evaluation.py`
- `app/app.py` (bonus)
- Confusion matrix and classification report.
- Results tables and comparison plots.
- Demo application and run instructions.

## Bonus work — after the required reproduction

Bonus tasks begin only after the original GRU, MLP baseline, and required evaluation are complete.

### Bonus 1: Improve the model

To count as the model-improvement bonus:

1. Modify the paper-inspired GRU model.
2. Compare the modified model with the original GRU on the same MotionSense data and split.
3. Choose the modification using validation-set results only.
4. Use the test set only once for final evaluation after selecting the model.
5. Run each model three times with different random seeds.
6. Report the average results for each model.
7. Explain the modification and why it may have helped, including results with and without the change.

A higher MotionSense score does not prove that the team beat the paper's WISDM result. To claim that, also run both the original and modified models on WISDM.

### Bonus 2: Simple demo application

Build a simple Gradio or Streamlit application that accepts a sensor-data window and displays the predicted activity. The application must use the same preprocessing and feature order as the trained model. Clearly state that the demo is an educational project and not a safety-critical activity monitor.

## Repository structure

The repository is expected to follow this structure as the project develops:

```text
GRU-Human-Activity-Recognition/
├── dataset/
│   └── README.md
├── notebooks/
│   ├── data_exploration.ipynb
│   └── preprocessing.ipynb
├── src/
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── improved_model.py
│   ├── baseline.py
│   └── evaluation.py
├── app/
│   └── app.py
├── results/
│   ├── original_gru/
│   ├── improved_gru/
│   ├── baseline/
│   └── figures/
├── report/
├── presentation/
├── requirements.txt
├── .gitignore
└── README.md
```

The dataset itself is not included by default. Use the Kaggle link above and document how to obtain it. Avoid committing large raw data files, personal information, checkpoints, or environment-specific files unless the team has explicitly agreed to do so.

## Report and presentation checklist

The final report must include:

1. Paper citation, task, original dataset, model, training settings, and reported results.
2. MotionSense dataset link, number of samples, classes, and training/validation/test sizes.
3. Preprocessing steps.
4. Model block diagram with layer sizes and paper/project hyperparameters.
5. One test-results table containing the paper's results, the team's GRU results, and the MLP baseline results, plus training curves.
6. Discussion of why the results differ from the paper.
7. What each team member contributed.

The presentation should cover the paper, its model and results, MotionSense, the implementation, and the comparison with the paper. Include bonus work if completed.

The cover sheet must include the faculty, course, team number, and each member's name and ID. Add student IDs and course details before submission.

## Reproducibility and academic integrity

- Fix and report random seeds.
- Record data split details and sample counts.
- Fit preprocessing transformations on training data only.
- Do not tune using the test set.
- Every student must commit their own work.
- Every student should be able to explain the entire project and make small code changes during the discussion.
- Follow the course's academic-integrity rules. In particular, the course guidelines prohibit AI tools from writing project code. AI may be used to explain concepts or errors, but the team must write and understand its own implementation.
- Do not copy code from other teams, previous years, or public notebooks and submit it as your own.

## Project status

**Current phase: Initial reproduction.**

The immediate priority is to complete the original two-layer GRU on MotionSense, the MLP baseline, and the required evaluation. The model-improvement experiments and demo application are bonus tasks to complete afterward.

## References

1. Mohsen, S. (2023). Recognition of human activity using GRU deep learning algorithm. *Multimedia Tools and Applications, 82*, 47733–47749. https://doi.org/10.1007/s11042-023-15571-y
2. Malekzadeh, M., Clegg, R. G., Cavallaro, A., & Haddadi, H. (2019). Mobile Sensor Data Anonymization. *Proceedings of the International Conference on Internet of Things Design and Implementation (IoTDI '19)*, 49–58. https://doi.org/10.1145/3302505.3310068
3. MotionSense dataset: https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset
