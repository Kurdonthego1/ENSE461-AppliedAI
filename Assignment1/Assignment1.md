## Part A - Understanding the CSTR Process and System Dynamics

### Task1: CSTR Process Operation
-  CSTR process relies on fluid continuosuly entering the system, getting mixed and heated together then being continuously discharged.
- Primary objective is to maintain stability across the entire system.
- Each variable plays this part:
    - Coldware Valve: Actuator that physically controls the amount of cold water entering the system
    - Cold-Water Flow Rate: The actual measured rate of the cold water entering the tank.
    - Steam Valve: Controls the amount of steam supplied to heat the process fluid.
    - Temperature: The measured process temperature inside the reactor. The fluid is constantly mixed to ensure this temperature is uniform throughout the tank
    - Level: This represents the actual liquid level inside the tank, which control systems attempt to keep stable by balancing inflow and outflow.

### Task2: Process Dynamics
- Describes the interconnected nature of the system. In a CSTR, the variables do not exist in isolation and a shift in one measurement naturally influences the behavior of the others
- Examples:
    - Steam Flow Changes: If the steam valve opens further and more steam is entered in the system then the temperature will rise assuming the cold water inflow is at the same rate and does not change
    - Cold Water Flow Changes: If the cold-water valve malfunctions or breaks then the overall temperature in the reactor will drop and the amount of water in the system will rapidly rise

### Task3: Process Faults
- Defined as an abnormal operating condition where the system's behavior deviates from its expected, stable baseline. Deviations are typically caused by specific physical or mechanical failures
- Consequences of a fault are crucial as the CSTR relies on interconnected variables to maintain a stable environment
- One fault can disrupt the entire system as in
    - Heating disruptions: Steam valve malfunctions, the system will immediately experience abnormal temperature behavior, failing to heat the process fluid correctly
    - Flow and stability disruptions: If there is a disturbance in the cold-water valve, the cold-water flow rate will become unstable, can affect overall stability and water level

## Part B - Dataset Description and Data Preprocessing

### Task 4: Dataset Description
- Dataset Size: Contains approximately 1500 process samples, each row represents a single observation collected from the sensors
- Inputs are from 5 measured variables:
    - Coldwater Valve position, Steam Valve position, Level, Temperature, and Cold-Water Flow Rate (CW_Flow)
- Outputs are in binary
    - 0: Normal/No Fault.  
    - 1: Faulty Condition. 
- During Normal operation (label 0), the 5 variables are in stable ranges. A fault (label 1) will occur if there is any disturbances, malfunctions or any sensor failures

### Task 5: Data Preprocessing
The following preprocessing steps were applied before training the neural network model:

Feature-Label Separation: The input features (X) consisting of the 5 process variables were separated from the output labels (y) containing the binary fault indicator. This step is necessary to define the model's input-output relationship for supervised learning.

Train-Test Split: The dataset was divided into a training set (80%, 1200 samples) and a testing set (20%, 300 samples) using stratified sampling to maintain the same class proportions in both subsets. The stratified split ensures that both sets contain representative examples of both normal and faulty conditions, preventing biased evaluation.

Feature Scaling (StandardScaler): StandardScaler normalization was applied to transform each feature to have zero mean and unit variance. This preprocessing step is critical for neural network training because neural networks use gradient-based optimization, and features with different scales can cause the gradient descent to converge slowly or oscillate. The scaler was fitted only on the training data and then applied to both training and testing data to prevent data leakage from the test set into the training process.

|Preprocessing Step|Details|
|---|---|
|Feature Separation|5 input features (X) and 1 output label (y)|
|Train-Test Split|80/20 split: 1200 training, 300 testing (stratified)|
|Feature Scaling|StandardScaler (zero mean, unit variance)|

## Part C - Neural Network Model Development

### Task 6 - Neural Network Model Design
- For this assignment a feed-forward neural network (MLPClassifier from scikit-learn) was built for binary classification. The architecture has an input layer with 5 neurons, three hidden layers with 128, 64, and 32 neurons using ReLU activation, and an output layer with logistic (sigmoid) activation for binary classification.

### Task 7 - Architecture and Hyperparameter Justification

|Parameter|Value|Justification|
|---|---|---|
|Input Neurons|5|One per process variable|
|Hidden Layer 1|128 neurons, ReLU|Extract low-level features|
|Hidden Layer 2|64 neurons, ReLU| Learn intermediate patterns|
|Hidden Layer 3|32 neurons, ReLU|Compress for classification|
|Output|Logistic(Sigmoid)|Binary Probability output|
|Optimizer|Adam|Adaptive learning rate, fast convergence|
|Learning Rate|0.001(adaptive)|Standard starting rate|
|Batch size|16|small batches improve generalization|
|Max epochs|500|enough iterations to converge|
|Early Stopping|Patience = 30|Prevents overfitting|
|Regularization|L2, alpha = 0.0001|Weight decay to prevent overfitting|

- The decreasing layer sizes (128 → 64 → 32) create a funnel that forces the network to compress learned features. ReLU was chosen because it avoids the vanishing gradient problem. Adam adjusts learning rates per-parameter for stable convergence. Early stopping monitors validation performance and stops training when it plateaus.

### Task 8 - Training Results
- The model completed training after 130 epochs. training loss decreased over time converging to 0.097. The best validation accuracy I had gotten was 85%

![Figure 5](fig5_training_curves.png)
![Figure 6](fig6_learning_performance.png)

### Task 9 - Test Set Predictions

The trained model was used to classify the 300 test samples. Each sample receives a probability score between 0 and 1, converted to a binary label using a 0.5 threshold. Figure 9 shows clear separation between the classes, with some overlap near the threshold explaining the classification errors.

![Figure 9](fig9_prediction_distribution.png)

## Part D - Model Evaluation

### Task 10 - Classification Performance Metrics
|Metric|Score|
|---|---|
|Test Accuracy|81.33%|
|Test Precision|71.15%|
|Test Recall|74.00%|
|Test F1-Store|72.55%|

The model classified 244 out of 300 samples and has a precision of 71.15% so 71% of the faults are real and the recall shows that the model detected 74% of the actual faults

![Figure 8](fig8_metrics_bar.png)

### Task 11: Confusion Matrix Analysis

|Category|Count|Meaning|
|---|---|---|
|True Negatives (TN)
|170|Normal correctly classified as Normal|
False Positives (FP)|30|Normal wrongly classified as Faulty (false alarms)
|False Negatives (FN)|26|Faulty wrongly classified as Normal (missed faults)|
|True Positives (TP)|74|Faulty correctly classified as Faulty|

The 26 false negatives are the most dangerous — these are real faults the model missed. In industry, missed faults can cause equipment damage or safety incidents. The 30 false positives cause unnecessary shutdowns but are less dangerous.

![Figure 7](fig7_confusion_matrix.png)

### Task 12 - Importance of Metrics in Industrial Fault Diagnosis
- Accuracy alone is not a reliable metric here because the dataset is imbalanced. A model predicting everything as normal would still achieve 66.7% accuracy while detecting zero faults, making accuracy misleading on its own.
- Precision measures how reliable fault alarms are, reducing unnecessary shutdowns when high. Recall measures what proportion of actual faults are detected and is the most critical metric in safety-critical systems, since a missed fault can lead to equipment damage or safety hazards. The F1-score balances both, penalising models that sacrifice one for the other, and gives the most complete picture of classification performance in an industrial context.

## Part E - Result Analysis and Discussion
### Task 13 - Overall Performance Analysis
- The model achieved 81.33% accuracy and detected 74% of actual faults, with stable training behaviour and no significant overfitting. The predicted probability distribution shows clear separation between classes, confirming the model learned meaningful patterns from the process data.
- The main limitation is the 2:1 class imbalance, which contributed to 26 missed faults. Some features also overlap between normal and faulty classes, making certain conditions difficult to classify. In a real CSTR system, these missed faults could cause equipment damage or safety incidents. Performance could be improved through SMOTE oversampling, additional engineered features, or a lower classification threshold to prioritise recall.

### Task 14 - Conclusion
- This assignment demonstrated a neural network classifier for CSTR fault detection using five process variables. The model achieved 81.33% accuracy, 74% recall, and a 72.55% F1-score, showing that neural networks can effectively learn relationships between process measurements and fault conditions. 
- While results are promising, improvements in class balancing and feature engineering would be needed before real-world deployment. Overall, neural networks show strong potential as part of industrial fault monitoring systems.