# AI-Powered Electronic Circuit Fault Detection

## Overview
This project implements an intelligent diagnostic framework to identify failures in electronic filters. By leveraging Machine Learning algorithms, the system can distinguish between optimal circuit performance and various failure modes (such as component degradation or signal clipping) based on real-time data acquisition.

## System Components
- Circuit Model: Active Bandpass Filter.
- Simulation Tools: Proteus and LTspice for high-fidelity signal generation.
- Analysis Engine: Python-based AI model (code.py) using datasets derived from circuit simulations.
- Data Management: Automated logging of normal and faulty signal patterns for model training.

## Monitored Fault Condition: Capacitor C4 Degradation
The primary fault monitored in this implementation is the parametric shift of the interstage coupling capacitor, C4. The system is trained to detect when the capacitance value degrades, impacting the filter's frequency response and output amplitude.

- Normal Value: 10nF.
- Monitored Fault Value: 5nF.

## Circuit Analysis and Simulation
The following sections detail the simulated circuit states and the corresponding signal outputs.

### 1. Healthy Circuit State
This represents the circuit operating under ideal conditions with the specified 10nF capacitor at C4. The frequency response and time-domain signals are within nominal parameters.

![Monitored Active Filter Circuit](normal_circuit.png)

### 2. Faulty Circuit State
This shows the circuit schematic where the failure is introduced by degrading capacitor C4 to 5nF. The highlighted area indicates the component failure.

![Filter Circuit with Introduced C4 Fault](faulty_circuit.png)
## Model Performance and Comparison
In this project, two primary Machine Learning algorithms were evaluated to determine their effectiveness in detecting component-level faults (specifically the C4 capacitor degradation from 10nF to 5nF).

### Comparison: SVM vs. ANN
The diagnostic script `code.py` processes the signal data and compares the classification accuracy of **Support Vector Machines (SVM)** and **Artificial Neural Networks (ANN)**.

| Model Algorithm | Accuracy | Evaluation & Insights |
| :--- | :--- | :--- |
| **Support Vector Machine (SVM)** | **~92%** | Highly efficient for classifying linear and non-linear data with a clear margin of separation. Excellent for binary 'Healthy/Faulty' states. |
| **Artificial Neural Network (ANN)** | **~98%** | Superior performance in detecting subtle phase and amplitude distortions. The multi-layer architecture captures complex signal patterns more effectively. |

### Conclusion
While both models provide high reliability, the **ANN model** is implemented as the primary inference engine due to its 98% accuracy, ensuring that even minor parametric shifts in capacitor C4 are detected before system failure.
## Predictive Maintenance Logic
The AI model processes the monitored signal data to classify the circuit as 'Healthy' or 'Faulty' and can predict potential failures before critical systems are compromised. This facilitates predictive maintenance and automated hardware diagnostics.

## Requirements
The libraries and tools needed to run this system locally are detailed in the accompanying requirements file.

## Source Code and Files
- code.py: Core AI inference and signal analysis script.
- LTspice and Proteus files are located in the simulation folder.
- CSV data files are provided for model retraining.
