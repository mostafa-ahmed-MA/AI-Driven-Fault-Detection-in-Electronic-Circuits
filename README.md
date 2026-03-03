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

### 3. Faulty Output Visualization
The image below displays the time-domain signal output when the fault (C4 = 5nF) is active, showing the distortion or amplitude shift detected by the AI model.

![Distorted Output Signal (Fault Detected)](output_of_NC.png)

## Predictive Maintenance Logic
The AI model processes the monitored signal data to classify the circuit as 'Healthy' or 'Faulty' and can predict potential failures before critical systems are compromised. This facilitates predictive maintenance and automated hardware diagnostics.

## Requirements
The libraries and tools needed to run this system locally are detailed in the accompanying requirements file.

## Source Code and Files
- code.py: Core AI inference and signal analysis script.
- LTspice and Proteus files are located in the simulation folder.
- CSV data files are provided for model retraining.