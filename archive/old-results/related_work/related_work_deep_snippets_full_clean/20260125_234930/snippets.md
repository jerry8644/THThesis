# Related-work deep snippets (fast scan)

- run_dir: `/Users/jerry/Desktop/THThesis/results/related_work_deep_snippets_full_clean/20260125_234930`

## 2.pdf
- doi: `10.3390/app152211974`
- year_guess: `2025`

**Keyword snippets**
- https://doi.org/10.3390/ / app152211974 / Copyright: © 2025 by the authors. / Licensee MDPI, Basel, Switzerland. / This article is an open access article
- inertial measurements unit (IMU) datasets (WISDM, PAMAP2, KU-HAR, mHealth, OP- / PORTUNITY, RWHAR) were harmonized within a unified deep learning pipeline. Models / were pretrained on unlabeled windows using contrastive SSL with sensor-aware augmen- / tations, then fine-tuned with varying label fractions. Experiments systematically assessed / included (1) pretraining scale, (2) label efficiency, (3) augmentation contributions, (4) de-
- tations, then fine-tuned with varying label fractions. Experiments systematically assessed / included (1) pretraining scale, (2) label efficiency, (3) augmentation contributions, (4) de- / vice/placement shifts, (5) sampling-rate sensitivity, and (6) backbone comparisons (CNN, / TCN, BiLSTM, Transformer). Results: SSL consistently outperformed supervised baselines. / Pretraining yielded accuracy gains of ∆F1 +0.08–0.15 and reduced stride-time error by −8
- included (1) pretraining scale, (2) label efficiency, (3) augmentation contributions, (4) de- / vice/placement shifts, (5) sampling-rate sensitivity, and (6) backbone comparisons (CNN, / TCN, BiLSTM, Transformer). Results: SSL consistently outperformed supervised baselines. / Pretraining yielded accuracy gains of ∆F1 +0.08–0.15 and reduced stride-time error by −8 / to −12 ms. SSL cut label needs by up to 95%, achieving competitive performance with only
- vice/placement shifts, (5) sampling-rate sensitivity, and (6) backbone comparisons (CNN, / TCN, BiLSTM, Transformer). Results: SSL consistently outperformed supervised baselines. / Pretraining yielded accuracy gains of ∆F1 +0.08–0.15 and reduced stride-time error by −8 / to −12 ms. SSL cut label needs by up to 95%, achieving competitive performance with only / 5–10% labeled data. Sensor-aware augmentations, particularly axis-swap and drift, drove
- to −12 ms. SSL cut label needs by up to 95%, achieving competitive performance with only / 5–10% labeled data. Sensor-aware augmentations, particularly axis-swap and drift, drove / the strongest transfer gains. Robustness was maintained across sampling rates (25–100 Hz) / and device/placement shifts. CNNs and TCNs offered the best efficiency–accuracy trade- / offs, while Transformers delivered the highest accuracy at greater cost. Conclusions: This
- 5–10% labeled data. Sensor-aware augmentations, particularly axis-swap and drift, drove / the strongest transfer gains. Robustness was maintained across sampling rates (25–100 Hz) / and device/placement shifts. CNNs and TCNs offered the best efficiency–accuracy trade- / offs, while Transformers delivered the highest accuracy at greater cost. Conclusions: This / computational analysis across six datasets shows SSL enhances gait event detection with
- the strongest transfer gains. Robustness was maintained across sampling rates (25–100 Hz) / and device/placement shifts. CNNs and TCNs offered the best efficiency–accuracy trade- / offs, while Transformers delivered the highest accuracy at greater cost. Conclusions: This / computational analysis across six datasets shows SSL enhances gait event detection with / improved accuracy, efficiency, and robustness under minimal supervision, establishing a
- offs, while Transformers delivered the highest accuracy at greater cost. Conclusions: This / computational analysis across six datasets shows SSL enhances gait event detection with / improved accuracy, efficiency, and robustness under minimal supervision, establishing a / scalable framework for human performance and sports medicine in clinical and mobile / health applications.
- sible and scalable means to perform gait analysis outside specialized laboratories. How- / ever, models trained on a single dataset or device often degrade when applied to new / sensing conditions. Differences in sampling rates, sensor placements, mounting orienta- / tions, and participant populations introduce domain shifts that reduce accuracy and limit / clinical utility.
- ever, models trained on a single dataset or device often degrade when applied to new / sensing conditions. Differences in sampling rates, sensor placements, mounting orienta- / tions, and participant populations introduce domain shifts that reduce accuracy and limit / clinical utility. / Self-supervised learning (SSL) has emerged as a promising strategy to address these
- tablishes reproducible cross-dataset transfer protocols. Within this context, we formulated / the following working hypotheses: / H1. Self-supervised pretraining on heterogeneous, unlabelled IMU windows will produce device- / and placement-invariant representations that improve out-of-domain event detection compared to / fully supervised baselines.
- and placement-invariant representations that improve out-of-domain event detection compared to / fully supervised baselines. / H2. Minimal labelled data (≈5–10% of windows) will be sufficient to reach or exceed the perfor- / mance of fully supervised training, demonstrating label efficiency. / H3. Sensor-aware augmentations (axis-swap, drift, jitter, time-warp) will provide measurable gains
- in transferability, with axis-swap and drift expected to contribute most strongly. / H4. Self-supervised pretraining will yield device- and placement-invariant representations, main- / taining accuracy and timing precision across heterogeneous sensor placements and / smartphone models. / H5. Representations will remain robust across a wide range of sampling rates (25–100 Hz),
- taining accuracy and timing precision across heterogeneous sensor placements and / smartphone models. / H5. Representations will remain robust across a wide range of sampling rates (25–100 Hz), / ensuring portability to commodity smartphones with diverse hardware specifications. / H6. Performance gains from self-supervised pretraining will generalize across distinct backbone
- ensuring portability to commodity smartphones with diverse hardware specifications. / H6. Performance gains from self-supervised pretraining will generalize across distinct backbone / architectures (CNN, TCN, BiLSTM, Transformer), with Transformers yielding the highest absolute / accuracy, while CNNs and TCNs provide more efficient trade-offs between speed and memory. / Literature review—Gait is widely recognized as a fundamental indicator of human
- H6. Performance gains from self-supervised pretraining will generalize across distinct backbone / architectures (CNN, TCN, BiLSTM, Transformer), with Transformers yielding the highest absolute / accuracy, while CNNs and TCNs provide more efficient trade-offs between speed and memory. / Literature review—Gait is widely recognized as a fundamental indicator of human / health, providing insights into neurological integrity, musculoskeletal coordination, anover-
- in older adults. Consequently, robust gait monitoring is increasingly regarded as a corner- / stone of preventive healthcare and rehabilitation [1,2]. / Traditional gait analysis relies on motion capture systems, instrumented walkways, / or force plates—technologies that, while precise, are expensive and limited to laboratory
- stone of preventive healthcare and rehabilitation [1,2]. / Traditional gait analysis relies on motion capture systems, instrumented walkways, / or force plates—technologies that, while precise, are expensive and limited to laboratory
- ded in smartphones, provide an affordable, scalable, and ubiquitous alternative. This / accessibility has driven significant interest in developing algorithms capable of detecting / gait events and deriving temporal parameters directly from accelerometer and gyroscope / data [3–6]. In parallel, other wearable technologies have progressed beyond inertial sens- / ing. Smart photonic wristbands for pulse-wave monitoring, optical fiber–based strain

**Number snippets (context)**
- 12ms … the strongest transfer gain
- 100Hz … computational
- 100Hz … architectur
- 50ms … Datase
- 50Hz … to reduce subject leakage. We est
- 1.5s … Windows—data were segmented in windows
- 3.2s … duration ≈ 1.0–1.2 s). This window length balances temporal resolution with compu-
- 50Hz … tational efficiency.
- 1.2s … Leakag
- 1.1s … session,
- 50ms … in PAMAP2, footswitch signals in O
- 5Hz … on the validation split of th
- 100Hz … drift, jitter, time-warp). Fine-tuning added classification
- 3.2s … h
- 6ms … 12 GB RAM) yielded average inference times below 60 ms per window, e
- 15ms … to ne
- 3.2s … to near-real-time operation (
- 60ms … mobile
- 0.1s … We designed a series of experi
- 100Hz … E6—Backbone comparison. Finally, CNN and Transformer backbon
- 10ms … and −12 ms MAE (95% CI [8, 17]) relative to superv
- 12ms … As illustrated in Figur
- 8ms … while at 50% and 100% no meaningful diffe
- 8ms … similar penalty, with +10 ms increase in MAE, +7 extra epochs, an
- 10ms … d p-Va

**Count snippets (context)**
- N = 124 … (95% CI

## 3.pdf
- doi: `10.3390/s25206463Copyright`
- year_guess: `2025`

**Keyword snippets**
- IMU Sensor. Sensors 2025, 25, 6463. / https://doi.org/10.3390/s25206463 / Copyright: © 2025 by the authors. / Licensee MDPI, Basel, Switzerland. / This article is an open access article
- 1 Institute for Medical Informatics, University of Lübeck, 23562 Lübeck, Germany; / roland.stenger@uni-luebeck.de (R.S.) / 2 Group Assistance Systems and Medical Device Technology, Department of Health Services Research, / Carl von Ossietzky University Oldenburg, 26129 Oldenburg, Germany / 3 Section for Clinical Research IT (SKFIT), Institute of Medical Biometry and Statistics, University of Lübeck,
- assessed using a dataset comprising 17,643 recorded steps from 69 subjects, who performed / a total of 3588 walks, each covering approximately 4 m. Results indicate that the Convolu- / tional Neural Network (CNN)-based algorithm outperforms the long short-term memory / (LSTM) method, achieving a detection accuracy of 98.94% for heel strikes (HS) and 98.65% / for toe-offs (TO), with a mean error (ME) of 0.09 ± 4.69 cm in estimating step lengths.
- a total of 3588 walks, each covering approximately 4 m. Results indicate that the Convolu- / tional Neural Network (CNN)-based algorithm outperforms the long short-term memory / (LSTM) method, achieving a detection accuracy of 98.94% for heel strikes (HS) and 98.65% / for toe-offs (TO), with a mean error (ME) of 0.09 ± 4.69 cm in estimating step lengths. / Keywords: biomedical computing; biomedical signal processing; inertial sensors; wearable
- Gait analysis enables the identification of age-related musculoskeletal diseases and / neurological movement disorders, while supporting the quantification of disease pro- / gression. For instance, gait patterns characterized by shuffled, small steps or lower gait / velocities are associated with an increased risk of falling [ 1]. A previous study demon- / strated a correlation, with confidence coefficients ranging from 0.595 to 0.798, between gait
- velocities are associated with an increased risk of falling [ 1]. A previous study demon- / strated a correlation, with confidence coefficients ranging from 0.595 to 0.798, between gait / velocity, step and stride length, and the Berg Balance Scale [2]. Moreover, it has been shown / that gait consistency and variability differ in individuals who fell within a 3-day study / phase compared with healthy controls [3]. Another study indicated that gait velocity is
- recognize such patterns as early as possible. Nonetheless, regular in-person screenings / by specialists are often deemed impractical due to limited healthcare resources, patient / discomfort, and lack of acceptance stemming from long travel distances, time constraints, / or belief in their own health [7]. / Gait analysis systems, such as floor-based gait tracking [8,9] and camera-based systems
- Gait analysis systems, such as floor-based gait tracking [8,9] and camera-based systems / utilizing 3D or RGB cameras—with or without markers [10–13]—are valuable tools for esti- / mating spatio-temporal gait parameters, including step length, velocity, and swing/stance / time. However, these systems are typically confined to specific research settings due to / their requirement for complex room setups. This includes sensor carpet implementation
- tance of clinically grounded, standardized techniques. / In this work, we investigate gait event detection and parameter estimation using data / from a single waist-worn IMU. We compare ML approaches including CNN and LSTM / Seq2Seq models against GAITRite ® reference data. We further introduce an improved / evaluation method using dynamic event-centered segmentation and demonstrate that
- studies with waist-level sensors have predominantly focused on event timing, we extend / this by demonstrating that a single waist-mounted IMU can reliably estimate temporal, / spatial, and spatio-temporal gait parameters. This contribution broadens the scope of / waist-worn IMUs and supports their use as a practical tool for everyday gait analysis. / 2. Related Work
- location, selected in the majority of cases [ 22]. Evaluations highlight a sensor position / trade-off; lower-limb placements (foot/shank) yield the most accurate detection of HS / and TO events and better estimates of stance and swing times, whereas trunk/waist / sensors are more practical to wear but can lead to reduced precision in these measures [24]. / Cross-cohort tests further show that performance, particularly variability and asymmetry
- trade-off; lower-limb placements (foot/shank) yield the most accurate detection of HS / and TO events and better estimates of stance and swing times, whereas trunk/waist / sensors are more practical to wear but can lead to reduced precision in these measures [24]. / Cross-cohort tests further show that performance, particularly variability and asymmetry / measures, is sensitive to sensor location and recording context (e.g., indoor vs. outdoor
- neurodegenerative diseases such as Alzheimer’s disease, PD, Multiple Sclerosis (MS), / and Amyotrophic Lateral Sclerosis (ALS) [ 26]. More recently, deep learning methods / such as CNNs and LSTMs have emerged, offering strong performance when sufficient / training data are available, while instance-based and tree-based methods remain useful for / smaller datasets.
- and Amyotrophic Lateral Sclerosis (ALS) [ 26]. More recently, deep learning methods / such as CNNs and LSTMs have emerged, offering strong performance when sufficient / training data are available, while instance-based and tree-based methods remain useful for / smaller datasets. / Rule-based techniques, typically relying on thresholds or peak detection, are still
- estimation and the calculation of additional gait parameters, which, in combination with / the gait event detection approach, form a two-stage algorithm. Finally, the evaluation / methods and performance metrics for the algorithms are presented. We chose CNN and / LSTM Seq2Seq architectures because they are widely established baselines for time-series / and wearable-sensor modeling, including human activity and gait from IMUs. Prior work
- the gait event detection approach, form a two-stage algorithm. Finally, the evaluation / methods and performance metrics for the algorithms are presented. We chose CNN and / LSTM Seq2Seq architectures because they are widely established baselines for time-series / and wearable-sensor modeling, including human activity and gait from IMUs. Prior work / shows CNN/LSTM as standard, high-performing choices in time-series reviews and in
- LSTM Seq2Seq architectures because they are widely established baselines for time-series / and wearable-sensor modeling, including human activity and gait from IMUs. Prior work / shows CNN/LSTM as standard, high-performing choices in time-series reviews and in / wearable sensing/HAR and gait estimation specifically [27–33]. / 3.1. Dataset
- sensor that was integrated into a waist-worn Humotion sensor belt, positioned between / the L3 and L5 lumbar vertebrae [2,34,35]. This IMU sensor includes a triaxial accelerometer, / gyroscope, and magnetometer, with data sampled at 100 Hz. The placement and orientation / of the sensor were adjusted according to the hip circumference of each participant to ensure / stability and uniformity, crucial for accurate gait recording (see Figure 1 for a schematic
- a self-chosen fast pace. Each walk was followed by short rest breaks. The walking speed / conditions were not randomized across participants [34]. / The raw triaxial accelerometer and gyroscope signals from the waist-worn IMU were / normalized channel-wise to zero mean and unit variance. Magnetometer data were not / considered, since the aim was to use a purely body-centered representation without incor-
- considered, since the aim was to use a purely body-centered representation without incor- / porating global information. Step lengths were obtained from GAITRite® as the Euclidean / distance between consecutive HS positions. IMU and GAITRite streams were synchronized / by estimating a constant time offset and shifting the IMU series accordingly. The raw IMU / signals were used without additional filtering or transformation, apart from synchroniza-

**Number snippets (context)**
- 100Hz … stability and uniformity, crucial for accurate gait recording (see Fi
- 2.64s … exceeded 150% of the median step time for that walk, which led to the r
- 1ms … sensor placement across studies. Shank- and foot-mounted sensors capture mor
- 31ms … limb motion with
- 2.64s … in real time. In the initial phase, a minimum of 2.
- 2.64s … It is also possible to combine several sensors. In our case, we used one
- 2.6s … sensor placement. Finally, the current event detection is restricted to HS and TO, while othe

**Count snippets (context)**
- 69 subjects … tional Neural Network (CNN)-based algorithm outperforms the long short-term memory
- 69 subjects … (standard deviation (SD) = 24; range: 21–82 years), of whom
- N = 264 … as the input segment, but with a single ch
- N = 69 … Steps per walk 4.6 (1.2)
- N = 3588 … Stance time [ms] 161 (37) 2
- 7100
Steps … Caden
- 12
Steps … Cadence [1/min] 105.7 (11.2) 81.0/146
- N = 17 … Speed

## 4.pdf
- doi: `10.1109/TNSRE.2025.3596319algorithmsareoptimizedforregularhorizontalground.However`
- year_guess: `2025`

**Keyword snippets**
- reference. Nine different algorithms were applied to the / data, and their performance was analyzed in terms of / precision, recall, F1-score, and detection error. The perfor- / mance scores of the different algorithms were compared / across conditions. Results: In general, the results show
- algorithms are optimized for regular horizontal ground. / However, one method (Paraschiv-Ionescu) showed superior / performance, achieving near-perfect F1-scores (close to 1) / across most conditions. Conclusion: This study compares / IMU-based gait event detection algorithms on irregular
- of lower and upper limbs to propel the body forward / while maintaining stable support [1], [2]. It is characterized / by a repetitive cycle, typically divided into stance and swing / phases [3]. Gait analysis is used to understand the mechanics / of human locomotion and, in clinical settings, it is essential
- instrumented sensors, making the analysis more objective and / reliable [5]. Instrumented gait analysis often utilizes optoelec- / tronic three-dimensional (3D) motion capture systems, which / are considered the gold standard for detailed biomechanical / studies due to their precision and sensitivity [6]. As an alter-
- reliable [5]. Instrumented gait analysis often utilizes optoelec- / tronic three-dimensional (3D) motion capture systems, which / are considered the gold standard for detailed biomechanical / studies due to their precision and sensitivity [6]. As an alter- / native, Inertial Measurement Units (IMUs) are increasingly
- tronic three-dimensional (3D) motion capture systems, which / are considered the gold standard for detailed biomechanical / studies due to their precision and sensitivity [6]. As an alter- / native, Inertial Measurement Units (IMUs) are increasingly / being adopted. Although they do not offer the same level of
- native, Inertial Measurement Units (IMUs) are increasingly / being adopted. Although they do not offer the same level of / precision as optoelectronic systems, IMUs can describe gait / function without the high costs and stringent requirements / of their counterparts. This makes them an excellent option
- tioning, data used, and computational approaches on algorithm / performance [26]. They concluded that detection error was / proportional to the sensor’s distance from the contact point / and found that angular velocity-based algorithms exhibited / less error dispersion than those based on acceleration. In 2021,
- We performed a literature search to identify the most rele- / vant IMU-based algorithms for event detection. We used the / keywords “gait events”, “heel strike”, “gait event detection”, / and “IMU”, which resulted in approximately 100 papers. / Methods requiring training on private datasets were excluded.
- in the angular velocity of the shank, similar to the Gouwanda / algorithm. The second algorithm ( ja2) uses the ankle joint / angle to define the search windows based on the dorsiflexion / angle and combines this with the foot’s vertical acceleration. / Mobilised-D algorithms (pvi – shi – lee): The Lee ( lee)
- Fig. 1. Name and location of the markers and IMUs on the participant’s / body. Solid blue circles represent the markers of the optoelectronic / motion capture system. The solid rectangles in orange represent the / IMU configuration. The IMUs are labelled in black and the segments / extracted from the devices in the post-processing step are labelled in
- ence code 218/2022). The experiments were conducted at the / EUROBENCH Facility [39], located at Los Madroños Hospital / in Brunete, Spain. Fourteen motion capture cameras (Vero 2.2, / Vicon, United States) recorded the kinematics of 43 reflective / markers placed on anatomical landmarks on subjects’ bodies.
- EUROBENCH Facility [39], located at Los Madroños Hospital / in Brunete, Spain. Fourteen motion capture cameras (Vero 2.2, / Vicon, United States) recorded the kinematics of 43 reflective / markers placed on anatomical landmarks on subjects’ bodies. / Seventeen MTw Awinda IMUs sensors (Xsens, Netherlands)
- markers placed on anatomical landmarks on subjects’ bodies. / Seventeen MTw Awinda IMUs sensors (Xsens, Netherlands) / captured accelerometer, gyroscope and magnetometer data / from body segments. Both systems were synchronized using / start and end trigger signals generated by the Vicon LockLab
- captured accelerometer, gyroscope and magnetometer data / from body segments. Both systems were synchronized using / start and end trigger signals generated by the Vicon LockLab / unit. The sampling frequencies were 100 Hz and 60 Hz for / the optoelectronic and IMU systems respectively.
- from body segments. Both systems were synchronized using / start and end trigger signals generated by the Vicon LockLab / unit. The sampling frequencies were 100 Hz and 60 Hz for / the optoelectronic and IMU systems respectively. / The marker-based reconstruction used the Plug-in Gait
- The ground truth values for the ICs were identified manually / from the foot trajectories estimated from the optoelectronic / system. Automatic gait event detection from the Vicon soft- / ware was not used for this purpose, as it proved insufficiently / robust on irregular terrains.
- pared with the ground truth ICs and classified as true positives / (TP), false positives (FP), and false negatives (FN), based on / the accuracy of the detected event. An event was considered / a TP if it fell within a predefined time window of the actual / event; otherwise, it was classified as a FP. If a real event was
- (TP), false positives (FP), and false negatives (FN), based on / the accuracy of the detected event. An event was considered / a TP if it fell within a predefined time window of the actual / event; otherwise, it was classified as a FP. If a real event was / not detected by the algorithm, the event was considered a FN.
- to their significantly higher volume compared to TP, FP, and / FN, consistently with other similar studies [46]. / Performance was measured using precision, recall, and the / F1-score, as they can be calculated independently of false / negatives. These metrics were calculated using Equations (1),

**Number snippets (context)**
- 100Hz … additional marke
- 60Hz … additional markers on the f
- 6.17ms … projec
- 40ms … project [28]. Detected events for each algorithm wer
- 300ms … “neutral” window
- 150ms … “neutral” window of 300ms, as
- 300ms … either the previous or the following step.
- 600ms … pre
- 7ms … smallest erro
- 18ms … In MatDn, the most accurate method is ja1 (−19ms) whil
- 19ms … M
- 4ms … MatUp,
- 19ms … MatUp, Terr
- 15ms … MatUp, Terr and TerrUp
- 3ms … The meth
- 8ms … The methods that
- 19ms … the first to detec
- 2ms … of 122ms, 127ms, 108ms and 120 ms respec
- 10ms … of 122ms, 127ms, 108ms and 120 ms respectively
- 4ms … of 122ms, 127ms, 108ms and 120 ms respectively. Zij is t
- 122ms … in Mat, 124ms in Mat
- 127ms … in Mat, 124ms in MatDn, 73m
- 108ms … in Mat, 124ms in MatDn, 73ms in Ma
- 120ms … in Mat, 124ms in MatDn, 73ms in MatUp, 116ms
- 107ms … and TerrUp, and zi

**Count snippets (context)**
- 400 strides … this does not necessarily limit the evaluation

## 6.pdf
- doi: `10.3390/s25247652Copyright`
- year_guess: `2025`

**Keyword snippets**
- Citation: Zampier, V .C.; Simonsen, / M.B.; Barbieri, F.A.; Oliveira, A.S. / Accuracy and Inter-Subject Variability / of Gait Event Detection Methods / Based on Optical and Inertial Motion
- Capture. Sensors 2025, 25, 7652. / https://doi.org/10.3390/s25247652 / Copyright: © 2025 by the authors. / Licensee MDPI, Basel, Switzerland. / This article is an open access article
- licenses/by/4.0/). / Article / Accuracy and Inter-Subject Variability of Gait Event Detection / Methods Based on Optical and Inertial Motion Capture / Vinicius Cavassano Zampier 1
- Article / Accuracy and Inter-Subject Variability of Gait Event Detection / Methods Based on Optical and Inertial Motion Capture / Vinicius Cavassano Zampier 1 / , Morten Bilde Simonsen 2
- * Correspondence: oliveira@mp.aau.dk / Highlights / Optical motion capture (OMC) methods outperformed inertial measurement units (IMUs) / in the accurate detection of gait events. IMU-based methods exhibited higher intra-subject / variability to detect heel strike and toe-off events compared with OMC and ground reaction
- Optical motion capture (OMC) methods outperformed inertial measurement units (IMUs) / in the accurate detection of gait events. IMU-based methods exhibited higher intra-subject / variability to detect heel strike and toe-off events compared with OMC and ground reaction / force data. / What are the main findings?
- force data. / What are the main findings? / • OMC-based methods (OMC1 and OMC2) showed lower estimation errors (RMSE and / Range) for heel strike and toe-off detection compared with IMU-based methods (IMU1 / and IMU2).
- What are the main findings? / • OMC-based methods (OMC1 and OMC2) showed lower estimation errors (RMSE and / Range) for heel strike and toe-off detection compared with IMU-based methods (IMU1 / and IMU2). / • IMU methods presented a higher intra-subject coefficient of variation (CoV) when
- and IMU2). / • IMU methods presented a higher intra-subject coefficient of variation (CoV) when / used to calculate stance phase durations, indicating greater variability. / What are the implications of the main findings? / • OMC remains the preferred choice for applications requiring high temporal accuracy,
- used to calculate stance phase durations, indicating greater variability. / What are the implications of the main findings? / • OMC remains the preferred choice for applications requiring high temporal accuracy, / such as synchronization with EMG or EEG, despite the portability advantagesof IMUs. / • The higher intra-subject variability of IMU-based event detection methods may limit
- biological signals. / Abstract / Gait events (instant of heel strikes and instant of toe-offs) are essential for extracting spa- / tiotemporal parameters and segmenting biological signals (electromyography (EMG) and / electroencephalography (EEG)) based on gait cycle. While force platforms and optical
- tiotemporal parameters and segmenting biological signals (electromyography (EMG) and / electroencephalography (EEG)) based on gait cycle. While force platforms and optical / motion capture (OMC) are ideal for identifying GE, inertial measurement units (IMUs) are / more applicable. This study compared the accuracy and variability from IMU- and OMC- / based gait event detection methods compared with gold-standard ground reaction force
- electroencephalography (EEG)) based on gait cycle. While force platforms and optical / motion capture (OMC) are ideal for identifying GE, inertial measurement units (IMUs) are / more applicable. This study compared the accuracy and variability from IMU- and OMC- / based gait event detection methods compared with gold-standard ground reaction force / (GRF) detection. Seventeen healthy adults (31 ± 8 years) walked along a 10 m walkway
- motion capture (OMC) are ideal for identifying GE, inertial measurement units (IMUs) are / more applicable. This study compared the accuracy and variability from IMU- and OMC- / based gait event detection methods compared with gold-standard ground reaction force / (GRF) detection. Seventeen healthy adults (31 ± 8 years) walked along a 10 m walkway / instrumented with force plates. Foot kinematics were recorded using two retro-reflective
- more applicable. This study compared the accuracy and variability from IMU- and OMC- / based gait event detection methods compared with gold-standard ground reaction force / (GRF) detection. Seventeen healthy adults (31 ± 8 years) walked along a 10 m walkway / instrumented with force plates. Foot kinematics were recorded using two retro-reflective / markers on each foot and an IMU on the sacrum. Gait events were identified using two
- based gait event detection methods compared with gold-standard ground reaction force / (GRF) detection. Seventeen healthy adults (31 ± 8 years) walked along a 10 m walkway / instrumented with force plates. Foot kinematics were recorded using two retro-reflective / markers on each foot and an IMU on the sacrum. Gait events were identified using two / OMC-based (OMC1, OMC2) and two IMU-based (IMU1, IMU2) algorithms. Accuracy
- instrumented with force plates. Foot kinematics were recorded using two retro-reflective / markers on each foot and an IMU on the sacrum. Gait events were identified using two / OMC-based (OMC1, OMC2) and two IMU-based (IMU1, IMU2) algorithms. Accuracy / was evaluated using root-mean-square error (RMSE) relative to GRF, and within-subject / variability was assessed using coefficient of variation (CoV). The results from the instant of
- markers on each foot and an IMU on the sacrum. Gait events were identified using two / OMC-based (OMC1, OMC2) and two IMU-based (IMU1, IMU2) algorithms. Accuracy / was evaluated using root-mean-square error (RMSE) relative to GRF, and within-subject / variability was assessed using coefficient of variation (CoV). The results from the instant of / heel strikes, OMC1 yielded a lower RMSE (14 ms) than IMU1 (50 ms) and IMU2 (61 ms)
- was evaluated using root-mean-square error (RMSE) relative to GRF, and within-subject / variability was assessed using coefficient of variation (CoV). The results from the instant of / heel strikes, OMC1 yielded a lower RMSE (14 ms) than IMU1 (50 ms) and IMU2 (61 ms) / (p < 0.001). For the instant of toe-offs, OMC1 demonstrated a lower RMSE (17 ms), differing / from IMU1 (54 ms) and IMU2 (74 ms) ( p < 0.001). IMU2 exhibited greatest variability
- variability was assessed using coefficient of variation (CoV). The results from the instant of / heel strikes, OMC1 yielded a lower RMSE (14 ms) than IMU1 (50 ms) and IMU2 (61 ms) / (p < 0.001). For the instant of toe-offs, OMC1 demonstrated a lower RMSE (17 ms), differing / from IMU1 (54 ms) and IMU2 (74 ms) ( p < 0.001). IMU2 exhibited greatest variability / Sensors 2025, 25, 7652 https://doi.org/10.3390/s25247652

**Number snippets (context)**
- 14ms … from IMU1 (54 ms) and IMU2 (74 ms) ( p < 0.001). IMU2 exhibited gr
- 50ms … from IMU1 (54 ms) and IMU2 (74 ms) ( p < 0.001). IMU2 exhibited greatest variability
- 61ms … Sensors 2025, 25
- 17ms … Sensors 2025, 25, 7652 https://doi.org/10.3390/s25247652
- 54ms … Sensors 2025, 25, 7652 https://doi.org/10.3390/s25247652
- 74ms … Sensors 2025, 25, 7652 https://doi.org/10.3390/s25247652
- 24ms … IMUs. Despite its convenience,
- 7ms … IMUs. Despite its convenience, researchers should consider
- 9ms … IMUs. Despite its convenience, researchers should consider the limitations
- 36ms … gre
- 32ms … (~18 ms) or OMCs
- 20ms … (~18 ms) or OMCs (~23 ms). Moreove
- 30ms … i-HS ranges from 2 ms to 80 ms, reaching up to 200 ms to ide
- 18ms … errors in studies validating IMU
- 23ms … errors in studies validating IMU-based methods us
- 2ms … 50 ms (Figure 1C,D).
- 80ms … 50 ms (Figure 1C,D).
- 200ms … 50 ms (Figure 1C,D).
- 50ms … 50 ms (Figure 1C,D).
- 1000Hz … recordings, participants were fitted wi
- 60s … Natick, MA, USA) on the s
- 1259Hz … placed
- 100Hz … i-HS and i-TO even
- 100Hz … plates. Calcaneus and metatarsal marker data were interpolated to 1000 Hz and low-pa
- 1000Hz … (OMC1) [19] consists of identifying major shifts in the vertical

**Count snippets (context)**
- 16 participants … (Figure 1B). This observation high
- 49 steps … (Figure 1B). This observation highlights that OMC validations have been
- 150 steps … a larger number of steps when compared with IMU validat
- 17 participants … walking participated and provided in
- 1598 steps … prediction errors were computed by compari
- 17 participants … There
- 16 participants … 4.2. Prediction Erro
- 90 steps … The literature on sacrum-
- 220 steps … events. Gonzál
- 222 steps … across 504 steps from ten participants. However, the study was conducted using treadmill
- 504 steps … the contribution of the present
- 90 steps … ness [38], potentially masking possible flaws in th

## 7.pdf
- doi: `10.3390/s24041155AcademicEditor:GiovanniSaggioReceived:30November2023Revised:3January2024Accepted:29January2024Published:9February2024Copyright`
- year_guess: `2024`

**Keyword snippets**
- Kaethler, L.B.; Lopez, A.; Nicorici, A.; / Owens, C.; Rodriguez, D.; et al. Gait / Event Detection and Travel Distance / Using Waist-Worn Accelerometers / across a Range of Speeds: Automated
- Accepted: 29 January 2024 / Published: 9 February 2024 / Copyright: © 2024 by the authors. / Licensee MDPI, Basel, Switzerland. / This article is an open access article
- sensors / Communication / Gait Event Detection and Travel Distance Using Waist-Worn / Accelerometers across a Range of Speeds: Automated Approach / Albara Ah Ramli 1
- * Correspondence: ehenricson@ucdavis.edu / Abstract: Estimation of temporospatial clinical features of gait (CFs), such as step count and length, / step duration, step frequency, gait speed, and distance traveled, is an important component of / community-based mobility evaluation using wearable accelerometers. However, accurate unsuper- / vised computerized measurement of CFs of individuals with Duchenne muscular dystrophy (DMD)
- who have progressive loss of ambulatory mobility is difficult due to differences in patterns and / magnitudes of acceleration across their range of attainable gait velocities. This paper proposes a novel / calibration method. It aims to detect steps, estimate stride lengths, and determine travel distance. / The approach involves a combination of clinical observation, machine-learning-based step detection, / and regression-based stride length prediction. The method demonstrates high accuracy in children
- calibration method. It aims to detect steps, estimate stride lengths, and determine travel distance. / The approach involves a combination of clinical observation, machine-learning-based step detection, / and regression-based stride length prediction. The method demonstrates high accuracy in children / with DMD and typically developing controls (TDs) regardless of the participant’s level of ability. / Fifteen children with DMD and fifteen TDs underwent supervised clinical testing across a range of gait
- extracted from the accelerometer data using a multi-step machine-learning-based process and the / results were compared to ground-truth observation data. Model predictions vs. observed values for / step counts, distance traveled, and step length showed a strong correlation (Pearson’s r = −0.9929 / to 0.9986, p < 0.0001). The estimates demonstrated a mean (SD) percentage error of 1.49% (7.04%) / for step counts, 1.18% (9.91%) for distance traveled, and 0.37% (7.52%) for step length compared to
- step counts, distance traveled, and step length showed a strong correlation (Pearson’s r = −0.9929 / to 0.9986, p < 0.0001). The estimates demonstrated a mean (SD) percentage error of 1.49% (7.04%) / for step counts, 1.18% (9.91%) for distance traveled, and 0.37% (7.52%) for step length compared to / ground-truth observations for the combined 6 MWT, 100 MRW, and FW tasks. Our study findings / indicate that a single waist-worn accelerometer calibrated to an individual’s stride characteristics
- for step counts, 1.18% (9.91%) for distance traveled, and 0.37% (7.52%) for step length compared to / ground-truth observations for the combined 6 MWT, 100 MRW, and FW tasks. Our study findings / indicate that a single waist-worn accelerometer calibrated to an individual’s stride characteristics / using our methods accurately measures CFs and estimates travel distances across a common range of / gait speeds in both DMD and TD peers.
- ground-truth observations for the combined 6 MWT, 100 MRW, and FW tasks. Our study findings / indicate that a single waist-worn accelerometer calibrated to an individual’s stride characteristics / using our methods accurately measures CFs and estimates travel distances across a common range of / gait speeds in both DMD and TD peers. / Keywords: temporospatial gait clinical features; Duchenne muscular dystrophy; typically developing;
- clinical features (CFs) of children with Duchenne muscular dystrophy (DMD) [ 1] in the / community using single mobile wearable acceleration sensors. Gait patterns of people / with DMD become progressively atypical with advancing disease, with reduced stride / lengths, cadence, and gait speed, reduced intensity of accelerations in the vertical and / anteroposterior axes of travel, and reduced vertical accelerations [2]. These changes lead
- different walking and running speeds [3] in laboratory settings, but methods for combining / signals across an individual’s full range of attainable velocities to accurately measure / steps and distance traveled in the community have not been described. Our method / uses a combination of clinical observation and machine-learning- and regression-based / approaches to identify the weak patient’s novel patterns of acceleration associated with
- of the heel is crucial for identifying gait events and the beginning of the step cycle. In a / laboratory environment, detecting events and estimating CFs is typically accomplished by / measuring ground reaction forces (GRF) and verifying with visual observation. However, / using these methods to measure gait events in the community is often impractical. / Studies have described the potential of using acceleration signals to estimate CFs.
- pants walked on a force-transducing treadmill and overground while trunk acceleration / data were recorded to estimate step lengths and walking speed. IC events were matched / with vertical ground reaction force (GRF) normalized by body weight to anteroposterior / acceleration. The start and end of gait cycles from the GRF corresponded with the time of / the peak amplitude value in the anteroposterior acceleration signal [3]. Further research by
- data were recorded to estimate step lengths and walking speed. IC events were matched / with vertical ground reaction force (GRF) normalized by body weight to anteroposterior / acceleration. The start and end of gait cycles from the GRF corresponded with the time of / the peak amplitude value in the anteroposterior acceleration signal [3]. Further research by / Lee et al. and Mo et al. demonstrated that IC events can be determined from anteroposte-
- Lee et al. and Mo et al. demonstrated that IC events can be determined from anteroposte- / rior acceleration measured at the pelvis and sacrum [9,10]. They collected accelerometer / signals from the pelvis/sacrum and GRF data and matched IC events on anteroposterior / acceleration with vertical GRF. Initial contact events on the force plate corresponded with / the instant of the positive peak pelvis/sacrum anteroposterior acceleration [10].
- rior acceleration measured at the pelvis and sacrum [9,10]. They collected accelerometer / signals from the pelvis/sacrum and GRF data and matched IC events on anteroposterior / acceleration with vertical GRF. Initial contact events on the force plate corresponded with / the instant of the positive peak pelvis/sacrum anteroposterior acceleration [10]. / Detecting IC gait events and precisely measuring walking/running distance are vi-
- acceleration with vertical GRF. Initial contact events on the force plate corresponded with / the instant of the positive peak pelvis/sacrum anteroposterior acceleration [10]. / Detecting IC gait events and precisely measuring walking/running distance are vi- / tal components of gait analysis, offering invaluable clinical insights. Although GRF is / capable of detecting IC events, its dependence poses limitations in communities without
- the instant of the positive peak pelvis/sacrum anteroposterior acceleration [10]. / Detecting IC gait events and precisely measuring walking/running distance are vi- / tal components of gait analysis, offering invaluable clinical insights. Although GRF is / capable of detecting IC events, its dependence poses limitations in communities without / GRF availability. Therefore, there is a pressing need for alternative methods in IC event
- tal components of gait analysis, offering invaluable clinical insights. Although GRF is / capable of detecting IC events, its dependence poses limitations in communities without / GRF availability. Therefore, there is a pressing need for alternative methods in IC event / detection. Additionally, accurate distance measurement is critical in gait analysis, especially / when dealing with muscle disorders. Traditional methods such as pedometers and wheel

**Number snippets (context)**
- 10s … Ambulatory Assessment (NSAA)
- 100Hz … g-force measu
- 100Hz … accelerometer sign
- 30Hz … 2.3. Gait and Events
- 2.4s … other wavelengths (high frequency) represent noise signals. To extract the steps, a trained
- 0.5Hz … We then identified the peak values of the filtered s
- 60Hz … We then identified the peak values of the filtered signal as t
- 2.4s … (D) Locate the beginning and the end of each step. ( E) Peaks detection of the original si

**Count snippets (context)**
- 30 participants … timestamps. Based on the findings of Zijlstra [3], we observed that the

## 9.pdf
- doi: `10.1109/SII59315.2025.10870916Authorizedlicenseduselimitedto:NATIONALTAIWANNORMALUNIVERSITY.DownloadedonJanuary23`
- year_guess: `2030`

**Keyword snippets**
- Validation of real-time gait event detection between in-shoe IMUs and / force plates during walking / Gunarajulu Renganathan1,2, Yuichi Kurita1, Mitsunori Tada2 / Abstract— The effectiveness of lower limb mobility assistance
- force plates during walking / Gunarajulu Renganathan1,2, Yuichi Kurita1, Mitsunori Tada2 / Abstract— The effectiveness of lower limb mobility assistance / heavily relies on accurate gait pattern detection. Optimal sup- / port is achieved when sensors reliably detect gait information.
- heavily relies on accurate gait pattern detection. Optimal sup- / port is achieved when sensors reliably detect gait information. / This study aims to evaluate the accuracy of gait event detection / using force plates compared to in-shoe IMUs under real-time / conditions. Despite favorable sensor placement for real-time
- port is achieved when sensors reliably detect gait information. / This study aims to evaluate the accuracy of gait event detection / using force plates compared to in-shoe IMUs under real-time / conditions. Despite favorable sensor placement for real-time / data collection, several challenges arose in assessing the system’s
- conditions. Despite favorable sensor placement for real-time / data collection, several challenges arose in assessing the system’s / accuracy. Four healthy adults participated, performing self- / paced walking on force plates while wearing in-shoe IMUs. / Sagittal angular velocity (ω sagittal) is the rate of rotational
- data collection, several challenges arose in assessing the system’s / accuracy. Four healthy adults participated, performing self- / paced walking on force plates while wearing in-shoe IMUs. / Sagittal angular velocity (ω sagittal) is the rate of rotational / movement around the sagittal plane. As these measures demon-
- J fell between 100 and 440 [G/sec]. These specific parameter / ranges were effective in providing precise gait event detection. / The accuracy of these measurements was approximately 25 / msec, with no misclassified events detected for the specified / parameter ranges.
- a huge demand for establishing rehabilitation services. This / also leads to the development of new assistive technologies / which could offer mobility assistance [2]. The fundamental / critical key aspects of mobility aid development involve gait / events [3].
- patterns can also be evaluated by accurately identifying / gait events. The two gait-related events are initial contact / (IC) and toe-off (TO). Force plate information along with / motion capture data was considered the traditional gold / standard way for analyzing gait patterns [4]. However, the
- gait events. The two gait-related events are initial contact / (IC) and toe-off (TO). Force plate information along with / motion capture data was considered the traditional gold / standard way for analyzing gait patterns [4]. However, the / fundamental issue of such systems is that they are not
- However, they also have several challenges in real-time gait / event detection. The IMU sensors have both event and data / transmission latency and are sensitive to threshold-based / detection methods. Several studies have been conducted to / examine the potentialities of the IMU, particularly with
- detection methods. Several studies have been conducted to / examine the potentialities of the IMU, particularly with / accelerometers and gyroscopes. According to Aung et al., / the foot sensor placement offers better results for precise / gait event identification than the ankle or shank sensor
- Furthermore, a wearable device with minimal sensors would / replicate the capabilities of a real-time environment. Using / in-shoe IMUs and force plates for real-time gait event / accuracy estimation along with misclassified events, this / validation study serves as a benchmarking standard for more
- replicate the capabilities of a real-time environment. Using / in-shoe IMUs and force plates for real-time gait event / accuracy estimation along with misclassified events, this / validation study serves as a benchmarking standard for more / accurate real-time gait event identification.
- validation study serves as a benchmarking standard for more / accurate real-time gait event identification. / The study aims to assess the accuracy of gait event recog- / nition using in-shoe IMUs and identify the best dominant / features (J, ωsagittal) of IMU with 0% misclassified events.
- This research targets users with asymmetric gait patterns, as / precise gait event recognition is essential for personalizing / tailored assistance. The practical application entails the use / of smart shoes that are equipped with in-shoe IMUs. These / shoes are designed to assist in walking by integrating real-
- of smart shoes that are equipped with in-shoe IMUs. These / shoes are designed to assist in walking by integrating real- / time gait event detector with a soft exosuit for hip assistance. / In order to modulate assistance based on swing phase data, / 2025 IEEE/SICE International Symposium on System Integration (SII)
- shoes are designed to assist in walking by integrating real- / time gait event detector with a soft exosuit for hip assistance. / In order to modulate assistance based on swing phase data, / 2025 IEEE/SICE International Symposium on System Integration (SII) / January 21-24, 2025, Munich, Germany
- sensors over pressure sensors. IMUs also o ffer comprehen- / sive kinematic data that is essential for the precise timing / of gait events, particularly during the swing phase, which is / essential for the fine-tuning of exosuit assistance. This study / is organized as follows: Section II describes the methodology
- sive kinematic data that is essential for the precise timing / of gait events, particularly during the swing phase, which is / essential for the fine-tuning of exosuit assistance. This study / is organized as follows: Section II describes the methodology / used to obtain accurate gait events in detail. Results are

**Number snippets (context)**
- 200Hz … negative peak profile during walkin
- 1000Hz … C. Gait ev

**Count snippets (context)**

## 11.pdf
- doi: `10.1016/j.gaitpost.2025.07.039Test-RetestReliabilityofGaitEventDetectionMethodsUsingOpticalMotionCaptureandaSingleSacralInertialMeasurementUnitMortenBildeSimonsen`
- year_guess: `2007`

**Keyword snippets**
- https ://doi.org/10.1016/j.gaitpost.2025.07.039 / Test-Retest Reliability of Gait Event Detection Methods / Using Optical Motion Capture and a Single Sacral / Inertial Measurement Unit / Morten Bilde Simonsen *
- S ã o Paulo, Brazil / Introduction / Gait events, such as heel strikes and toe-offs, are critical for / deriving spatiotemporal parameters and segmenting biological sig- / nals. Although force platforms and optical motion capture (OMC)
- Gait events, such as heel strikes and toe-offs, are critical for / deriving spatiotemporal parameters and segmenting biological sig- / nals. Although force platforms and optical motion capture (OMC) / systems are gold standards for detecting these events, inertial / measurement units (IMUs) offer a cost-effective and portable alter-
- deriving spatiotemporal parameters and segmenting biological sig- / nals. Although force platforms and optical motion capture (OMC) / systems are gold standards for detecting these events, inertial / measurement units (IMUs) offer a cost-effective and portable alter- / native, making them particularly valuable for use beyond traditional
- Research Question / What is the test-retest reliability of gait event detection methods / using optical motion capture or a single sacral IMU? / Methods / Nine adults participated in two walking sessions, spaced at least
- Nine adults participated in two walking sessions, spaced at least / seven days apart, during which they walked along a walkway and / stepped on two embedded force plates. Foot kinematics were / captured using an inertial measurement unit (IMU) placed on the / sacrum and retro-reflective markers on the calcaneus and fifth
- sacrum and retro-reflective markers on the calcaneus and fifth / metatarsus. Gait events were identified using two different methods: / one based on optical motion capture (OMC) and one based on IMU / data (IMU). OMC detected gait events via shifts in vertical marker / velocity [2], while IMU employed wavelet-based signal differentia-
- data (IMU). OMC detected gait events via shifts in vertical marker / velocity [2], while IMU employed wavelet-based signal differentia- / tion [3]. Heel strikes and toe-offs identified by each method were / compared to force plate data, which served as the reference / standard. Intraclass correlation coefficients (ICCs) were calculated
- velocity [2], while IMU employed wavelet-based signal differentia- / tion [3]. Heel strikes and toe-offs identified by each method were / compared to force plate data, which served as the reference / standard. Intraclass correlation coefficients (ICCs) were calculated / between the two testing sessions. Moreover, we calculated the
- standard. Intraclass correlation coefficients (ICCs) were calculated / between the two testing sessions. Moreover, we calculated the / absolute difference and mean absolute error (MAE) between ses- / sions. The difference between each method on MAE and the absolute / difference was assessed using one-way ANOVA (significance level at
- between the two testing sessions. Moreover, we calculated the / absolute difference and mean absolute error (MAE) between ses- / sions. The difference between each method on MAE and the absolute / difference was assessed using one-way ANOVA (significance level at / p<0.05).
- Results / The OMC method showed significantly lower error in detecting / heel strikes (12.5±6.6 ms) and toe-offs (42.5±64.0 ms) compared to / the IMU method (heel strikes: 147.5±4.4 ms; p<0.001; toe-offs: / 185.0±22.7 ms; p<0.001), Figure 1. No significant differences were
- The OMC method showed significantly lower error in detecting / heel strikes (12.5±6.6 ms) and toe-offs (42.5±64.0 ms) compared to / the IMU method (heel strikes: 147.5±4.4 ms; p<0.001; toe-offs: / 185.0±22.7 ms; p<0.001), Figure 1. No significant differences were / found between methods for absolute differences in heel strike
- the IMU method (heel strikes: 147.5±4.4 ms; p<0.001; toe-offs: / 185.0±22.7 ms; p<0.001), Figure 1. No significant differences were / found between methods for absolute differences in heel strike / (p=0.342) or toe-off detection (p=0.317), Figure 1. Test-retest / reliability was high for OMC heel strikes (ICC=0.80) but low for
- found between methods for absolute differences in heel strike / (p=0.342) or toe-off detection (p=0.317), Figure 1. Test-retest / reliability was high for OMC heel strikes (ICC=0.80) but low for / toe-offs (ICC=0.22). IMU reliability was low for both events (heel / strikes: ICC=0.28; toe-offs: ICC=0.48).
- toe-offs (ICC=0.22). IMU reliability was low for both events (heel / strikes: ICC=0.28; toe-offs: ICC=0.48). / Figure 1. Absolute differences of heel strikes (A) and toe-offs (B) / and mean absolute error between heel strikes (C) and toe-offs (D) / between sessions.
- strikes: ICC=0.28; toe-offs: ICC=0.48). / Figure 1. Absolute differences of heel strikes (A) and toe-offs (B) / and mean absolute error between heel strikes (C) and toe-offs (D) / between sessions. / Discussion
- Discussion / The results showed that the OMC method had lower errors and / greater reliability for heel strike detection than the IMU, consistent / with its status as a more precise method. In contrast, both methods / demonstrated limited reliability for toe-off detection, with particu-
- more subtle nature of toe-off and inconsistent foot trajectories across / sessions. While IMUs are advantageous for their portability and / practicality, their reduced temporal accuracy, especially for heel / strikes, suggests data analyses and/or acquisition setup improve- / ments. Enhancing IMU-based methods could support their broader
- References / [1] Zampier, V. C., Simonsen, M. B., Barbieri, F. A., & Oliveira, A. / S. (2025). On the accuracy of methods identifying gait events / using optical motion capture and a single inertial measurement / unit on the sacrum. bioRxiv, 2025-03.

**Number snippets (context)**
- 2S … deriving spatiotemporal parameters a
- 6.6ms … found between methods
- 64.0ms … found between methods for absolute differences in
- 4.4ms … (p=0.342) or toe-off detection (p=0.317), Fi
- 22.7ms … reliability w

**Count snippets (context)**

## 12.pdf
- doi: `10.1109/TIM.2025.3643042motion`
- year_guess: `2025`

**Keyword snippets**
- and 38 conditions. A total of 36 055 valid FC events and 36 125 / valid FO events were recorded, yielding an average detection / accuracy of 99.54% and a detection delay of −41.3 ms, which / indicates that the events were detected earlier than the ground- / truth references. Moreover, an outdoor case study conﬁrmed the
- Digital Object Identiﬁer 10.1109 /TIM.2025.3643042 / motion, such as the foot contact (FC) and foot-o ﬀ (FO) / events, which signify the initiation of the stance and swing / phases, respectively. These events are crucial for deriving / gait indicators [1], [2], [3], such as gait period, step length,
- Mechanical sensors are cost-e ﬀective, portable, and durable, / whereas bioelectrical sensors generally o ﬀer lower detection / latency. Among the components, detection algorithms play / the most critical role in determining the system’s overall / performance. Currently, most algorithms rely on pretrained
- must cover all possible regions of the foot to capture FC / or FO events at the ﬁrst moment [20]. Multipoint plantar / force sensors are typically integrated in insoles or footwear, / making sensor deployment time-consuming, as insoles must / be tailored for individual foot sizes before use [21], [22].
- or FO events at the ﬁrst moment [20]. Multipoint plantar / force sensors are typically integrated in insoles or footwear, / making sensor deployment time-consuming, as insoles must / be tailored for individual foot sizes before use [21], [22]. / Such systems are generally more expensive, operate at lower
- data frequencies, are di ﬃcult to clean, and tend to be less / comfortable and less ﬂexible for daily use. Even when the / insole perfectly ﬁts the user’s foot, the deployment time is / still approximately ten times longer than that required for / IMU sensors. Moreover, plantar force sensors have relatively
- drift caused by repeated friction and impact [23]. Another / limitation is the underdeveloped signal processing techniques, / whether based on force-sensitive resistors (FSRs) or capacitive / sensors. Their signal acquisition and processing methods are / often complex, resulting in systems that tend to be less
- of spatial gait parameters and enable rapid responsiveness to / changes in gait state. This capability allows for the detection / of more subtle gait events and phases, such as middle stance / and terminal swing. The primary advantage of plantar force / sensors lies in their low algorithmic dependence and high
- changes in gait state. This capability allows for the detection / of more subtle gait events and phases, such as middle stance / and terminal swing. The primary advantage of plantar force / sensors lies in their low algorithmic dependence and high / interpretability, aspects that remain challenging for IMU-based
- the focus on the proposed detection system. / The IMU provides triaxial orientation, angular velocity, and / linear acceleration data at a sampling rate of 120 Hz, which are / transmitted to a processing unit such as a laptop, smartphone, / or industrial PC. In this study, a laptop (ThinkPad T14,
- Lenovo, China; Intel i7-10510U, four cores, eight threads, / 16 GB RAM) was used. Its speciﬁcations are reported here, / as they are related to the recognition latency discussed in the / experimental results. The laptop runs a real-time Ubuntu 14.04 / operating system, where the detection algorithm receives IMU
- the gimbal lock, which occurs when the IMU is oriented / vertically during ankle rotation, thereby compromising the / accuracy of triaxial angle measurements. To avoid this issue / and its potential impact, quaternion data are ﬁrst obtained from / the IMU via the Xsens SDK and then converted to ZXY Euler
- static foot state and peak points on foot motion proﬁles. During / walking, one leg must remain static to enable the contralateral / leg to swing and propel the body forward. Because gait is / periodic, the corresponding foot motion proﬁles, such as those / of angle, angular velocity, or acceleration, also exhibit cyclic
- various activities. However, its extraction and computation / methods have been optimized to adapt to a broader range of / movement types and to further enhance detection accuracy. / A ﬂowchart illustrating the implementation pipeline of the / proposed static foot detection method is shown in Fig. 2. The
- Fig. 2. Flowchart of the proposed static foot detection method. It consists of / two main steps: 1) determining the static indicator’s threshold and 2) deﬁning / the size of a window for collecting static indicator values. The window is then / used to calculate a density, deﬁned as the ratio of elements within the window / that are below the threshold, which is subsequently used to determine the static
- two main steps: 1) determining the static indicator’s threshold and 2) deﬁning / the size of a window for collecting static indicator values. The window is then / used to calculate a density, deﬁned as the ratio of elements within the window / that are below the threshold, which is subsequently used to determine the static / and dynamic foot states.
- a,σ2 / ω ∈ R1 are the noise variances of the / IMU accelerometer and gyroscope, respectively. The noise / variances are 8.7e-3 ( ◦/s)2 and 2.4e-4 (m /s2)2, which are / estimated from 30 min of IMU measurements while the sensor
- remained stationary. ⃗ai,⃗ωi ∈R3 are the IMU-measured linear / acceleration and angular velocity at time i. Lz,n,g ∈R1 are / the size of a data window, the time instant, and the magnitude / of the local gravity vector, respectively. In this study, the / value of Lz was set to ﬁve samples based on a tradeo ﬀ
- of the local gravity vector, respectively. In this study, the / value of Lz was set to ﬁve samples based on a tradeo ﬀ / between detection delay and accuracy. It should be noted that / the linear acceleration ( ⃗ai) is not the free acceleration, and / the gravity component should not be subtracted. The static
- the linear acceleration ( ⃗ai) is not the free acceleration, and / the gravity component should not be subtracted. The static / foot indicator is calculated at 120 Hz, consistent with the / IMU data acquisition frequency. The primary challenge lies / in selecting an appropriate threshold to determine whether the

**Number snippets (context)**
- 41.3ms … system’s robustness under challenging environmental condi
- 120Hz … 16
- 120Hz … static indicator reﬂects a truly stationary foot s
- 5s … timely adjustment of the static indicator threshold, ensuring
- 1.8s … detection system is present
- 30s … trials
- 30s … Fig. 7. Photographs from the experiment. SA and SD t
- 120Hz … (speed, direction, and inclination) an
- 20Hz … used to secure
- 130s … increased, and the window siz
- 20Hz … by up to 50 ms relative to the IMU-based
- 120Hz … Howeve
- 50ms … as it can help compensate for l
- 78.25ms … occurred at the beginning or end of locomo
- 9.1ms … types, except for t
- 33.6ms … types, except for those involving DR a
- 87.7ms … the terminal swing phase in UR ac
- 10.6ms … (
- 10.6ms … among the remaining trial types
- 5s … to choose natural gait patterns, except for a relatively ﬂat
- 20.1ms … and robustness of the proposed gait event detect
- 22.4ms … To the best of
- 41.60ms … system consistently precedes the ground truth. This
- 20Hz … The FSR sensors embedded i

**Count snippets (context)**
- 11
subjects … accura
- 21 trials … accuracy of 99.54% and a detection
- N = 11 … 260.45 ± 5.22 [265.00 −255.00] CHN)
- 319 steps … original curves com
- 319 steps … negative values indicate that the proposed
- 21 trials … three events w
- 2753
steps … number of misse
- 2749
steps … 271 steps fo
- 271 steps … A retest for this
- 3114 steps … detection accura
- 271 steps … led to incorrect static foot s
- 239 strides … an average detection delay of −41
- 11 subjects … Authorized licensed use limited to: NATIONAL TAIWAN NORMAL UNIVERSITY. Downloaded on January 23,2026 at 04:09:31 UTC from IEEE Xplore.  Restrictions
- 21 trials … accuracy of 99.54%. The potential applications of th

## 14.pdf
- doi: `10.1080/10255842.2024.2423252Tolinktothisarticle:https://doi.org/10.1080/10255842.2024.2423252`
- year_guess: `2024`

**Keyword snippets**
- (35 males/17 females) walked on a treadmill at various speeds while carrying a surrogate smart - / phone in the right hand, front right trouser pocket, and right jacket pocket. Ground-truth gait / events (e.g. heel strikes and toe-offs) were determined bilaterally using a gold standard optical / motion capture system. The tri-dimensional accelerometer and gyroscope data were segmented / in 20-ms windows, which were labelled as containing or not the gait events. A long-short term
- phone in the right hand, front right trouser pocket, and right jacket pocket. Ground-truth gait / events (e.g. heel strikes and toe-offs) were determined bilaterally using a gold standard optical / motion capture system. The tri-dimensional accelerometer and gyroscope data were segmented / in 20-ms windows, which were labelled as containing or not the gait events. A long-short term / memory neural network (LSTM-NN) was used to classify the 20-ms windows as containing the
- events (e.g. heel strikes and toe-offs) were determined bilaterally using a gold standard optical / motion capture system. The tri-dimensional accelerometer and gyroscope data were segmented / in 20-ms windows, which were labelled as containing or not the gait events. A long-short term / memory neural network (LSTM-NN) was used to classify the 20-ms windows as containing the / heel strike or toe-off for the right or left legs, using 80% of the data for training and 20% of the
- motion capture system. The tri-dimensional accelerometer and gyroscope data were segmented / in 20-ms windows, which were labelled as containing or not the gait events. A long-short term / memory neural network (LSTM-NN) was used to classify the 20-ms windows as containing the / heel strike or toe-off for the right or left legs, using 80% of the data for training and 20% of the / data for testing. The results demonstrated an overall accuracy of 92% across all phone positions
- in 20-ms windows, which were labelled as containing or not the gait events. A long-short term / memory neural network (LSTM-NN) was used to classify the 20-ms windows as containing the / heel strike or toe-off for the right or left legs, using 80% of the data for training and 20% of the / data for testing. The results demonstrated an overall accuracy of 92% across all phone positions / and walking speeds, with a slightly higher accuracy for the right-side predictions (�94%) when
- memory neural network (LSTM-NN) was used to classify the 20-ms windows as containing the / heel strike or toe-off for the right or left legs, using 80% of the data for training and 20% of the / data for testing. The results demonstrated an overall accuracy of 92% across all phone positions / and walking speeds, with a slightly higher accuracy for the right-side predictions (�94%) when / compared to the left side (�91%). Moreover, we found a median time error <3% of the gait
- heel strike or toe-off for the right or left legs, using 80% of the data for training and 20% of the / data for testing. The results demonstrated an overall accuracy of 92% across all phone positions / and walking speeds, with a slightly higher accuracy for the right-side predictions (�94%) when / compared to the left side (�91%). Moreover, we found a median time error <3% of the gait / cycle duration across all speeds and positions (�77 ms). Our results represent a promising first
- 2023 ). Researchers and healthcare professionals often / conduct gait analysis by measuring walking speed, / step/stride length and stride frequency, which can be / calculated by assessing when the foot first touches the / floor (heel strike) and when the foot leaves the floor
- step/stride length and stride frequency, which can be / calculated by assessing when the foot first touches the / floor (heel strike) and when the foot leaves the floor / (toe-off) (Prajapati et al. 2021 ). Such variables can / help detecting abnormal gait patterns and underpin
- patients with health issues. / Gait analysis can be performed using various meth - / ods, where optical motion capture considered the / gold standard. Optical motion capture utilizes infra- / red cameras, retro-reflexive markers, and force plates
- Gait analysis can be performed using various meth - / ods, where optical motion capture considered the / gold standard. Optical motion capture utilizes infra- / red cameras, retro-reflexive markers, and force plates / to estimate kinetic and kinematic walking data
- ods, where optical motion capture considered the / gold standard. Optical motion capture utilizes infra- / red cameras, retro-reflexive markers, and force plates / to estimate kinetic and kinematic walking data / (Manns et al. 2016 ). However, this is an expensive
- rences. Therefore, the aim of this study was to investi - / gate whether it is possible to accurately define gait / events (heel strikes and toe-offs) from smartphone / IMU data recorded when people walk at different / speed and carry the smartphone in different positions.
- speed and carry the smartphone in different positions. / Our hypotheses were that 1) Machine learning algo - / rithms can detect heel strikes and toe-off events bilat - / erally with an absolute time error <100 ms; 2). The / accuracy to identify gait events would be similar
- rithms can detect heel strikes and toe-off events bilat - / erally with an absolute time error <100 ms; 2). The / accuracy to identify gait events would be similar / across both walking speeds and smartphone positions. / Materials and methods
- � / /s) at / 1259 Hz. Optical motion capture (12-camera QTM / 2023.2, Qualisys, G €oteborg, Sweden, 100 Hz sampling / frequency) was used to acquire tri-dimensional posi -
- /s) at / 1259 Hz. Optical motion capture (12-camera QTM / 2023.2, Qualisys, G €oteborg, Sweden, 100 Hz sampling / frequency) was used to acquire tri-dimensional posi - / tion of four retro-reflexive markers placed over the
- participant’s walking shoes to represent their calca - / neus and first metatarsal bilaterally. The markers were / used to determine the heel strike and toe-off events / during treadmill walking from optical motion capture / data from a validated equipment. The marker data
- neus and first metatarsal bilaterally. The markers were / used to determine the heel strike and toe-off events / during treadmill walking from optical motion capture / data from a validated equipment. The marker data / and IMU data were recorded/synchronized through
- data from a validated equipment. The marker data / and IMU data were recorded/synchronized through / the motion capture software (QTM 2023.2, Qualisys, / G €oteborg, Sweden). / Data processing

**Number snippets (context)**
- 77ms … ther research is needed to enhance generalizability an
- 100ms … Thirty-five males (age: 33 ± 16 years, height:
- 80s … jacket, the right front pocket of their t
- 1259Hz … tion of four retro-reflexive markers placed o
- 100Hz … neus and first metatar
- 10Hz … (Fran �cek et al. 2023 ). The ground trut
- 100Hz … representing heel strike and toe-off
- 1259Hz … the calcaneus to label heel strikes and data from the first metatarsal to predict toe offs. Both identified usin
- 100Hz … minima threshold
- 700ms … 3
- 100Hz … probabilities, which is the out
- 700ms … il
- 5ms … phone brand as well as the fit of pers
- 1.47s … 4.78%, Table 1 ), which represents a media
- 32ms … 9.87%), which represents a median error of 72
- 72ms … A. G. LARSEN ET AL.
- 100ms … rying smartphones in multiple smartphon
- 2000ms … to 40 ms for straight
- 40ms … only performs in specific cases where the ga
- 100Hz … icle. With this time cus
- 20ms … accuracies presented in our study. Finally,
- 200ms … with larger bilateral variance. Our
- 77ms … strated similar accuracies across wa
- 17ms … 0.92, and 0.92 for 1.0, 1.25 and 1.5 m/s,
- 33ms … which can be related to

**Count snippets (context)**
- 486 trials … A. G. LARSEN ET AL.
- 52 participants … quently reported by the participants was Apple
- 52 participants … (trouser pocket (T), jacket pocket (J) & hand (H)) and all 4 gait events (heel strike left (L-HS), heel strike right (R-HS), toe o
- 52 participants … Table 1. MAE and MAD of the prediction timing error for all conditions and speeds for th

## 23.pdf
- doi: `10.1109/JSEN.2024.3406596Catchingwalkingmovementsbytheopticalmotioncapturesystemisareasonablypreciseapproachforgaiteventdetec-tion`
- year_guess: `2024`

**Keyword snippets**
- IEEE SENSORS JOURNAL, VOL. 24, NO. 14, 15 JUL Y 2024 22685 / Gait Event Detection Based on Fuzzy Logic / Model by Using IMU Signals of Lower Limbs / Yue Liu
- look the consideration of the differences in characteristics / coupled by multiple inputs. In this article, we propose a / method based on fuzzy logic to quantify the event possibility / and use it to detect gait events through the angular velocities / and accelerations of lower limbs measured by IMUs. The
- proposed method identifies the event when heel and toe con- / tact or leave the ground, making full use of the distribution / characteristics of all extracted inputs without complex calculation. The mean absolute time differences between the / detection and actual event in the recognition of heel strike (HS), toe strike (TS), heel off (HO), and toe off (TO) are 34, / 23, 28, and 38 ms, respectively, in walking. We aim to propose an analysis method and provide some reference for gait
- tact or leave the ground, making full use of the distribution / characteristics of all extracted inputs without complex calculation. The mean absolute time differences between the / detection and actual event in the recognition of heel strike (HS), toe strike (TS), heel off (HO), and toe off (TO) are 34, / 23, 28, and 38 ms, respectively, in walking. We aim to propose an analysis method and provide some reference for gait / recognition of assisted walking exoskeleton robots for healthy individuals, such as soldiers and workers.
- 23, 28, and 38 ms, respectively, in walking. We aim to propose an analysis method and provide some reference for gait / recognition of assisted walking exoskeleton robots for healthy individuals, such as soldiers and workers. / Index Terms— Fuzzy logic model, gait event detection, inertial measurement units (IMUs), occurrence possibility. / I. I NTRODUCTION / G
- AIT event recognition was useful for adjusting the / motion control strategies of the wearable exoskeleton / robots to achieve more precise and effective assistance[1]. The / existing researches typically use heel strike (HS), toe strike / (TS), heel off (HO), and toe off (TO) as the gait events to
- motion control strategies of the wearable exoskeleton / robots to achieve more precise and effective assistance[1]. The / existing researches typically use heel strike (HS), toe strike / (TS), heel off (HO), and toe off (TO) as the gait events to / separate stance from swing phase within one gait cycle [2],
- robots to achieve more precise and effective assistance[1]. The / existing researches typically use heel strike (HS), toe strike / (TS), heel off (HO), and toe off (TO) as the gait events to / separate stance from swing phase within one gait cycle [2], / which determines the control strategies of exoskeleton robots.
- existing researches typically use heel strike (HS), toe strike / (TS), heel off (HO), and toe off (TO) as the gait events to / separate stance from swing phase within one gait cycle [2], / which determines the control strategies of exoskeleton robots. / Manuscript received 9 April 2024; revised 20 May 2024; accepted
- qzhsong@bit.edu.cn). / Digital Object Identifier 10.1109/JSEN.2024.3406596 / Catching walking movements by the optical motion capture / system is a reasonably precise approach for gait event detec- / tion, and estimating the pressure on a large force measurement
- gait event detection [3], [4]. The traditional classic detection / method is to obtain the plantar force of healthy or disabled / people through insoles with various forms of pressure sen- / sors at different positions of foot [5], [6], [7]. Specific gait / events can be identified by extracting peaks or setting thresh-
- events can be identified by extracting peaks or setting thresh- / olds [8]. Ding et al. [9] proposed a novel proportion-based / fuzzy algorithm to distinguish six gait phases utilizing four / force-sensing resistors installed under the insole in different / speeds and bodyweights. Lim et al. [10] developed an insole
- olds [8]. Ding et al. [9] proposed a novel proportion-based / fuzzy algorithm to distinguish six gait phases utilizing four / force-sensing resistors installed under the insole in different / speeds and bodyweights. Lim et al. [10] developed an insole / system and designed a gait phase detection algorithm based
- fuzzy algorithm to distinguish six gait phases utilizing four / force-sensing resistors installed under the insole in different / speeds and bodyweights. Lim et al. [10] developed an insole / system and designed a gait phase detection algorithm based / on the center of pressure.
- TS, and TO by extracting the local maxima, minima, and / zero intersection of the angular velocity and acceleration of / the inertial sensor on the shank at a mean absolute sample / difference of two sample. Maqbool et al. [18] indicated that / estimation of gait events using gyroscope and accelerometer
- the inertial sensor on the shank at a mean absolute sample / difference of two sample. Maqbool et al. [18] indicated that / estimation of gait events using gyroscope and accelerometer / from the IMU at shank exhibited reasonable consistency in / timing differences for non-disabled subjects, disabled subjects
- of the IMU tied to the shanks, detecting over 99% of the / phases. Ding et al. [20] presented a gait event online detection / algorithm based on local search window and fixed threshold / through foot inertial signals with an average detection time / error of no more than 20 ms compared to the force plate. Tomc
- algorithm based on local search window and fixed threshold / through foot inertial signals with an average detection time / error of no more than 20 ms compared to the force plate. Tomc / and Matjacic [21] proposed a method for detecting gait events / with adaptive frequency oscillators, only using a head-mounted
- error of no more than 20 ms compared to the force plate. Tomc / and Matjacic [21] proposed a method for detecting gait events / with adaptive frequency oscillators, only using a head-mounted / IMU. Aminian et al. [22] put forward an approach of wavelet / analysis for estimating the spatio-temporal gait parameters
- slight early detection of HS and a variable detection of TO. / Gouwanda et al. [24] developed a low-cost wearable wireless / device with a gyroscope at foot to identify gait events, using a / heuristics and zero-crossing method. Other features could also / be used in gait event detecting, such as frequency, entropy,

**Number snippets (context)**
- 38ms … recognition of assisted walking exoskeleton robots for healthy individuals, such as soldiers a
- 20ms … IMU. Aminian et al. [22] put forwar
- 30ms … that multiple sensors can improve the accuracy of gait det
- 4S … accuracy of 0.1 mm. All data was manually
- 100Hz … first. Then they walked in a natural state
- 10s … a set trail that included straight line
- 10Hz … Authorized licensed use limited to: NATIONAL TAIWAN NORMAL UNIVERSITY. Downloaded on January 23,2026 at 04:22:12 UTC from IEEE Xplore.  Restrictions apply.
- 1.6s … xi /xmax, xi >
- 34ms … of HS and TS detec
- 23ms … wi
- 28ms … be further excluded based on the d
- 38ms … negative ipsilateral
- 18ms … The method with fuzzy logic model had a significant reducti

**Count snippets (context)**

## 24.pdf
- doi: `10.1016/j.gaitpost.2024.07.046AssessingtwoIMU-basedgaiteventdetectionmethodsandtheireffectonspatiotemporalgaitparametersacrossyoungandelderlypopulationsRedonaBrahimetaj`
- year_guess: `2019`

**Keyword snippets**
- Research Question / Does the mean absolute error (MAE) in detecting GE vary / significantly between the two detection methods? / (How) Do the GE detection methods impact the computation of
- with the SensorMotion (based on Butterworth filter) [2] and / ScikitDigitalHealth (based on continuous wavelet transform filter) / [3] open-source Python libraries. The MAE was calculated to / measure the IC and FC difference between the two methods. SGP / features were computed considering (a) all GE detections from each
- data distribution. / Results / The average MAE for IC and FC across all trials were 0.0391s and / 0.0691s respectively. When considering all the GEs of each method, / significant differences between both methods were found in all
- 0.0691s respectively. When considering all the GEs of each method, / significant differences between both methods were found in all / groups, except for stride regularity and step symmetry in young / controls, and step regularity, symmetry, and stride regularity in both / healthy and faller elderly groups (see Table 1). When comparing
- significant differences between both methods were found in all / groups, except for stride regularity and step symmetry in young / controls, and step regularity, symmetry, and stride regularity in both / healthy and faller elderly groups (see Table 1). When comparing / both libraries for closely matching GE detections, significant results
- Eighteen children with unilateral CP (11 boys; age 10.9±2.2 / years; GMFCS I/II: 16/2) and 18 TD (10 boys; age 11.3±2.7 years) / walked barefoot without assistance at self-selected speed on a flat / and uneven ground (Terrasensa, Hübner GmbH, Germany). Surface / electromyography (EMG) of the semitendinosus, vastus lateralis,
- A representative EMG trial was identified for each subject across all / gait cycles (GC).[3] EMG data were high-pass filtered (Butterworth, / 20Hz, 4.order), rectified, enveloped (low-pass Butterworth, 5Hz, 4. / order) and amplitude-normalised to maximum activation during / GC4. For each subject, the explained variance of one synergy
- order) and amplitude-normalised to maximum activation during / GC4. For each subject, the explained variance of one synergy / (VAF1) was extracted using Non-Negative Matrix factorization.[4– / 6] A linear mixed-effects model with fixed effects for group, ground / condition, interaction of group by ground and side (nested within
- 6] A linear mixed-effects model with fixed effects for group, ground / condition, interaction of group by ground and side (nested within / group) and random effects for subject was fitted to VAF1 and / controlled for speed (significance level, p≤0.05): / ESMAC Abstracts 2024 for Gait Posture Gait & Posture 113 (2024) 1–273

**Number snippets (context)**
- 0.0391s … groups, except for stride regularity and step symmetry in
- 0.0691s … contro
- 20Hz … (VAF1) was
- 5Hz … 6] A

**Count snippets (context)**

## 30.pdf
- doi: `10.3390/s22103859https://www.mdpi.com/journal/sensors`
- year_guess: `2022`

**Keyword snippets**
- Citation: Romijnders, R.; / Warmerdam, E.; Hansen, C.; Schmidt, / G.; Maetzler, W. A Deep Learning / Approach for Gait Event Detection / from a Single Shank-Worn IMU:
- published maps and institutional afﬁl- / iations. / Copyright: © 2022 by the authors. / Licensee MDPI, Basel, Switzerland. / This article is an open access article
- , Elke Warmerdam 2 / , Clint Hansen 1 / , Gerhard Schmidt 3 and Walter Maetzler 1,* / 1 Department of Neurology, Kiel University, 24105 Kiel, Germany; r.romijnders@neurologie.uni-kiel.de (R.R.); / c.hansen@neurologie.uni-kiel.de (C.H.)
- 3 Institute of Electrical Engineering and Information Technology, Faculty of Engineering, Kiel University, / 24143 Kiel, Germany; gus@tf.uni-kiel.de / * Correspondence: w.maetzler@neurologie.uni-kiel.de / Abstract: Many algorithms use 3D accelerometer and/or gyroscope data from inertial measurement / unit (IMU) sensors to detect gait events (i.e., initial and final foot contact). However, these algorithms
- 24143 Kiel, Germany; gus@tf.uni-kiel.de / * Correspondence: w.maetzler@neurologie.uni-kiel.de / Abstract: Many algorithms use 3D accelerometer and/or gyroscope data from inertial measurement / unit (IMU) sensors to detect gait events (i.e., initial and final foot contact). However, these algorithms / often require knowledge about sensor orientation and use empirically derivedthresholds. As align-
- little knowledge on sensor location and orientation, e.g., a convolutional neural network-based deep / learning model. Therefore, 157 participants from healthy and neurologically diseased cohorts walked / 5 m distances at slow, preferred, and fast walking speed, while data were collected from IMUs on / the left and right ankle and shank. Gait events were detected and stride parameters were extracted / using a deep learning model and an optoelectronic motion capture (OMC) system for reference. The
- learning model. Therefore, 157 participants from healthy and neurologically diseased cohorts walked / 5 m distances at slow, preferred, and fast walking speed, while data were collected from IMUs on / the left and right ankle and shank. Gait events were detected and stride parameters were extracted / using a deep learning model and an optoelectronic motion capture (OMC) system for reference. The / deep learning model consisted of convolutional layers using dilated convolutions, followed by two
- 5 m distances at slow, preferred, and fast walking speed, while data were collected from IMUs on / the left and right ankle and shank. Gait events were detected and stride parameters were extracted / using a deep learning model and an optoelectronic motion capture (OMC) system for reference. The / deep learning model consisted of convolutional layers using dilated convolutions, followed by two / independent fully connected layers to predict whether a time step corresponded to the event of
- independent fully connected layers to predict whether a time step corresponded to the event of / initial contact (IC) or ﬁnal contact (FC), respectively. Results showed a high detection rate for both / initial and ﬁnal contacts across sensor locations (recall ≥92%, precision ≥97%). Time agreement / was excellent as witnessed from the median time error (0.005 s) and corresponding inter-quartile / range (0.020 s). The extracted stride-speciﬁc parameters were in good agreement with parameters
- initial and ﬁnal contacts across sensor locations (recall ≥92%, precision ≥97%). Time agreement / was excellent as witnessed from the median time error (0.005 s) and corresponding inter-quartile / range (0.020 s). The extracted stride-speciﬁc parameters were in good agreement with parameters / derived from the OMC system (maximum mean difference 0.003 s and corresponding maximum / limits of agreement (−0.049 s, 0.051 s) for a 95% conﬁdence level). Thus, the deep learning approach
- derived from the OMC system (maximum mean difference 0.003 s and corresponding maximum / limits of agreement (−0.049 s, 0.051 s) for a 95% conﬁdence level). Thus, the deep learning approach / was considered a valid approach for detecting gait events and extracting stride-speciﬁc parameters / with little knowledge on exact IMU location and orientation in conditions with and without walking / pathologies due to neurological diseases.
- with changes in spatiotemporal gait parameters. Similarly, temporal gait parameters are / different for stroke patients [6,7] and patients with multiple sclerosis [8,9] when compared / to healthy controls. To objectively quantify gait deﬁcits, stride-speciﬁc parameters such / as stride time or stride length are often used [10]. The beginning and end of a stride are / determined from two successive initial contacts (ICs) of the same foot [ 11,12]. The IC is
- different for stroke patients [6,7] and patients with multiple sclerosis [8,9] when compared / to healthy controls. To objectively quantify gait deﬁcits, stride-speciﬁc parameters such / as stride time or stride length are often used [10]. The beginning and end of a stride are / determined from two successive initial contacts (ICs) of the same foot [ 11,12]. The IC is / when the foot contacts the ground and together with the instant at which the foot leaves the
- determined from two successive initial contacts (ICs) of the same foot [ 11,12]. The IC is / when the foot contacts the ground and together with the instant at which the foot leaves the / ground (ﬁnal contact, FC), each stride can be divided in a stance and swing phase [13,14]. / Sensors 2022, 22, 3859. https://doi.org/10.3390/s22103859 https://www.mdpi.com/journal/sensors
- Sensors 2022, 22, 3859 2 of 15 / The events of IC and FC, also referred to as gait events, are commonly determined using / force or pressure measuring devices [14] or marker-based optoelectronic motion capture / systems (OMC; henceforth referred to as the marker-based system or method) [15,16]. These / systems are relatively expensive and restricted to usage in expertise laboratories [17,18].
- worn on a lower limb (e.g., shank or foot) compared to an IMU worn on the low back[26–28]. / In order to get from abstract IMU sensor readings to clinically relevant gait parameters / (i.e., from accelerations and angular velocities to stride times) [10], different algorithmic / approaches have been developed in the last twenty years of clinical gait research. A recent / study evaluated a cross-section of these algorithms for different sensor locations on the
- detection of freezing of gait [48], and prediction of spatiotemporal gait parameters in people / with osteoarthritis and total knee arthroplasty [49]. DL was used to detect gait events from / marker-based motion capture and showed improved performance when compared to con- / ventional, often heuristics-based, algorithms [50–52]. Another study used a DL approach / to detect gait events from either three IMUs (worn on the low back, and both ankles) or a
- of a DL approach for detecting gait events in a heterogeneous cohort of healthy and / neurodegenerative diseases at multiple self-selected walking speeds from short walking / distances using a single sensor setup that can be worn on either side, either laterally just / above the ankle joint or proximally just below the knee joint. / The structure of the paper is as follows: in the Material and Methods section the data
- The structure of the paper is as follows: in the Material and Methods section the data / collection, data pre-processing, and the model architecture are introduced. The Results / section presents the results from gait event detection and the subsequently extracted stride-
- (stroke), people with multiple sclerosis (MS; according to the McDonalds criteria [ 56]), / people with chronic low back pain (cLBP), and people with diagnoses not ﬁtting in any / aforementioned groups or disorders with no explicit diagnosis (other) (Table 1). Inclusion / criteria were an age of 18 years or older and the ability to walk independently without / a walking aid. Participants were excluded from the study with a Montreal Cognitive

**Number snippets (context)**
- 0.005s … derived from the OMC system (maximum mean difference 0.003 s a
- 0.020s … limits of agreement (−0.
- 0.003s … was considered a valid approach for detecting gait events and ext
- 0.049s … with little knowledge
- 0.051s … with little knowledge on exact
- 200Hz … system (Qualisys AB, Göteborg, Sweden) at a sampling frequency of 200 Hz. IMU data
- 20Hz … were di
- 2s … t
- 1s … trials, Table 2).
- 0.005s … 200 Hz). The IQR was at most 0.020 s, corresponding to four sample periods.
- 200Hz … 200 Hz). The IQR was at most 0.020 s, corresponding to four sample periods.
- 0.020s … 200 Hz). The IQR was at most 0.020 s, corresponding to four sample periods.
- 0.005s … Right ank
- 200Hz … Right s
- 0.003s … all sensor locations, the limits of agreement, based on a 95% conﬁdence interva
- 0.049s … stride time 0.001 ( −0.0
- 0.051s … s
- 0.011s … transfemora
- 0.022s … transfemoral amputee the mean error was 0.012 s
- 0.017s … limb [33]. The median and IQR of th
- 0.016s … limb [33]. The median and IQR of the time errors of the
- 0.012s … range as previously found by [53], and time errors were small
- 0.024s … range as previously found by [53], and time errors were smaller than previously re
- 0.011s … The main limitations of the current study were t
- 0.011s … The main limitations of the current study were that only wal

**Count snippets (context)**
- 157 participants … the left and right ankle and s
- 157 participants … t
- 2 steps … Figure 1. Schematic depiction (Picture from: https://www.vecteezy.com/free-ve
- 2 steps … Figure 1. Schematic depiction (Picture from: https://www.vecteezy.com/free-vector/man-w
- n = 1 … Similarly, the data from all D sensor channels at a given time instant n, were denoted by
- 10 participants … we are preparing the open-source release of all data fr

## 31.pdf
- doi: `10.3390/s21123989AcademicEditor:MarcoIosaReceived:21April2021Accepted:4June2021Published:9June2021Publisher`
- year_guess: `2021`

**Keyword snippets**
- Article / Evaluating the Impact of IMU Sensor Location and Walking / Task on Accuracy of Gait Event Detection Algorithms / Wesley Niswander and Kimberly Kontson * / /gid00030/gid00035/gid00032/gid00030/gid00038/gid00001/gid00033/gid00042/gid00045/gid00001
- Evaluating the Impact of IMU Sensor / Location and Walking Task on / Accuracy of Gait Event Detection / Algorithms. Sensors 2021, 21, 3989. / https://doi.org/10.3390/s21123989
- published maps and institutional afﬁl- / iations. / Copyright: © 2021 by the authors. / Licensee MDPI, Basel, Switzerland. / This article is an open access article
- Abstract: There are several algorithms that use the 3D acceleration and/or rotational velocity vectors / from IMU sensors to identify gait events (i.e., toe-off and heel-strike). However, a clear understanding / of how sensor location and the type of walking task effect the accuracy of gait event detection / algorithms is lacking. To address this knowledge gap, seven participants were recruited (4M/3F; / 26.0 ±4.0 y/o) to complete a straight walking task and obstacle navigation task while data were
- are several studies that have focused on the use of IMUs to characterize gait metrics in / clinical populations such as individuals with Parkinson’s disease, stroke, and spinal cord / injury [2–4]. The most commonly reported gait events are heel strike (initial contact) and / toe off (ﬁnal contact) which enable the calculation of spatiotemporal metrics including / cadence, stride time, stance time, and swing time [3,5–8].
- clinical populations such as individuals with Parkinson’s disease, stroke, and spinal cord / injury [2–4]. The most commonly reported gait events are heel strike (initial contact) and / toe off (ﬁnal contact) which enable the calculation of spatiotemporal metrics including / cadence, stride time, stance time, and swing time [3,5–8]. / Despite the interest in using IMUs to measure spatiotemporal gait metrics, there is
- injury [2–4]. The most commonly reported gait events are heel strike (initial contact) and / toe off (ﬁnal contact) which enable the calculation of spatiotemporal metrics including / cadence, stride time, stance time, and swing time [3,5–8]. / Despite the interest in using IMUs to measure spatiotemporal gait metrics, there is / little consensus on the best algorithmic approach to accomplish this. One research group
- little consensus on the best algorithmic approach to accomplish this. One research group / recently published a literature review that identiﬁed 17 different algorithms for identifying / heel strike and toe off gait events during over ground walking [ 2] and conducted an / analysis of these 17 gait event detection algorithms during gait in water [9]. Many of these / algorithms use maxima/minima of the acceleration and/or rotational velocity signals in
- algorithms use maxima/minima of the acceleration and/or rotational velocity signals in / one plane [3–5,7,10–12] or determine the zero crossing of a relevant signal to identify the / heel strike and toe off gait events [ 8,13]. Adding further convolution, many algorithms / were developed to work with sensors mounted to speciﬁc locations on the lumbar spine, / shank, and foot. Although limited previous works have noted that sensors mounted on
- Sensors 2021, 21, 3989 2 of 14 / for gait event detection applications [2], a robust systematic evaluation of the impact of / different sensor locations on the accuracy of various gait event detection algorithms is / poorly documented [14] with very little information about differences between shank and / foot mounted sensors.
- shown that more than 30% of walking time during community ambulation is spent along / curved trajectories [17,18]. However, it is less clear how these curved trajectories impact / the accuracy of various gait detection algorithms. One recent study investigated the impact / of curved walking, turning, and cognitive load on detection performance of gait events / using shank-mounted IMUs [19]. Results showed that detection performance was adequate
- order to determine the impact of these walking tasks on algorithm performance. The / results from this study will bolster the body of knowledge on IMU gait measurement / and identify algorithm and location combinations with higher accuracy. Furthermore, / the addition of a curved walking task makes the results of this study more applicable to / real-world ambulation. This has implications in both research and clinical settings. These
- clinical implementation, these results could facilitate the adoption of at-home monitoring / of patients. At-home monitoring using IMUs is gaining interest, making the demonstration / of gait event detection accuracy with IMUs during a wide range of gait motions a topic of / importance [21,22]. / 2. Materials and Methods
- rotational velocity data from participants as they performed two walking tasks. Data / from these sensors were processed using the accompanying MT Manager software. The / human 46.1 ﬁlter was used and Fs = 60 Hz. Based on results from a literature search, ﬁve / common sensor locations on the foot and shank were identiﬁed: shin bone (shin), middle / lateral shank (MLS), lower lateral shank (LLS), heel, and dorsal foot (DFoot) (Table 1). Each
- The names of each sensor are shown next to the sensor. / A 16-foot instrumented pressure walkway from Protokinetics was also used in the / study as a reference system for determining heel strike (HS) and toe-off (TO) gait events.
- edges of the mat. The participant was asked to avoid these obstacles, which resulted in a / serpentine walking path. This was done to investigate the effects of non-straight walking / on the accuracy of the algorithms. / 2.4. Gait Event Detection Algorithms / The same literature search to determine common sensor locations on the lower body
- reported using variations of these algorithms [4,5,10,11,33,38]. These algorithms look at / minima in the medial-lateral rotational velocity signal. These minima occur before and / after a large peak occurring during mid-swing and are used to estimate the timing of HS / and TO. / The second type of algorithm looks at rotational velocity zero crossing. Again, the
- The second type of algorithm looks at rotational velocity zero crossing. Again, the / medial-lateral axis of the signal is used. This algorithm looks for where the rotational / velocity signal crosses zero before and after the mid-swing peak. A few sources have / utilized this approach in determining HS and TO [7,8,13,39]. / The last three types of algorithms used acceleration features to identify gait events.
- velocity update technique (ZUPT) which has been described by multiple sources [7]. This / method is most applicable to measurement on the foot but inadequate when estimating / angles for the shank because the shank never stops moving during stance. As such, a / modiﬁed ZUPT method was used when implementing SIacc/APacc for the two sensors on / the shank. This modiﬁed method estimates points of ﬂat foot as the halfway point between
- modiﬁed ZUPT method was used when implementing SIacc/APacc for the two sensors on / the shank. This modiﬁed method estimates points of ﬂat foot as the halfway point between / subsequent mid-swing peaks in the medial-lateral signal. Once the angle estimate is found, / TO is obtained as a minimum in anterior-posterior acceleration near peak plantar ﬂexion, / and HS is found as a minimum in superior-inferior acceleration near peak dorsiﬂexion.

**Number snippets (context)**
- 60Hz … lateral shank (MLS), lower lateral shank (LLS), heel, and d
- 50ms … warping [
- 20ms … warping [8]. Here, gait e
- 22.2ms … values independent of the algorithm. The heel sensor locat
- 13.2ms … values independent of the algorithm. The heel sensor location generated substantial
- 28.4ms … In comparing the accuracy across the two walking tasks, the SIacc/
- 23.8ms … algorithm. Mean absolute biases were 27.5 ms and 24 ms high
- 51ms … algorithm. Mean absolute biases were 27.5 ms and 24 ms higher for the h
- 27.5ms … algorithm. For the SIacc/APacc (type 3) algorithm applied t
- 24ms … algorithm. For the SIacc/APacc (type 3) algorithm applied to the lower
- 29.2ms … navigation task.
- 19.1ms … navigation task.
- 24.8ms … MLvel/APacc (type 4) algorithm. Mean absolute biases were 27.2 ms and 19.7 ms
- 44.2ms … for t
- 27.2ms … MLvel/APacc (type 4) algorithm. For the SIacc/APacc (type 3) algorithm applied
- 19.7ms … lowe
- 30.2ms … metric, the heel sensor yielded the lowest RMSE and mean
- 22.1ms … metric, the heel sensor yielded the lowest RMSE and mean absolute bi
- 9.2ms … types of algorithm
- 5.6ms … types of algorithms for both walking task
- 9.4ms … types of algorithms for both walking tasks. The lower lateral shank sensor location with
- 7.5ms … types of algorithms for both walking tasks. The lower lateral shank sensor location with
- 70.4ms … The use of wearable sensors such as IMUs to quantify gait characteristics in both
- 47.5ms … healthy and clinical pop
- 77.2ms … healthy and clinical populations is increasing. As such, algorithms t

**Count snippets (context)**

## 33.pdf
- doi: `10.1186/s12984-024-01405-xRESEARCHOpenAccess`
- year_guess: `2024`

**Keyword snippets**
- other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line / to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory / regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this / licence, visit http://creativecommons.org/licenses/by/4.0/. The Creative Commons Public Domain Dedication waiver (http://creativecom- / mons.org/publicdomain/zero/1.0/) applies to the data made available in this article, unless otherwise stated in a credit line to the data.
- a method for improving GE detection from IMU recordings in such cases. / Methods We recorded 10-meter gait IMU signals from 13 healthy subjects, 29 patients with multiple sclerosis, and 21 / patients with post-stroke equino varus foot. An instrumented mat was used as the gold standard. Our method detects / GEs from filtered acceleration free from gravity and gyration signals. Firstly, we use autocorrelation and pattern detec- / tion techniques to identify a reference stride pattern. Next, we apply multiparametric Dynamic Time Warping to anno-
- patients with post-stroke equino varus foot. An instrumented mat was used as the gold standard. Our method detects / GEs from filtered acceleration free from gravity and gyration signals. Firstly, we use autocorrelation and pattern detec- / tion techniques to identify a reference stride pattern. Next, we apply multiparametric Dynamic Time Warping to anno- / tate this pattern from a model stride, in order to detect all GEs in the signal. / Results We analyzed 16,819 GEs recorded from healthy subjects and achieved an F1-score of 100%, with a median
- GEs from filtered acceleration free from gravity and gyration signals. Firstly, we use autocorrelation and pattern detec- / tion techniques to identify a reference stride pattern. Next, we apply multiparametric Dynamic Time Warping to anno- / tate this pattern from a model stride, in order to detect all GEs in the signal. / Results We analyzed 16,819 GEs recorded from healthy subjects and achieved an F1-score of 100%, with a median / absolute error of 8 ms (IQR [3–13] ms). In multiple sclerosis and equino varus foot cohorts, we analyzed 6067 and 8951
- tion techniques to identify a reference stride pattern. Next, we apply multiparametric Dynamic Time Warping to anno- / tate this pattern from a model stride, in order to detect all GEs in the signal. / Results We analyzed 16,819 GEs recorded from healthy subjects and achieved an F1-score of 100%, with a median / absolute error of 8 ms (IQR [3–13] ms). In multiple sclerosis and equino varus foot cohorts, we analyzed 6067 and 8951 / GEs, respectively, with F1-scores of 99.4% and 96.3%, and median absolute errors of 18 ms (IQR [8–39] ms) and 26 ms
- Results We analyzed 16,819 GEs recorded from healthy subjects and achieved an F1-score of 100%, with a median / absolute error of 8 ms (IQR [3–13] ms). In multiple sclerosis and equino varus foot cohorts, we analyzed 6067 and 8951 / GEs, respectively, with F1-scores of 99.4% and 96.3%, and median absolute errors of 18 ms (IQR [8–39] ms) and 26 ms / (IQR [12–50] ms). / Conclusions Our results are consistent with the state of the art for healthy subjects and demonstrate a good accu-
- for example with neurological or orthopedic diseases / [7]. They allow therefore the measurement of indicators / on the gait semiology of patients, such as speed, stride / length, double-support time, and balance [8]. Some of / these features depend on the segmentation of strides
- on the gait semiology of patients, such as speed, stride / length, double-support time, and balance [8]. Some of / these features depend on the segmentation of strides / and steps. Based on the historical description of gait in / healthy subjects, 4 GE occur in a stride, in this order:
- these features depend on the segmentation of strides / and steps. Based on the historical description of gait in / healthy subjects, 4 GE occur in a stride, in this order: / Heel-Off (HO), Toe-Off (TO), Heel-Strike (HS), and / Foot-Flat (FF) [9, 10]. Two main phases are described:
- Heel-Off (HO), Toe-Off (TO), Heel-Strike (HS), and / Foot-Flat (FF) [9, 10]. Two main phases are described: / the Stance Phase (StP) when the foot is on the ground / between HS and TO, and the Swing Phase (SwP) when / the foot is in the air between TO and HS [11, 12].
- Foot-Flat (FF) [9, 10]. Two main phases are described: / the Stance Phase (StP) when the foot is on the ground / between HS and TO, and the Swing Phase (SwP) when / the foot is in the air between TO and HS [11, 12]. / To accurately identify GEs from IMU signals, many
- techniques have therefore been developed. Currently, / automatic detection of GEs on IMU recordings in healthy / subjects has achieved a high degree of accuracy and con - / tinues to improve, with many efficient algorithmic tech - / niques detecting GEs with a median absolute error of less
- patients with advanced neurological pathologies can / have particularly unstructured gaits [16–18]. For exam - / ple, Ji et al. showed a 4 times lower accuracy in detecting / the end of the step in hemiplegic subjects compared to / healthy subjects [19]. Moreover, most of the algorithms
- mic methods, and algorithm validation processes. Over / the past few years, the 3 most commonly found types of / methods have been the Hidden Markov Model (HMM) / [25], the Wavelet Transform (WT) [9], inspired by the / study of ECGs, and rule-based detections (RBD) utilizing
- participants had to be mobile and able to walk 4 sets of / 20  m with u-turn with a 3-minute break between each / set, with or without medical assistance. Patients who / were unable to walk, had a history of ankle or foot sur - / gery, or had a history that could alter gait were excluded.
- A 6-meter  GAITRite® walkway (GR) was placed in a / wide corridor of the hospital. The acquisition frequen - / cies for XS and GR were 100 Hz and 120 Hz, respectively. / Both systems were time-synchronized with the Awinda / Recording and Docking Station to within 10 µs.
- angular velocities, and 3D magnetic fields). To improve / the quality of the signal, a low-pass Butterworth filter of / order 8 with a cut-off frequency of 14Hz is applied. This / filter setting is consistent with the trends reported in the / literature [35].
- tact (FC) data. If the quality of the walk permits, auto - / matic segmentation is performed. In cases where manual / assistance is required, an expert is consulted. In either / case, a visual inspection is conducted by the expert from / GR signals and videos if available. The expert has the
- without gyration or GR sensors turned on away from the / footprint. Criteria for the exclusion of an experience or / stride annotated by the GR are predetermined and out - / lined below: / • Logistical criteria that can invalidate an experiment:
- Page 4 of 17Voisard et al. Journal of NeuroEngineering and Rehabilitation          (2024) 21:104 / close to the end of the recording (duration less than / the average duration of a stride), or obvious visual / errors identified by the expert. / Data of interest

**Number snippets (context)**
- 8ms … GEs, respectively, with F1-scores of 99.4% and 96.3%, and median absolute errors of 18 ms (IQR [8–3
- 18ms … racy in GEs detection for pathologi
- 26ms … racy in GEs detection for pathological patients. Therefore, o
- 100Hz … c
- 120Hz … comfortable
- 10ms … the mat, and the exp
- 6ms … without footwear. In some cases, p
- 14Hz … is utilized to obtain the initial contact (IC)
- 0.5s … eve
- 100Hz … designed as J and
- 29MS … gait characteristics, Table
- 8ms … The median /Delta1 TO was 23 ms (I
- 7ms … median /Delta1 HS was 15 ms
- 23ms … Fig. 9 Walking speed distribution for each cohort. D
- 15ms … Fig. 10 Flowchart of th
- 27ms … F
- 25ms … Fig.  11. The details for each patient or subject inclu
- 13ms … < 0.0001). For MS and EVF, the F1-scores were sa
- 10ms … were
- 10ms … ological subjects, our results show moderate imp
- 20ms … [47]. At last, some

**Count snippets (context)**
- n = 13 … E
- n = 29 … EDSS – 6 [2–7
- n = 21 … Table 2 G
- n = 13 … Steps per exp (IQR) 8 (7–8) 27 (22–36) 17 (13–22)
- n = 29 … Steps per exp (IQR) 8 (7–8) 27 (22–36) 17 (13–22)
- n = 21 … Steps per exp (IQR) 8 (7–8) 27 (22–36) 17 (13–22)
- 4180
Steps … Steps per exp (IQR) 8 (7–8) 27 (22–36) 17 (13–22)
- n = 16819 … HS events
- n = 6067 … HS events 8409 3065 4570
- n = 8951 … Median /Delta1

## 35.pdf
- doi: `10.3390/s23198276AcademicEditor:GiovanniSaggioReceived:30August2023Revised:2October2023Accepted:3October2023Published:6October2023Copyright`
- year_guess: `2023`

**Keyword snippets**
- Accepted: 3 October 2023 / Published: 6 October 2023 / Copyright: © 2023 by the authors. / Licensee MDPI, Basel, Switzerland. / This article is an open access article
- of gait phases during both constant speed locomotion and dynamic speed changes. Experimental / veriﬁcation demonstrates that the proposed method offers smooth, continuous, and repetitive gait / phase estimation when compared to conventional approaches such as the phase portrait method / and time-based estimation. The proposed method achieved a 48% reduction in gait phase deviation / compared to time-based estimation and a 48.29% reduction compared to the phase portrait method.
- phase estimation when compared to conventional approaches such as the phase portrait method / and time-based estimation. The proposed method achieved a 48% reduction in gait phase deviation / compared to time-based estimation and a 48.29% reduction compared to the phase portrait method. / The proposed algorithm is integrated within the GPEM, allowing for its versatile application in / controlling gait assistive robots without incurring additional computational burden. The results of
- for this purpose. One of the most effective methods involves using foot pressure data / obtained through force sensing resistors or pneumatic sensors [ 15–17]. The approach / enables the classiﬁcation of stance and swing phases and the estimation of subdivided gait / events. However, these sensors lack durability due to repetitive impacts from the ground / and cannot provide meaningful information during the swing phase, which constitutes
- enables the classiﬁcation of stance and swing phases and the estimation of subdivided gait / events. However, these sensors lack durability due to repetitive impacts from the ground / and cannot provide meaningful information during the swing phase, which constitutes / approximately half of the gait cycle. / In recent years, there has been a growing trend in research to predict the gait phase
- using continuous and intuitive kinematic data [ 18–25]. Kinematic data can be obtained / through encoders attached to exoskeletal joints [18–20], IMUs located on human lower-limb / segments [4,21–23], or by fusing both [24,25]. An adaptive Frequency Oscillator (AFO) has / been implemented to estimate the current phase of repetitive human motion, i.e., the gait / phase [8,18,26–28]. Especially, Some researchers have improved the performance of the
- been implemented to estimate the current phase of repetitive human motion, i.e., the gait / phase [8,18,26–28]. Especially, Some researchers have improved the performance of the / AFO-based algorithm by adopting a function that resembles the actual joint angle as a / basis function instead of a simple sinusoidal function [26]. However, these methods require / individual tuning and are challenging to apply to real robot applications because if the
- technology has been actively incorporated into gait phase estimation studies [24,25,29,30]. / However, ML-based gait phase estimation requires a large amount of data to ensure / accuracy, and accuracy may be limited when the subjects change. / The use of phase portrait is an alternative approach for estimating the gait phase. This / method plots a joint angle and its differential value or integral value each on the x-axis and
- However, ML-based gait phase estimation requires a large amount of data to ensure / accuracy, and accuracy may be limited when the subjects change. / The use of phase portrait is an alternative approach for estimating the gait phase. This / method plots a joint angle and its differential value or integral value each on the x-axis and / y-axis to create a circular-shaped graph(portrait) that represents a user’s walking pattern.
- be a critical problem in real-world applications. / This paper proposes a speed-adaptive online gait phase estimation algorithm based on / the phase portrait method using the thigh flexion/extension angle. To estimate an undis- / torted gait phase in real-time, we introduce a gait frequency adaptive low-pass filter (GFAF), / which maintains a consistent phase delay regardless of the gait speed. This consistent phase
- which maintains a consistent phase delay regardless of the gait speed. This consistent phase / delay introduced by GFAF can be easily compensated for. Another consideration of the / phase portrait-based method is the smoothness of the gait phase. The normalization process / is needed to unify the two variables on the x and y axes. In the real-time algorithm, data / such as the maximum/minimum values of the kinematic data in the previous stride are
- phase portrait-based method is the smoothness of the gait phase. The normalization process / is needed to unify the two variables on the x and y axes. In the real-time algorithm, data / such as the maximum/minimum values of the kinematic data in the previous stride are / utilized and updated in every stride during the normalization process. When the update / occurs, the phase portrait and the gait phase can become discontinuous at varying walking
- is needed to unify the two variables on the x and y axes. In the real-time algorithm, data / such as the maximum/minimum values of the kinematic data in the previous stride are / utilized and updated in every stride during the normalization process. When the update / occurs, the phase portrait and the gait phase can become discontinuous at varying walking / speeds. To ensure a smooth gait phase, we revise the normalization process in this paper.
- such as the maximum/minimum values of the kinematic data in the previous stride are / utilized and updated in every stride during the normalization process. When the update / occurs, the phase portrait and the gait phase can become discontinuous at varying walking / speeds. To ensure a smooth gait phase, we revise the normalization process in this paper. / Moreover, to implement the online gait phase algorithm, we design a hardware module for
- Moreover, to implement the online gait phase algorithm, we design a hardware module for / gait phase estimation. / 2. Ofﬂine Gait Phase Portrait Method / The gait phase estimation algorithm employed in this paper is based on the phase / portrait of the thigh angle. A phase portrait is a visual representation of a system’s trajec-
- 2. Ofﬂine Gait Phase Portrait Method / The gait phase estimation algorithm employed in this paper is based on the phase / portrait of the thigh angle. A phase portrait is a visual representation of a system’s trajec- / tory in the phase plane, where the two axes depict the values of its two state variables. / In this paper, the system is the human gait system, and we employ the thigh angle and
- its differentiation as the two state variables. The thigh angle (θ) is deﬁned in the sagittal / plane with respect to the ground’s normal line, with positive values representing ﬂexion, / as illustrated in Figure 1a. The phase portrait of a gait is constructed by setting the thigh / angle as the x-axis and the angular velocity of the thigh as the y-axis. / Although detailed movements may vary depending on subjects, gait environments,
- angle as the x-axis and the angular velocity of the thigh as the y-axis. / Although detailed movements may vary depending on subjects, gait environments, / and strides, from a macroscopic perspective, the thigh exhibits periodic movement during / gait. This periodicity is applicable to individuals with different gait types, including normal / and abnormal gaits. In all gait patterns, the thigh movement generates periodic outputs,
- and abnormal gaits. In all gait patterns, the thigh movement generates periodic outputs, / including angle and angular velocity.Figure 1b illustrates the gait phase estimation algorithm / based on the phase portrait. When the thigh angle and thigh angular velocity in the time / domain are transformed into the phase plane, a phase portrait represented by the black solid / line moves periodically in a clockwise direction. Using this plot, the gait phase can be estimated
- including angle and angular velocity.Figure 1b illustrates the gait phase estimation algorithm / based on the phase portrait. When the thigh angle and thigh angular velocity in the time / domain are transformed into the phase plane, a phase portrait represented by the black solid / line moves periodically in a clockwise direction. Using this plot, the gait phase can be estimated / as the angle with respect to the x-axis of the portrait, which is calculated as

**Number snippets (context)**
- 1.5Hz … increase in phase delay as
- 1ms … not just for the gait phase estimation algorithm but al

**Count snippets (context)**
- 400 strides … in

