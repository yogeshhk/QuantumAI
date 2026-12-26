# Project ideas

What could be built next. Nothing here is a result, and nothing is marked for implementation yet.

The starting points come from the study lists in one survey (below, "the survey"):

> R. M. Devadas and Sowmya T, "Quantum machine learning: A comprehensive review of integrating AI with quantum
> computing for computational advancements", MethodsX 14 (2025) 103318.
> [doi:10.1016/j.mex.2025.103318](https://doi.org/10.1016/j.mex.2025.103318)

The ideas are written in our own words and scaled down to a simulator. The original works are named as the survey lists
them; **we have not read them**, so read one before building on it, and do not take its results as given.

Rules for every idea: run on a simulator, put a tuned classical baseline on the same split beside it, and report a
number only if a script produced it. Datasets are downloaded by you, never committed, and their licence is checked
first. Health ideas are learning exercises, not diagnostic tools.

## Kernels and support vector machines

| Idea | Original work |
|---|---|
| Breast-cancer classification with a quantum kernel, using a genetic multi-objective search to choose settings | J. P. et al. (2024), [doi:10.1049/qtc2.12113](https://doi.org/10.1049/qtc2.12113) |
| A toy weather-style differential equation solved with a trainable circuit, against a classical solver | Jaderberg et al. (2024), [doi:10.1103/physreva.110.052423](https://doi.org/10.1103/physreva.110.052423) |
| Air-quality prediction with a quantum-kernel SVM; study how cost grows with the number of rows | Farooq et al. (2024), [doi:10.1038/s41598-024-69663-2](https://doi.org/10.1038/s41598-024-69663-2) |
| Kernel classification and regression with shallow circuits, with and without simulated noise | Suzuki, Hasebe and Miyazaki (2024), [doi:10.1007/s42484-024-00165-0](https://doi.org/10.1007/s42484-024-00165-0) |
| EEG-based screening exercise: PCA to a few features, then a quantum feature map | Aksoy et al. (2024), [doi:10.1007/s10916-024-02048-0](https://doi.org/10.1007/s10916-024-02048-0) |
| Sweep quantum-kernel hyperparameters over several datasets and see which ones matter | Egginger, Sakhnenko and Lorenz (2024), [doi:10.1007/s42484-024-00172-1](https://doi.org/10.1007/s42484-024-00172-1) |
| Multiclass land-cover classification written as a QUBO, solved by simulated annealing | Delilbasic et al. (2024), [doi:10.1109/jstars.2023.3336926](https://doi.org/10.1109/jstars.2023.3336926) |
| Compare several feature maps on one public medical dataset | Akpinar, Islam and Oduncuoglu (2024), [arXiv:2407.09930](https://arxiv.org/abs/2407.09930) |

## Nearest neighbours

| Idea | Original work |
|---|---|
| Distance estimated from measurements: how accuracy changes with the number of shots | Zardini, Blanzieri and Pastorello (2024), [doi:10.1007/s42484-024-00155-2](https://doi.org/10.1007/s42484-024-00155-2) |
| Neighbours under Mahalanobis distance, on features with very different spreads | Gao et al. (2022), [doi:10.3389/fphy.2022.1047466](https://doi.org/10.3389/fphy.2022.1047466) |
| A polar-coordinate distance measure in place of the usual one | Feng et al. (2023), [doi:10.3390/e25010127](https://doi.org/10.3390/e25010127) |
| Split the search into parts (divide and conquer) to keep each circuit small | Gong et al. (2024), [doi:10.1002/qute.202300221](https://doi.org/10.1002/qute.202300221) |
| Hamming-distance neighbours for data with discrete features | Li et al. (2021), [doi:10.1007/s11128-021-03361-0](https://doi.org/10.1007/s11128-021-03361-0) |
| Image classification after a Karhunen-Loeve transform reduces the features | Zhou et al. (2021), Int. J. Theor. Phys. 60, 1209-1224 |
| Short-text classification with a hybrid nearest-neighbour pipeline | Zeguendry, Jarir and Quafafou (2024), Adv. Quantum Technol. 7, 2400122 |
| Categorical data represented as tensor-network states | Ma, Song and Zhang (2021), Int. J. Theor. Phys. 60, 1164-1174 |
| Similarity by the SWAP test; count the true cost of loading the data | Maldonado-Romo et al. (2024), Mathematics 12, 1872 |
| Handwritten-digit recognition with a small number of qubits | Wang et al. (2019), Int. J. Theor. Phys. 58, 2331-2340 |

## Neural networks

| Idea | Original work |
|---|---|
| Hybrid image classifier with several small circuits in parallel, on MNIST | Senokosov et al. (2023), [arXiv:2304.09224](https://arxiv.org/abs/2304.09224) |
| Orthogonal layers for medical image classification, ideal against noisy simulation | Landman et al. (2022), [doi:10.22331/q-2022-12-22-881](https://doi.org/10.22331/q-2022-12-22-881) |
| Predict one molecular property with a small circuit, as a drug-discovery exercise | Smaldone et al. (2024), [arXiv:2409.15645](https://arxiv.org/abs/2409.15645) |
| Federated training across simulated clients with networks whose size can be reduced | Park, Jung and Kim (2024), [doi:10.1109/access.2024.3392429](https://doi.org/10.1109/access.2024.3392429) |
| Biomarker classification from pathway features, with noise included | Nguyen (2024), [doi:10.1186/s12859-024-05755-0](https://doi.org/10.1186/s12859-024-05755-0) |
| Multiclass image classification with more than one input copy per sample | Bai and Hu (2024), [doi:10.1016/j.cjph.2024.03.026](https://doi.org/10.1016/j.cjph.2024.03.026) |
| Network intrusion detection, with a certainty score for each prediction | Kukliansky et al. (2024), [doi:10.1109/tqe.2024.3359574](https://doi.org/10.1109/tqe.2024.3359574) |
| Small invertible generative model on simulated physics data | Rousselot and Spannowsky (2024), [doi:10.21468/scipostphys.16.6.146](https://doi.org/10.21468/scipostphys.16.6.146) |
| Image classification using projected quantum kernel features as network input | J. et al. (2022), [doi:10.1109/icscds53736.2022.9760943](https://doi.org/10.1109/icscds53736.2022.9760943) |
| Small quantum convolutional network: normal against pneumonia images | Khatoniar et al. (2024), [doi:10.1109/tqcebt59414.2024.10545121](https://doi.org/10.1109/tqcebt59414.2024.10545121) |

## Already built

These come from our own plan, not from the survey: [portfolio optimisation](../code/portfolio-optimisation/),
[delivery routing](../code/delivery-routing/), [kernel SVM](../code/kernel-svm/),
[nearest neighbours](../code/nearest-neighbours/), [small neural network](../code/small-neural-network/),
[fraud screening](../code/fraud-screening/) and [text routing](../code/text-routing/).
