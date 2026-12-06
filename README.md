# progree-ai-internship

**Name:** Asma Muneer
**Student ID:** B11/289

This repository contains my work for the Artificial Intelligence internship at Progree.

## Task 2: Multi-Class Text Sentiment Classifier

A Python model that classifies tweets into **negative, neutral and positive** sentiment.

### Method
1. **Preprocessing:** lowercase, remove links, mentions and punctuation, remove stop-words, lemmatization (NLTK)
2. **Features:** TF-IDF (5000 features, unigrams and bigrams)
3. **Model:** Logistic Regression (balanced class weights)
4. **Evaluation:** precision, recall, F1-score and confusion matrix

### Dataset
TweetEval (Sentiment), downloaded automatically using the Hugging Face `datasets` library.

### Results

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| negative | 0.50 | 0.67 | 0.57 |
| neutral | 0.68 | 0.59 | 0.63 |
| positive | 0.69 | 0.68 | 0.68 |

**Macro F1:** 0.6295  |  **Weighted F1:** 0.6389  |  **Accuracy:** 0.64

![Confusion Matrix](confusion_matrix.png)

### How to run
```
pip install datasets nltk scikit-learn pandas matplotlib
python sentiment_classifier.py
```

### Files
- `sentiment_classifier.py`: full code
- `confusion_matrix.png`: confusion matrix of the results








---

## Task 3: Heuristic Graph Pathfinding Agent Search Engine

A pathfinding agent that finds the shortest path through grid mazes using **Dijkstra's algorithm** and **A\* Search** (Manhattan heuristic), and compares them.

### Setup
- Grid sizes: 10x10, 30x30, 50x50, 100x100
- Obstacle densities: 10%, 20%, 30%
- Movement: 4 directions, start at top-left, goal at bottom-right
- Metrics: steps, expanded nodes, runtime (ms)

### Key Results

| Grid | Obstacles | Algorithm | Steps | Expanded nodes | Runtime (ms) |
|---|---|---|---|---|---|
| 100x100 | 30% | Dijkstra | 204 | 6874 | 190.56 |
| 100x100 | 30% | A* | 204 | 2439 | 66.95 |
| 50x50 | 30% | Dijkstra | 106 | 1599 | 99.93 |
| 50x50 | 30% | A* | 106 | 585 | 58.80 |

Full results for all 12 tests are in `progree-task3/results.csv`.

### Findings
- Both algorithms found paths of the same length, so both are optimal.
- A* expanded fewer nodes in every test, about 65% fewer on the 100x100 grid with 30% obstacles.
- A* was faster in 8 of 12 tests. In low-density grids the heuristic calculation can cost more than it saves.

### Path Visualization (50x50 grid)
![Path Visualization](progree-task3/path_visualization.png)

### Expanded Nodes Comparison
![Comparison](progree-task3/comparison.png)

### How to run
```
pip install numpy matplotlib
python pathfinding_agent.py
```

### Files
- `progree-task3/pathfinding_agent.py`: full code
- `progree-task3/results.csv`: results of all tests
- `progree-task3/path_visualization.png`: Dijkstra vs A* paths
- `progree-task3/comparison.png`: expanded nodes chart





---

## Task 4: Computer Vision Object Detector and Frame-By-Frame Segmenter Pipeline

A video processing pipeline built with **OpenCV** and **YOLOv8** that extracts shapes and detects objects frame by frame.

### Pipeline
1. Gaussian blur (5x5)
2. Adaptive threshold
3. Contours filtered by pixel area (500 to 50000)
4. YOLOv8n object detection
5. Overlay of shape count, class counts and FPS on each frame

### Results (test video: 375 frames)

| Measure | Value |
|---|---|
| Average FPS | 3.41 |
| Segmentation time per frame | 30.45 ms |
| YOLO time per frame | 277.85 ms |
| Shapes per frame | 19.92 |
| Detections per frame | 3.22 |

### Findings
- YOLO took about 90% of the processing time per frame, because it ran on the CPU.
- The small YOLOv8n model made mistakes on a cluttered desk. For example, the laptop was often labelled as a "book".

### Performance Graph
![Performance graph](progree-task4/metrics.png)

### How to run
```
pip install opencv-python ultralytics matplotlib numpy
python cv_pipeline.py --source video.mp4 --show
```

### Files
- `progree-task4/cv_pipeline.py`: full code
- `progree-task4/metrics.csv`: per-frame metrics
- `progree-task4/metrics.png`: FPS and time graph
