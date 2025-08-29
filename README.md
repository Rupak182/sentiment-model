# Multimodal Sentiment Analysis

A deep learning model that analyzes sentiment and emotions using text, video, and audio from the MELD dataset.

## Quick Setup



### 2. Setup Modal 

Visit the [Modal Documentation](https://modal.com/docs/guide) to know more about how set up Modal for cloud training.

Quick Modal setup:
```bash
pip install modal
modal setup
```


### 3. Run Training (Current training setup is done to train model on [Modal.com](https://modal.com/))
```bash
cd training
python train.py
```

## What It Does

- **Input**: Video files with speech
- **Output**: 
  - Emotions (7 classes): anger, disgust, fear, joy, neutral, sadness, surprise
  - Sentiment (3 classes): negative, neutral, positive

## Model Components

- **Text**: BERT for speech transcripts
- **Video**: ResNet3D for visual features  
- **Audio**: Mel-spectrograms for acoustic features



## Check Model Size
```bash
python count_parameters.py
```

## Credits

This project is based on and modified from the original work by [Andreaswt](https://github.com/Andreaswt/ai-video-sentiment-model/).

**Original Repository**: https://github.com/Andreaswt/ai-video-sentiment-model/
