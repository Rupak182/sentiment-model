import pandas as pd
import torchaudio
from transformers import AutoTokenizer
import os
import numpy as np
import cv2
import torch
import subprocess
from torch.utils.data import DataLoader
import torch.utils.data.dataloader
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio._backend.ffmpeg")

class MELDDataset:
    def __init__(self,csv_path,video_dir):
        self.video_dir = video_dir
        self.data = pd.read_csv(csv_path)
        self.tokenizer= AutoTokenizer.from_pretrained("bert-base-uncased")
#neutral, joy, sadness, anger, surprise, fear, disgust
        self.emotion_map={
                        'anger': 0, 'disgust': 1, 'fear': 2, 'joy': 3, 'neutral': 4, 'sadness': 5, 'surprise': 6
        }

        #positive, neutral, negative
        self.sentiment_map = {
                       'negative': 0, 'neutral': 1, 'positive': 2
        }

    def _extract_audio_features(self,video_path):
        audio_path= video_path.replace(".mp4",".wav")

        try:
            subprocess.run([
                'ffmpeg',
                '-i' , video_path,
                '-vn',
                '-acodec','pcm_s16le',
                '-ar','16000',
                '-ac','1',
                audio_path
            ],check=True, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
            )

            waveform,sample_rate = torchaudio.load(audio_path)

            if sample_rate != 16000:
                resampler=torchaudio.transforms.Resample(sample_rate,16000)
                waveform=resampler(waveform)
            mel_spectogram= torchaudio.transforms.MelSpectrogram(
                n_fft=1024,
                hop_length=512,
                sample_rate=16000,
                n_mels=64
                
            )

            mel_spec= mel_spectogram(waveform)

            mel_spec= (mel_spec-mel_spec.mean())/mel_spec.std()

            if mel_spec.size(2)< 300:
                padding = 300-mel_spec.size(2)
                mel_spec= torch.nn.functional.pad(mel_spec,(0,padding))

            else:
                mel_spec=mel_spec[:,:,:300]
#   (1, 64, 300) -> maybe
            return mel_spec

        except subprocess.CalledProcessError as e:
            print("Error in subprocess: ", str(e))
        except Exception as e:
            print("Error in processing audio ",str(e))
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)
    
    def _load_video_frames(self,video_path):
        frames =[]
        cap= cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("unable to run capture")
        
        try:
            ret,frame = cap.read()

            if not ret or frame is None:
                raise ValueError("unable to read video frames")
            cap.set(cv2.CAP_PROP_POS_FRAMES,0)
            while len(frames)<=30:
                ret,frame= cap.read()
                if not ret:
                    break
                frame = cv2.resize(frame,(224,224)) # why decimal
                frame = frame/255.0
                frames.append(frame)
        
        except Exception as e:
            print("Error " +str(e))
        finally:
            cap.release()

        if len(frames) == 0:
            raise("Could not extract any frame")
        
        if len(frames)<30:
            frames+=[np.zeros_like(frames[0])]*(30-len(frames))
        
        if len(frames)>30:
            frames = frames[:30]
        
        # Before permute: [frames, height, width, channels]
        # After permute: [frames, channels, height, width]
        val= torch.FloatTensor(np.array(frames)).permute(0,3,1,2)
        # print(val)
        return val
    
    def __getitem__(self,idx):
        if isinstance(idx,torch.Tensor):
            idx= idx.item()
        row = self.data.loc[idx]

        try:
            text_inputs= self.tokenizer(
                row['Utterance'],
                padding="max_length",
                max_length=128,
                return_tensors='pt',
                truncation=True
            )

            video_file_name = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4"
            video_path= os.path.join(self.video_dir,video_file_name)
            path_exists= os.path.exists(video_path)
            # print(video_path)

            # print(text_inputs)
            if not path_exists:
                raise FileNotFoundError("Video file not found")

            video_frames = self._load_video_frames(video_path)
            audio_features = self._extract_audio_features(video_path)
            # print("_______audio_____")
            # print(audio_frames)
            # print(audio_frames.shape)

            emotion_label= self.emotion_map[row['Emotion'].lower()]
            sentiment_label= self.sentiment_map[row['Sentiment'].lower()]

            return {
                "text_inputs":{
                    "input_ids":text_inputs['input_ids'].squeeze(),
                    "attention_mask":text_inputs["attention_mask"].squeeze()
                },
                'video_frames':video_frames,
                'audio_features':audio_features,
                'emotion_label':torch.tensor(emotion_label),
                'sentiment_label':torch.tensor(sentiment_label)
            }
        except Exception as e:
            print(f"Error in getting data: {str(e)}")
            # raise e
            return None

    def __len__(self):
        return len(self.data)
    
def collate_fn(batch):
    batch = list(filter(None,batch))
    return torch.utils.data.default_collate(batch)


def prepare_dataloaders(train_video_dir,train_csv,
                        test_video_dir,test_csv,
                        dev_video_dir,dev_csv,
                        batch_size=32
                        ):
    
    train_dataset=MELDDataset(train_csv,train_video_dir)
    dev_dataset =MELDDataset(dev_csv,dev_video_dir)
    test_dataset =MELDDataset(test_csv,test_video_dir)

    train_loader= DataLoader(train_dataset,
                             batch_size=batch_size,
                             shuffle=True,
                             collate_fn=collate_fn
                             )
    dev_loader= DataLoader(dev_dataset,
                             batch_size=batch_size,
                             collate_fn=collate_fn
                             )   
    test_loader= DataLoader(test_dataset,
                             batch_size=batch_size,
                             collate_fn=collate_fn
                             )
    return train_loader,dev_loader,test_loader
if __name__== "__main__":

    train_loader,dev_loader,test_loader = prepare_dataloaders(
        "../dataset/train/train_splits","../dataset/train/train_sent_emo.csv",
"../dataset/dev/dev_splits_complete","../dataset/dev/dev_sent_emo.csv",
"../dataset/test/output_repeated_splits_test","../dataset/test/test_sent_emo.csv"
    )

    for batch in train_loader:
        print(batch['text_inputs'].shape)
        print(batch['video_frames'].shape)
        print(batch['audio_features'].shape)
        print(batch['emotion_label'])
        print(batch['sentiment_label'])
        break

    # data =MELDDataset("../dataset/dev/dev_sent_emo.csv","../dataset/dev/dev_splits_complete")
    # data[0]
    # print(len(data))
