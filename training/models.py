from datetime import datetime
import os
from tqdm import tqdm
import torch.nn as nn
from transformers import BertModel
from sklearn.metrics import precision_score,accuracy_score
from torchvision import models as vision_models
import torch
from meld_dataset import MELDDataset
from torch.utils.tensorboard import SummaryWriter
class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.bert = BertModel.from_pretrained("bert-base-uncased")

        for params in self.bert.parameters():
            params.requires_grad=False
        
        self.projection = nn.Linear(768,128)

    def forward(self,input_ids,attention_mask):
        outputs = self.bert(input_ids=input_ids,attention_mask=attention_mask)
        
        pooler_output= outputs.pooler_output

        return self.projection(pooler_output)

class VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()  
        self.backbone = vision_models.video.r3d_18(pretrained=True)

        for params in self.backbone.parameters():
            params.requires_grad=False

        n_in = self.backbone.fc.in_features

        self.backbone.fc=nn.Sequential(
            nn.Linear(n_in,128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
    def forward(self,x):
        x=x.transpose(1,2)
        return self.backbone(x)



class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layer= nn.Sequential(
            nn.Conv1d(64,64,kernel_size=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64,128,kernel_size=3),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)  #(Batch_Size, 128, 1)
        )

        for params in self.conv_layer.parameters():
            params.requires_grad=False

        self.projection = nn.Sequential(
            nn.Linear(128,128),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

    def forward(self,x):
        x=x.squeeze(1)

        features= self.conv_layer(x)

        return self.projection(features.squeeze(-1))

        


class MultiModalSetimentModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.text_encoder= TextEncoder()
        self.video_encoder= VideoEncoder()
        self.audio_encoder= AudioEncoder()

        self.fusion_layer= nn.Sequential(
            nn.Linear(128*3,256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.emotion_classifier=nn.Sequential(
            nn.Linear(256,64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64,7)
        )

        self.sentiment_classifier=nn.Sequential(
            nn.Linear(256,64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64,3)
        )

    def forward(self,text_inputs,video_frames,audio_features):
        text_features = self.text_encoder(
            text_inputs['input_ids'],
            text_inputs['attention_mask']
        )

        audio_features= self.audio_encoder(
            audio_features
        )

        video_features= self.video_encoder(
            video_frames
        )

        combined_features= torch.cat([
            text_features,
            audio_features,
            video_features
        ],dim=1)
        
        fused_features=self.fusion_layer(combined_features)

        emotion_output= self.emotion_classifier(fused_features)
        sentiment_output= self.sentiment_classifier(fused_features)

        return {
           'emotions': emotion_output,
           'sentiments': sentiment_output
        }

class MultimodalTrainer:
    def __init__(self,model,train_loader,val_loader):
        self.model=model
        self.train_loader=train_loader
        self.val_loader=val_loader

        train_size= len(train_loader.dataset)
        val_size=len(val_loader.dataset)

        print("\nDataset sizes:")
        print(f"\nTraining Samples: {train_size:,}")
        print(f"\nValidation Samples: {val_size:,}")
        print(f"\nBatches per epoch: {len(train_loader):,}")

        timestamp= datetime.now().strftime("%b%d_%H-%M-%S")
        base_dir="/models/tensorboard_logs" if 'SM_MODEL_DIR' in os.environ else 'runs'
        log_dir=f"{base_dir}/run_{timestamp}"
        self.writer =SummaryWriter(log_dir=log_dir)
        self.global_step=0
        # Very high: 1, high: 0.1-0.01, medium: 1e-1, low: 1e-4, very low: 1e-5
        self.optimizer= torch.optim.Adam([
            {'params': model.text_encoder.parameters(),'lr':8e-6},
            {'params': model.video_encoder.parameters(),'lr':8e-5},
            {'params': model.audio_encoder.parameters(),'lr':8e-5},
            {'params': model.fusion_layer.parameters(),'lr':5e-4},
            {'params': model.emotion_classifier.parameters(),'lr':5e-4},
            {'params': model.sentiment_classifier.parameters(),'lr':5e-4}
        ],weight_decay=1e-5)

        self.scheduler =torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=2,
            factor=0.1
        )

        self.current_train_losses=None

        device= next(model.parameters()).device

        self.emotion_criterion=nn.CrossEntropyLoss(
            label_smoothing=0.05   #need to add another parameter
        )

        self.sentiment_criterion=nn.CrossEntropyLoss(
            label_smoothing=0.05
        )

    def log_metrics(self,losses,metrics=None,phase="train"):
        if phase=='train':
            self.current_train_losses=losses

        else:  #validation phase
            self.writer.add_scalar(
                'loss/total/train',self.current_train_losses['total'],self.global_step
            )

            self.writer.add_scalar(
                'loss/total/val',losses['total'],self.global_step
            )

            self.writer.add_scalar(
                'loss/emotion/train',self.current_train_losses['emotion'],self.global_step
            )
            self.writer.add_scalar(
                'loss/emotion/val',losses['emotion'],self.global_step
            )

            self.writer.add_scalar(
                'loss/sentiment/train',self.current_train_losses['sentiment'],self.global_step
            )
            self.writer.add_scalar(
                'loss/sentiment/val',losses['sentiment'],self.global_step
            )

            if metrics:
                self.writer.add_scalar(
                    f'{phase}/emotion_precision',metrics['emotion_precision'],self.global_step
                )
                self.writer.add_scalar(
                    f'{phase}/emotion_accuracy',metrics['emotion_accuracy'],self.global_step
                )

                self.writer.add_scalar(
                    f'{phase}/sentiment_precision',metrics['sentiment_precision'],self.global_step
                )

                self.writer.add_scalar(
                    f'{phase}/sentiment_accuracy',metrics['sentiment_accuracy'],self.global_step
                )


    
    def train_epoch(self):
        self.model.train()
        running_loss={
            'total':0,
            'emotion':0,
            'sentiment':0
        }
        batch_pbar = tqdm(self.train_loader, desc="Training Batches", leave=False)

        for batch in batch_pbar:
            device = next(self.model.parameters()).device

            text_inputs={
                'input_ids':batch['text_inputs']['input_ids'].to(device),
                'attention_mask':batch['text_inputs']['attention_mask'].to(device)
            }

            video_frames = batch['video_frames'].to(device)
            audio_features=batch['audio_features'].to(device)

            emotion_labels=batch['emotion_label'].to(device)
            sentiment_labels=batch['sentiment_label'].to(device)

            self.optimizer.zero_grad()

            #forward pass

            outputs= self.model(
                text_inputs,
                video_frames,
                audio_features
            )

            #loss

            emotion_loss= self.emotion_criterion(
                outputs['emotions'], emotion_labels
            )

            sentiment_loss=self.sentiment_criterion(
                outputs['sentiments'],sentiment_labels
            )

            total_loss=emotion_loss+sentiment_loss

            # update gradients
            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),max_norm=1
            )

            self.optimizer.step() # optimizer has model as parameter

            running_loss['total']+=total_loss.item()
            running_loss['emotion']+=emotion_loss.item()
            running_loss['sentiment']+=sentiment_loss.item()
            
            # logs

            self.log_metrics({
                'total':total_loss.item(),
                'emotion':emotion_loss.item(),
                'sentiment':sentiment_loss.item()
            })

            self.global_step+=1

        return {k:v/len(self.train_loader) for k,v in running_loss.items()}




    def evaluate(self,data_loader,phase="val"):
        self.model.eval()

        losses ={
            'total':0,
            'emotion':0,
            'sentiment':0
        }

        all_emotion_labels=[]
        all_emotion_preds=[]
        all_sentiment_labels=[]
        all_sentiment_preds=[]

        with torch.inference_mode():
            eval_pbar = tqdm(data_loader, desc=f"{phase.capitalize()} Evaluation", leave=False)
            for batch in eval_pbar:
                device = next(self.model.parameters()).device

                text_inputs={
                    'input_ids':batch['text_inputs']['input_ids'].to(device),
                    'attention_mask':batch['text_inputs']['attention_mask'].to(device)
                }   

                video_frames= batch['video_frames'].to(device)
                audio_features=batch['audio_features'].to(device)

                emotion_labels=batch['emotion_label'].to(device)
                sentiment_labels=batch['sentiment_label'].to(device)

                outputs =self.model(text_inputs,video_frames,audio_features)

                emotion_loss = self.emotion_criterion(
                    outputs["emotions"],emotion_labels
                )

                sentiment_loss=self.sentiment_criterion(
                    outputs['sentiments'],sentiment_labels
                )

                total_loss= emotion_loss+ sentiment_loss

                all_emotion_preds.extend(outputs['emotions'].argmax(dim=1).cpu().numpy())
                all_emotion_labels.extend(emotion_labels.cpu().numpy())
                all_sentiment_preds.extend(outputs['sentiments'].argmax(dim=1).cpu().numpy())
                all_sentiment_labels.extend(sentiment_labels.cpu().numpy())



                losses['total']+=total_loss.item()
                losses['emotion']+=emotion_loss.item()
                losses['sentiment']+=sentiment_loss.item()


        avg_loss = { k:v/len(data_loader) for k,v in losses.items()}

        emotion_precision= precision_score(
            all_emotion_labels,all_emotion_preds,average="weighted"
        )

        emotion_accuracy=accuracy_score(
            all_emotion_labels,all_emotion_preds
        )

        sentiment_precision=precision_score(
            all_sentiment_labels,all_sentiment_preds,average="weighted"
        )

        sentiment_accuracy=accuracy_score(
            all_sentiment_labels,all_sentiment_preds
        )

        self.log_metrics(avg_loss,{
                'emotion_precision':emotion_precision,
                'emotion_accuracy':emotion_accuracy,
                'sentiment_precision':sentiment_precision,
                'sentiment_accuracy':sentiment_accuracy
                },phase=phase)


        if phase=='val':
            self.scheduler.step(avg_loss['total'])
        return avg_loss,{
            'emotion_precision':emotion_precision,
            'emotion_accuracy':emotion_accuracy,
            'sentiment_precision':sentiment_precision,
            'sentiment_accuracy':sentiment_accuracy
        }








if __name__=='__main__':
    dataset =MELDDataset( "../dataset/train/train_sent_emo.csv","../dataset/train/train_splits")

    model = MultiModalSetimentModel()

    sample=dataset[0]

    model.eval()

    text_inputs={
        'input_ids':sample['text_inputs']['input_ids'].unsqueeze(0),
        'attention_mask':sample['text_inputs']['attention_mask'].unsqueeze(0)
    }

    video_frames =sample['video_frames'].unsqueeze(0)
    audio_features=sample['audio_features'].unsqueeze(0)

    with torch.inference_mode():
        outputs=model(text_inputs,video_frames,audio_features)

        emotion_probs=torch.softmax(outputs['emotions'],dim=1)[0]
        sentiment_probs=torch.softmax(outputs['sentiments'],dim=1)[0]


    emotion_map = {
        0: 'anger', 1: 'disgust', 2: 'fear', 3: 'joy', 4: 'neutral', 5: 'sadness', 6: 'surprise'
    }

    sentiment_map = {
        0: 'negative', 1: 'neutral', 2: 'positive'
    }

    for i,prob in enumerate(emotion_probs):
        print(f"{emotion_map[i]}: {prob:.2f}")


    for i,prob in enumerate(sentiment_probs):
        print(f"{sentiment_map[i]}: {prob:.2f}")

    print("predictions done")