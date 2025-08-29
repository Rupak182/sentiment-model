import os
import argparse
import torchaudio
import torch
import json
from models import MultiModalSetimentModel,MultimodalTrainer
from tqdm import tqdm
from meld_dataset import prepare_dataloaders
import modal

app = modal.App("sentiment")

image = (modal.Image.debian_slim()
         .apt_install(["wget", "unzip", "ffmpeg", "libsndfile1"])
         .run_commands([
              "cd /tmp && wget https://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz  -O MELD.tar.gz",
             "cd /tmp  &&  tar -xzvf MELD.tar.gz ",
             "cd /tmp/MELD.Raw && mkdir -p dev test train",
        "cd /tmp/MELD.Raw && tar -xzf dev.tar.gz -C dev && tar -xzf test.tar.gz -C test && tar -xzf train.tar.gz -C train",
        "mkdir -p /opt/ml/input/data/training/",
        "mkdir -p /opt/ml/input/data/validation/",
        "mkdir -p /opt/ml/input/data/test/",
        "cp -r /tmp/MELD.Raw/train/* /opt/ml/input/data/training/",
        "cp -r /tmp/MELD.Raw/dev/* /opt/ml/input/data/validation/",
        "cp -r /tmp/MELD.Raw/test/* /opt/ml/input/data/test/",
         "cp /tmp/MELD.Raw/train/train_sent_emo.csv /opt/ml/input/data/training/",
        "cp /tmp/MELD.Raw/dev_sent_emo.csv /opt/ml/input/data/validation/",
        "cp /tmp/MELD.Raw/test_sent_emo.csv /opt/ml/input/data/test/",
        "rm -rf /tmp/MELD.tar.gz /tmp/MELD.Raw",
         ])
          .pip_install_from_requirements("requirements.txt")
         .add_local_python_source("models")
         .add_local_python_source("meld_dataset")
        
         )


volume = model_volume= modal.Volume.from_name("sentiment-model",create_if_missing=True)

SM_MODEL_DIR=os.environ.get("SM_MODEL_DIR","/models")
SM_CHANNEL_TRAINING =os.environ.get(
    'SM_CHANNEL_TRAINING ',"/opt/ml/input/data/training",
)

SM_CHANNEL_VALIDATION=os.environ.get(
    "SM_CHANNEL_VALIDATION","/opt/ml/input/data/validation"
)

SM_CHANNEL_TEST= os.environ.get(
    "SM_CHANNEL_TEST","/opt/ml/input/data/test"
)

# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def parse_args():
    parser= argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int ,default=20)
    parser.add_argument("--batch-size",type=int, default=16)
    parser.add_argument("--learning-rate",type=float,default=0.001)

    parser.add_argument("--train-dir",type=str,default=SM_CHANNEL_TRAINING)
    parser.add_argument("--val-dir",type=str,default=SM_CHANNEL_VALIDATION)
    parser.add_argument("--test-dir",type=str,default=SM_CHANNEL_TEST)
    parser.add_argument("--model-dir",type=str,default=SM_MODEL_DIR)
    args, unknown = parser.parse_known_args()
    return args

@app.function(image=image,gpu="T4", volumes={"/models":model_volume},timeout=60*60*3)
def train():

    print("Available audio backed")
    print(str(torchaudio.list_audio_backends()))

    args = parse_args()

    device =torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        memory_used=torch.cuda.max_memory_allocated()/1024**3
        print(f"Initial GPU memory used : {memory_used:.2f} GB")

    
    train_loader,val_loader,test_loader=prepare_dataloaders(
        train_video_dir=os.path.join(args.train_dir,'train_splits'),
        train_csv=os.path.join(args.train_dir,'train_sent_emo.csv'),
        test_video_dir=os.path.join(args.test_dir,'output_repeated_splits_test'),
        test_csv=os.path.join(args.test_dir,'test_sent_emo.csv'),
        dev_video_dir=os.path.join(args.val_dir,'dev_splits_complete'),
        dev_csv=os.path.join(args.val_dir,'dev_sent_emo.csv'),
        batch_size=args.batch_size
)

    print(f"Train CSV path: {os.path.join(
        args.train_dir,'train_sent_emo.csv'
    )}")

    print(f"Train Video dir: {os.path.join(
        args.train_dir,'train_splits'
    )}")


    model = MultiModalSetimentModel().to(device)

    trainer= MultimodalTrainer(model,train_loader,val_loader)

    best_val_loss= float('inf')

    metrics_data={
        'train_losses':[],
        'val_losses':[],
        'epochs':[]
    }


    for epoch in tqdm(range(args.epochs),desc="Epochs"):
        train_loss= trainer.train_epoch()
        val_loss,val_metrics= trainer.evaluate(val_loader)

        metrics_data["train_losses"].append(train_loss["total"])
        metrics_data["val_losses"].append(val_loss['total'])
        metrics_data['epochs'].append(epoch)

        print(json.dumps({
            "metrics":[
                {"Name":"train:loss","Value":train_loss["total"]},
                {"Name":"validation:loss","Value":val_loss["total"]},
                {"Name":"validation:emotion_precision","Value":val_metrics["emotion_precision"]},
                {"Name":"validation:emotion_accuracy","Value":val_metrics["emotion_accuracy"]},
                {"Name":"validation:sentiment_precision","Value":val_metrics["sentiment_precision"]},
                {"Name":"validation:sentiment_accuracy","Value":val_metrics["sentiment_accuracy"]},
            ]
        }))

        if torch.cuda.is_available():
              memory_used=torch.cuda.max_memory_allocated()/1024**3
              print(f"Peak GPU memory used : {memory_used:.2f} GB")

        if val_loss['total']<best_val_loss:
            best_val_loss=val_loss['total']
            torch.save(model.state_dict(),os.path.join(
                args.model_dir,"model.pth"
            ))

        
    print("Evaluating on test set..")
    test_loss,test_metrics =trainer.evaluate(test_loader,phase="test")
    metrics_data["test_loss"] =test_loss["total"]

    print(json.dumps({
            "metrics":[
                {"Name":"test:loss","Value":test_loss["total"]},
                {"Name":"test:emotion_precision","Value":test_metrics["emotion_precision"]},
                {"Name":"test:emotion_accuracy","Value":test_metrics["emotion_accuracy"]},
                {"Name":"test:sentiment_precision","Value":test_metrics["sentiment_precision"]},
                {"Name":"test:sentiment_accuracy","Value":test_metrics["sentiment_accuracy"]},
            ]
    }))
    print(f"Training completed!")
@app.local_entrypoint()
def main():
    train.remote()