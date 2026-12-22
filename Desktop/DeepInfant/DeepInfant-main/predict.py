import torch
import torch.nn as nn
import librosa
import numpy as np
from pathlib import Path

# Old model architecture that was saved in deepinfant.pth
class OldDeepInfantModel(nn.Module):
    def __init__(self, num_classes=9):
        super(OldDeepInfantModel, self).__init__()
        
        # CNN layers - no batch norm
        self.c = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),
        )
        
        # LSTM with hidden_size=256
        self.l = nn.LSTM(
            input_size=256 * 10,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )
        
        # Classifier
        self.f = nn.Linear(512, num_classes)
    
    def forward(self, x):
        x = self.c(x)
        x = x.permute(0, 3, 1, 2)
        b, t, c, f = x.size()
        x = x.reshape(b, t, c * f)
        x, _ = self.l(x)
        x = x[:, -1, :]
        x = self.f(x)
        return x

class InfantCryPredictor:
    def __init__(self, model_path='deepinfant.pth', device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # Initialize model
        self.model = OldDeepInfantModel()
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        # Label mapping (inverse of training mapping used in train.py)
        self.label_map = {
            0: 'belly_pain',
            1: 'burping',
            2: 'cold_hot',
            3: 'discomfort',
            4: 'hungry',
            5: 'lonely',
            6: 'scared',
            7: 'tired',
            8: 'unknown'
        }

        # label returned when no cry is detected
        self.no_cry_label = 'no_cry_found'
        
        # Remedies/advice for each cry type
        self.remedies = {
            'belly_pain': [
                'The baby may have stomach pain or gas',
                'Try gentle tummy massage in circular motions',
                'Hold baby in an upright position after feeding',
                'Consider burping techniques',
                'Ensure baby is not overfeeding'
            ],
            'burping': [
                'The baby may need to burp',
                'Hold baby upright against your shoulder',
                'Gently pat or rub the baby\'s back',
                'Try different burping positions',
                'Move the baby around gently while burping'
            ],
            'cold_hot': [
                'The baby may be uncomfortable with temperature',
                'Check the room temperature (ideal: 68-72°F)',
                'Add or remove layers/blankets as needed',
                'Feel baby\'s skin to gauge comfort',
                'Keep the baby away from drafts'
            ],
            'discomfort': [
                'The baby is experiencing discomfort',
                'Check diaper - may need changing',
                'Ensure clothing is not too tight',
                'Try different holding positions',
                'Look for signs of illness or irritation'
            ],
            'hungry': [
                'The baby is likely hungry',
                'Prepare a bottle or breastfeed',
                'Check feeding schedule',
                'Look for hunger cues like rooting',
                'Ensure proper feeding latch if breastfeeding'
            ],
            'lonely': [
                'The baby feels lonely or needs attention',
                'Hold and comfort the baby',
                'Talk or sing to the baby',
                'Make eye contact and smile',
                'Engage with interactive play or music'
            ],
            'scared': [
                'The baby may be frightened or startled',
                'Create a calm, quiet environment',
                'Hold baby close and reassure them',
                'Avoid sudden loud noises',
                'Use soft lighting and gentle movements'
            ],
            'tired': [
                'The baby is tired and needs sleep',
                'Establish a bedtime routine',
                'Create a dark, quiet sleeping environment',
                'Rock or soothe the baby gently',
                'Ensure baby is well-rested for proper development'
            ],
            'unknown': [
                'Unable to determine the reason for crying',
                'Check basic needs: hunger, diaper, temperature',
                'Try comforting techniques',
                'If crying persists, consult a pediatrician',
                'Document crying patterns to identify triggers'
            ],
            'no_cry_found': [
                'No crying sound detected',
                'Baby may be sleeping or content',
                'Check if audio file contains clear baby sounds'
            ]
        }
    
    def _process_audio(self, audio_path):
        # Load audio with 16kHz sample rate
        waveform, sample_rate = librosa.load(audio_path, sr=16000)
        
        # Ensure consistent length (7 seconds)
        target_length = 7 * 16000
        if len(waveform) > target_length:
            waveform = waveform[:target_length]
        else:
            waveform = np.pad(waveform, (0, target_length - len(waveform)))
        
        # Generate mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=waveform,
            sr=sample_rate,
            n_fft=1024,
            hop_length=256,
            n_mels=80,
            fmin=20,
            fmax=8000
        )
        
        # Convert to log scale
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Convert to tensor and apply per-sample normalization to match training
        mel_tensor = torch.FloatTensor(mel_spec)
        mel_tensor = (mel_tensor - mel_tensor.mean()) / (mel_tensor.std() + 1e-9)

        return mel_tensor

    def is_cry_present(self, audio_path, rms_threshold=0.01, min_duration_s=0.5):
        """
        Simple heuristic to detect whether a cry-like sound is present in the audio.
        Uses short-term RMS energy and requires at least `min_duration_s` seconds
        of frames above `rms_threshold` to consider it a cry.
        """
        try:
            y, sr = librosa.load(audio_path, sr=16000)
            if len(y) == 0:
                return False

            # Frame params must match processing (n_fft=1024, hop_length=256)
            hop_length = 256
            frame_duration = hop_length / float(sr)
            rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop_length)[0]
            frames_above = (rms > rms_threshold).sum()
            duration_above = frames_above * frame_duration
            return duration_above >= min_duration_s
        except Exception:
            # In case of any error, assume cry present to avoid false negatives
            return True
    
    def predict(self, audio_path, skip_cry_detection=False):
        """
        Predict the class of a single audio file
        Returns tuple of (predicted_label, confidence)
        
        Args:
            audio_path: Path to audio file
            skip_cry_detection: If True, skip the cry presence check
        """
        # Quick reject: check whether cry-like audio is present (unless skipped)
        if not skip_cry_detection and not self.is_cry_present(audio_path):
            return self.no_cry_label, 0.0

        # Process audio
        mel_spec = self._process_audio(audio_path)
        mel_spec = mel_spec.unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions
        mel_spec = mel_spec.to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(mel_spec)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            pred_class = torch.argmax(outputs, dim=1).item()
            confidence = probabilities[0][pred_class].item()
        
        return self.label_map[pred_class], confidence

    def get_remedies(self, cry_label):
        """
        Get remedies/advice for a specific cry label
        Returns list of suggested actions
        """
        return self.remedies.get(cry_label, self.remedies['unknown'])
    
    def predict_with_advice(self, audio_path, skip_cry_detection=False):
        """
        Predict cry type and return detailed advice
        Returns dict with label, confidence, and remedies
        """
        label, confidence = self.predict(audio_path, skip_cry_detection)
        remedies = self.get_remedies(label)
        
        return {
            'label': label,
            'confidence': f"{confidence:.1%}",
            'remedies': remedies
        }
        """
        Predict classes for all audio files in a directory
        Returns list of tuples (filename, predicted_label, confidence)
        """
        results = []
        audio_dir = Path(audio_dir)
        
        for audio_file in audio_dir.glob('*.*'):
            if audio_file.suffix.lower() in file_extensions:
                label, confidence = self.predict(str(audio_file))
                results.append((audio_file.name, label, confidence))
        
        return results


def main():
    # Example usage
    predictor = InfantCryPredictor()
    
    # Single file prediction with advice
    audio_path = "processed_dataset/test/0c8f14a9-6999-485b-97a2-913c1cbf099c-1430760394426-1.7-m-26-hu-hu.wav"
    result = predictor.predict_with_advice(audio_path)
    
    print(f"\n{'='*60}")
    print(f"Prediction: {result['label'].upper()}")
    print(f"Confidence: {result['confidence']}")
    print(f"{'='*60}")
    print("Suggested remedies:")
    for i, remedy in enumerate(result['remedies'], 1):
        print(f"{i}. {remedy}")
    print(f"{'='*60}\n")
 
if __name__ == "__main__":
    main()
