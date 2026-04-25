import os
import numpy as np
import json
from datetime import datetime
from collections import defaultdict
import cv2
from .config import TRAINING_CONFIG, FER2013_CONFIG


class HardExampleMiner:
    def __init__(self, model=None, config=None, emotion_labels=None):
        self.model = model
        self.config = config or TRAINING_CONFIG
        self.emotion_labels = emotion_labels or FER2013_CONFIG['emotion_labels']
        
        self.hard_examples = []
        self.boundary_cases = []
        self.error_analysis = {}
        
        mining_config = self.config.get('hard_example_mining', {})
        self.confidence_threshold = mining_config.get('confidence_threshold', 0.6)
        self.boundary_confidence_diff = mining_config.get('boundary_confidence_diff', 0.15)
        self.target_emotions = mining_config.get('target_emotions', ['Neutral', 'Sad'])
    
    def set_model(self, model):
        self.model = model
    
    def analyze_dataset(self, x, y_true, save_examples=True, output_dir=None):
        if self.model is None:
            raise ValueError("Model not set. Call set_model() first.")
        
        print("Analyzing dataset for hard examples...")
        
        predictions = self.model.predict(x, verbose=1)
        y_pred = np.argmax(predictions, axis=1)
        confidences = np.max(predictions, axis=1)
        
        self.hard_examples = []
        self.boundary_cases = []
        
        for idx in range(len(x)):
            true_label = y_true[idx]
            pred_label = y_pred[idx]
            confidence = confidences[idx]
            all_probs = predictions[idx]
            
            example = {
                'index': idx,
                'true_label': true_label,
                'true_emotion': self.emotion_labels[true_label],
                'pred_label': pred_label,
                'pred_emotion': self.emotion_labels[pred_label],
                'confidence': float(confidence),
                'all_probs': [float(p) for p in all_probs],
                'is_correct': true_label == pred_label,
                'image': x[idx] if save_examples else None
            }
            
            if true_label != pred_label:
                self.hard_examples.append(example)
            
            if confidence < self.confidence_threshold:
                if example not in self.hard_examples:
                    self.hard_examples.append(example)
            
            boundary_case = self._check_boundary_case(example, all_probs)
            if boundary_case:
                example['boundary_info'] = boundary_case
                self.boundary_cases.append(example)
        
        self._generate_analysis(y_true, y_pred, predictions)
        
        if save_examples and output_dir:
            self._save_hard_examples(output_dir)
        
        return {
            'hard_examples': self.hard_examples,
            'boundary_cases': self.boundary_cases,
            'error_analysis': self.error_analysis
        }
    
    def _check_boundary_case(self, example, all_probs):
        target_indices = [self.emotion_labels.index(e) for e in self.target_emotions 
                          if e in self.emotion_labels]
        
        if len(target_indices) < 2:
            return None
        
        true_label = example['true_label']
        if true_label not in target_indices:
            return None
        
        sorted_probs = sorted(enumerate(all_probs), key=lambda x: x[1], reverse=True)
        
        top_indices = [sorted_probs[0][0], sorted_probs[1][0]]
        
        target_in_top = any(idx in target_indices for idx in top_indices)
        
        if target_in_top:
            top1_prob = sorted_probs[0][1]
            top2_prob = sorted_probs[1][1]
            prob_diff = top1_prob - top2_prob
            
            if prob_diff < self.boundary_confidence_diff:
                return {
                    'type': 'boundary_confusion',
                    'top_emotions': [
                        {'emotion': self.emotion_labels[sorted_probs[0][0]], 'prob': float(top1_prob)},
                        {'emotion': self.emotion_labels[sorted_probs[1][0]], 'prob': float(top2_prob)}
                    ],
                    'probability_difference': float(prob_diff),
                    'target_emotions': self.target_emotions
                }
        
        return None
    
    def _generate_analysis(self, y_true, y_pred, predictions):
        from sklearn.metrics import confusion_matrix, classification_report
        
        cm = confusion_matrix(y_true, y_pred)
        
        error_by_class = defaultdict(list)
        for idx, (true, pred) in enumerate(zip(y_true, y_pred)):
            if true != pred:
                error_by_class[true].append({
                    'index': idx,
                    'predicted': pred,
                    'predicted_emotion': self.emotion_labels[pred],
                    'confidence': float(np.max(predictions[idx]))
                })
        
        class_accuracy = {}
        for i in range(len(self.emotion_labels)):
            mask = y_true == i
            if np.sum(mask) > 0:
                acc = np.mean(y_true[mask] == y_pred[mask])
                class_accuracy[self.emotion_labels[i]] = float(acc)
        
        self.error_analysis = {
            'confusion_matrix': cm.tolist(),
            'error_by_class': {
                self.emotion_labels[k]: v 
                for k, v in error_by_class.items()
            },
            'class_accuracy': class_accuracy,
            'total_samples': len(y_true),
            'correct_predictions': int(np.sum(y_true == y_pred)),
            'accuracy': float(np.mean(y_true == y_pred))
        }
    
    def _save_hard_examples(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        analysis_path = os.path.join(output_dir, f'error_analysis_{timestamp}.json')
        with open(analysis_path, 'w') as f:
            json.dump({
                'error_analysis': self.error_analysis,
                'num_hard_examples': len(self.hard_examples),
                'num_boundary_cases': len(self.boundary_cases)
            }, f, indent=2)
        
        hard_examples_path = os.path.join(output_dir, f'hard_examples_{timestamp}.json')
        examples_to_save = []
        for ex in self.hard_examples:
            ex_copy = {k: v for k, v in ex.items() if k != 'image'}
            examples_to_save.append(ex_copy)
        
        with open(hard_examples_path, 'w') as f:
            json.dump(examples_to_save, f, indent=2)
        
        boundary_path = os.path.join(output_dir, f'boundary_cases_{timestamp}.json')
        boundary_to_save = []
        for ex in self.boundary_cases:
            ex_copy = {k: v for k, v in ex.items() if k != 'image'}
            boundary_to_save.append(ex_copy)
        
        with open(boundary_path, 'w') as f:
            json.dump(boundary_to_save, f, indent=2)
        
        if self.hard_examples and self.hard_examples[0].get('image') is not None:
            images_dir = os.path.join(output_dir, f'hard_examples_images_{timestamp}')
            os.makedirs(images_dir, exist_ok=True)
            
            for ex in self.hard_examples[:100]:
                img = ex['image']
                if img.max() <= 1.0:
                    img = (img * 255).astype(np.uint8)
                
                if len(img.shape) == 3 and img.shape[2] == 1:
                    img = img.squeeze(-1)
                
                filename = f"{ex['index']}_true_{ex['true_emotion']}_pred_{ex['pred_emotion']}.png"
                cv2.imwrite(os.path.join(images_dir, filename), img)
        
        print(f"\nHard examples saved to: {output_dir}")
        print(f"  - Error analysis: {analysis_path}")
        print(f"  - Hard examples list: {hard_examples_path}")
        print(f"  - Boundary cases: {boundary_path}")
    
    def get_suggested_retraining_data(self, x, y_true, hard_example_weight=2.0):
        if not self.hard_examples:
            return x, y_true
        
        hard_indices = [ex['index'] for ex in self.hard_examples]
        
        x_hard = x[hard_indices]
        y_hard = y_true[hard_indices]
        
        num_duplicates = int(hard_example_weight) - 1
        
        x_augmented = np.concatenate([x] + [x_hard] * num_duplicates)
        y_augmented = np.concatenate([y_true] + [y_hard] * num_duplicates)
        
        return x_augmented, y_augmented
    
    def print_summary(self):
        print("\n" + "="*60)
        print("Hard Example Mining Summary")
        print("="*60)
        
        if self.error_analysis:
            print(f"\nOverall Accuracy: {self.error_analysis['accuracy']:.2%}")
            print(f"Total Samples: {self.error_analysis['total_samples']}")
            print(f"Correct Predictions: {self.error_analysis['correct_predictions']}")
        
        print(f"\nNumber of Hard Examples: {len(self.hard_examples)}")
        print(f"Number of Boundary Cases: {len(self.boundary_cases)}")
        
        if self.error_analysis and 'class_accuracy' in self.error_analysis:
            print("\nClass-wise Accuracy:")
            for emotion, acc in self.error_analysis['class_accuracy'].items():
                marker = "!!" if acc < 0.5 else ("!" if acc < 0.7 else "")
                print(f"  {emotion:10s}: {acc:.2%} {marker}")
        
        if self.boundary_cases:
            print(f"\nTarget Emotions for Boundary Analysis: {self.target_emotions}")
            boundary_by_true = defaultdict(int)
            for ex in self.boundary_cases:
                boundary_by_true[ex['true_emotion']] += 1
            
            print("Boundary Cases by True Emotion:")
            for emotion, count in boundary_by_true.items():
                print(f"  {emotion}: {count}")
        
        print("\n" + "="*60)


def analyze_boundary_cases(model, x, y_true, emotion_pairs=None, 
                           confidence_threshold=0.15, output_dir=None):
    from .config import FER2013_CONFIG
    
    emotion_labels = FER2013_CONFIG['emotion_labels']
    
    if emotion_pairs is None:
        emotion_pairs = [('Neutral', 'Sad')]
    
    print(f"Analyzing boundary cases for pairs: {emotion_pairs}")
    
    predictions = model.predict(x, verbose=1)
    
    all_boundary_cases = []
    
    for pair in emotion_pairs:
        e1, e2 = pair
        if e1 not in emotion_labels or e2 not in emotion_labels:
            print(f"Warning: Emotions {pair} not in label list")
            continue
        
        idx1 = emotion_labels.index(e1)
        idx2 = emotion_labels.index(e2)
        
        for sample_idx in range(len(x)):
            true_label = y_true[sample_idx]
            
            if true_label not in [idx1, idx2]:
                continue
            
            probs = predictions[sample_idx]
            
            prob1 = probs[idx1]
            prob2 = probs[idx2]
            
            prob_diff = abs(prob1 - prob2)
            
            if prob_diff < confidence_threshold:
                pred_label = np.argmax(probs)
                
                all_boundary_cases.append({
                    'index': sample_idx,
                    'true_label': true_label,
                    'true_emotion': emotion_labels[true_label],
                    'pred_label': pred_label,
                    'pred_emotion': emotion_labels[pred_label],
                    'boundary_pair': pair,
                    f'{e1}_prob': float(prob1),
                    f'{e2}_prob': float(prob2),
                    'probability_difference': float(prob_diff),
                    'is_correct': true_label == pred_label,
                    'all_probs': [float(p) for p in probs]
                })
    
    all_boundary_cases.sort(key=lambda x: x['probability_difference'])
    
    if output_dir and all_boundary_cases:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        output_path = os.path.join(output_dir, f'boundary_analysis_{timestamp}.json')
        with open(output_path, 'w') as f:
            json.dump({
                'emotion_pairs': emotion_pairs,
                'confidence_threshold': confidence_threshold,
                'num_boundary_cases': len(all_boundary_cases),
                'boundary_cases': all_boundary_cases
            }, f, indent=2)
        
        print(f"\nBoundary analysis saved to: {output_path}")
    
    print(f"\nFound {len(all_boundary_cases)} boundary cases")
    
    return all_boundary_cases
