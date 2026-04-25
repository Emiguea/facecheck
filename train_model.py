import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from facecheck.training import train_model, evaluate_model
from facecheck.training.data_loader import FER2013DataLoader
from facecheck.training.hard_example_mining import HardExampleMiner, analyze_boundary_cases


def main():
    parser = argparse.ArgumentParser(description='FaceCheck - Emotion Recognition Model Training')
    
    parser.add_argument('--data-path', type=str, required=True,
                        help='Path to dataset (CSV file or directory)')
    parser.add_argument('--data-type', type=str, default='csv', choices=['csv', 'directory'],
                        help='Data format: csv (FER-2013 format) or directory (folder per class)')
    parser.add_argument('--model', type=str, default='resnet18', 
                        choices=['resnet18', 'resnet34', 'cnn'],
                        help='Model architecture (default: resnet18)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--output-dir', type=str, default='./training_output',
                        help='Directory to save trained models and logs')
    
    parser.add_argument('--no-class-weights', action='store_true',
                        help='Disable class weight balancing')
    parser.add_argument('--no-hard-mining', action='store_true',
                        help='Disable hard example mining')
    parser.add_argument('--hard-mining-iterations', type=int, default=2,
                        help='Number of hard mining iterations (default: 2)')
    parser.add_argument('--hard-example-weight', type=float, default=2.0,
                        help='Weight multiplier for hard examples (default: 2.0)')
    parser.add_argument('--no-tf-dataset', action='store_true',
                        help='Use ImageDataGenerator instead of tf.data.Dataset')
    
    parser.add_argument('--analyze-only', action='store_true',
                        help='Only perform error analysis without training')
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to trained model for analysis/evaluation')
    parser.add_argument('--boundary-analysis', action='store_true',
                        help='Perform boundary case analysis (Neutral/Sad)')
    
    args = parser.parse_args()
    
    if args.analyze_only:
        if not args.model_path:
            print("Error: --model-path must be provided when using --analyze-only")
            sys.exit(1)
        
        print("Loading data for analysis...")
        loader = FER2013DataLoader()
        if args.data_type == 'csv':
            loader.load_from_csv(args.data_path)
        else:
            loader.load_from_directory(args.data_path)
        
        data = loader.get_data()
        x_val, y_val = data['x_val'], data['y_val']
        
        import tensorflow as tf
        model = tf.keras.models.load_model(args.model_path)
        
        print("\nPerforming error analysis...")
        miner = HardExampleMiner(model=model)
        results = miner.analyze_dataset(
            x_val, y_val,
            save_examples=True,
            output_dir=args.output_dir
        )
        miner.print_summary()
        
        if args.boundary_analysis:
            print("\n" + "="*70)
            print("Boundary Case Analysis (Neutral vs Sad)")
            print("="*70)
            boundary_cases = analyze_boundary_cases(
                model, x_val, y_val,
                emotion_pairs=[('Neutral', 'Sad')],
                output_dir=args.output_dir
            )
        
        return
    
    result = train_model(
        data_path=args.data_path,
        data_type=args.data_type,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        output_dir=args.output_dir,
        use_class_weights=not args.no_class_weights,
        perform_hard_mining=not args.no_hard_mining,
        hard_mining_iterations=args.hard_mining_iterations,
        hard_example_weight=args.hard_example_weight,
        use_tf_dataset=not args.no_tf_dataset
    )
    
    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print(f"\nFinal Model Saved: {result['model_path']}")
    print(f"Best Model Saved: {result['best_model_path']}")
    print(f"Total Epochs Trained: {result['total_epochs_trained']}")
    print(f"Validation Accuracy: {result['val_accuracy']:.4f}")


if __name__ == '__main__':
    main()
