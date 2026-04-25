#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description='Face Emotion Recognition System - Real-time and static image emotion detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Real-time camera recognition
  python main.py --mode camera
  
  # Static image detection
  python main.py --mode image --image path/to/image.jpg
  
  # With custom model path
  python main.py --mode camera --model-path my_model.h5
  
  # Save result
  python main.py --mode image --image test.jpg --save --output result.jpg
        '''
    )
    
    parser.add_argument('--mode', '-m', 
                       choices=['camera', 'image'], 
                       default='camera',
                       help='Running mode: camera for real-time recognition, image for static image detection (default: camera)')
    
    parser.add_argument('--image', '-i',
                       help='Path to image file (required for image mode)')
    
    parser.add_argument('--model-path', '-mp',
                       help='Path to emotion recognition model file')
    
    parser.add_argument('--cascade-path', '-cp',
                       help='Path to Haar cascade classifier file')
    
    parser.add_argument('--landmark-path', '-lp',
                       help='Path to facial landmark model file')
    
    parser.add_argument('--output', '-o',
                       help='Output path for saving results')
    
    parser.add_argument('--save', '-s',
                       action='store_true',
                       help='Save detection results')
    
    parser.add_argument('--no-show',
                       action='store_true',
                       help='Do not display result window')
    
    parser.add_argument('--camera-index', '-c',
                       type=int,
                       default=0,
                       help='Camera device index (default: 0)')
    
    args = parser.parse_args()
    
    if args.mode == 'image' and not args.image:
        parser.error('--image is required when using image mode')
    
    print("=" * 60)
    print("Face Emotion Recognition System")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    
    if args.mode == 'image':
        print(f"Image: {args.image}")
    
    print()
    
    from facecheck import CameraRecognizer, ImageRecognizer
    
    try:
        if args.mode == 'camera':
            recognizer = CameraRecognizer(
                cascade_path=args.cascade_path,
                model_path=args.model_path,
                landmark_path=args.landmark_path
            )
            
            print("Starting real-time emotion recognition...")
            print("Press 'q' to quit, 's' to save frame")
            print()
            
            recognizer.run(camera_index=args.camera_index)
            
        else:
            if not os.path.exists(args.image):
                print(f"Error: Image file not found: {args.image}")
                sys.exit(1)
            
            recognizer = ImageRecognizer(
                cascade_path=args.cascade_path,
                model_path=args.model_path,
                landmark_path=args.landmark_path
            )
            
            print(f"Processing image: {args.image}")
            print()
            
            output, results = recognizer.detect_from_path(
                args.image,
                show_result=not args.no_show,
                save_result=args.save,
                output_path=args.output
            )
            
            if args.save and args.output:
                print(f"\nResult saved to: {args.output}")
            
            if not results:
                print("\nNo faces detected in the image.")
            
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("Program completed")
    print("=" * 60)


if __name__ == '__main__':
    main()
