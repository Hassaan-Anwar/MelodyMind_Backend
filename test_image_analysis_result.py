#!/usr/bin/env python3
"""
Test ImageAnalysisResult attributes
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

def test_image_analysis_result_attributes():
    """Test that ImageAnalysisResult has all required attributes."""
    print("🔍 Testing ImageAnalysisResult Attributes...\n")
    
    try:
        from app.services.image_analysis import ImageAnalysisResult
        
        # Create a test instance
        test_data = {
            'description': 'Test description',
            'mood': 'calm',
            'energy': 5,
            'valence': 5,
            'sentiment': 'positive',
            'sentiment_score': 0.8,
            'setting': 'outdoor',
            'keywords': ['nature', 'peaceful'],
            'objects': ['tree', 'sky'],
            'colors': ['blue', 'green'],
            'color_palette': 'cool tones',
            'music_query': 'calm nature sounds',
            'raw_response': 'test response'
        }
        
        result = ImageAnalysisResult(test_data)
        
        # Check all required attributes
        required_attrs = [
            'description', 'mood', 'energy', 'valence', 
            'sentiment', 'sentiment_score', 'setting', 'keywords',
            'objects', 'colors', 'color_palette', 'music_query', 'raw_response'
        ]
        
        all_present = True
        for attr in required_attrs:
            if hasattr(result, attr):
                value = getattr(result, attr)
                print(f"✅ Attribute '{attr}' exists with value: {repr(value)[:50]}")
            else:
                print(f"❌ Attribute '{attr}' MISSING")
                all_present = False
        
        # Test fallback with missing data
        print("\n🔍 Testing fallback with minimal data...")
        minimal_result = ImageAnalysisResult({})
        print(f"✅ Created result with defaults: mood={minimal_result.mood}, sentiment={minimal_result.sentiment}")
        
        # Test music query generation
        print("\n🔍 Testing music query generation...")
        query = result.generate_music_query()
        print(f"✅ Generated music query: '{query}'")
        
        if all_present:
            print("\n🎉 All attributes present and working!")
            return True
        else:
            print("\n❌ Some attributes are missing")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_image_analysis_result_attributes()
    sys.exit(0 if success else 1)
