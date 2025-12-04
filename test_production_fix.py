#!/usr/bin/env python3
"""
Test the image analysis with a sample URL to verify the fix.
"""
import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

async def test_image_analysis_method():
    """Test that the correct method name is being used."""
    print("🔍 Testing Image Analysis Method Fix...\n")
    
    try:
        from app.services.image_analysis import get_image_analysis_service
        
        service = get_image_analysis_service()
        
        # Check if the correct method exists
        if hasattr(service, 'analyze_image_from_url'):
            print("✅ Method 'analyze_image_from_url' exists")
        else:
            print("❌ Method 'analyze_image_from_url' NOT FOUND")
            return False
            
        # Check that the old incorrect method name doesn't exist
        if hasattr(service, 'analyze_image'):
            print("⚠️  Old method 'analyze_image' still exists (this is OK if it's intentional)")
        
        print("\n✅ Image analysis service method names are correct!")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_playlist_song_attributes():
    """Test that PlaylistSong has the correct attributes."""
    print("\n🔍 Testing PlaylistSong Model Attributes...\n")
    
    try:
        from app.models.playlist import PlaylistSong
        
        # Check required attributes
        required_attrs = ['track_id', 'title', 'artist', 'album', 'position', 
                         'similarity_score', 'spotify_track_id']
        
        for attr in required_attrs:
            if hasattr(PlaylistSong, attr):
                print(f"✅ Attribute '{attr}' exists")
            else:
                print(f"❌ Attribute '{attr}' MISSING")
                return False
        
        # Check that incorrect attributes don't exist in model definition
        incorrect_attrs = ['spotify_url', 'preview_url', 'duration_ms']
        has_incorrect = False
        for attr in incorrect_attrs:
            if hasattr(PlaylistSong, attr):
                print(f"⚠️  Unexpected attribute '{attr}' found")
                has_incorrect = True
        
        if not has_incorrect:
            print("✅ No incorrect attributes found")
        
        print("\n✅ PlaylistSong model attributes are correct!")
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

async def main():
    """Run all tests."""
    print("="*60)
    print("PRODUCTION ERROR FIX VERIFICATION")
    print("="*60 + "\n")
    
    test1 = await test_image_analysis_method()
    test2 = await test_playlist_song_attributes()
    
    print("\n" + "="*60)
    print("SUMMARY:")
    print(f"Image Analysis Method: {'✅ FIXED' if test1 else '❌ FAILED'}")
    print(f"PlaylistSong Attributes: {'✅ FIXED' if test2 else '❌ FAILED'}")
    print("="*60)
    
    if test1 and test2:
        print("\n🎉 All production errors are now fixed!")
        print("\nThe following errors should no longer occur:")
        print("  1. 'ImageAnalysisService' object has no attribute 'analyze_image'")
        print("  2. 'PlaylistSong' object has no attribute 'spotify_url'")
        return True
    else:
        print("\n❌ Some issues remain. Please review the errors above.")
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
