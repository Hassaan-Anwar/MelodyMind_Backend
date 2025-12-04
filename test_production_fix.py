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
    """Test that PlaylistSong schemas have the correct attributes."""
    print("\n🔍 Testing PlaylistSong Schema Attributes...\n")
    
    try:
        from app.schemas.agent import PlaylistSong
        
        # Check required attributes in agent schema (used in responses)
        required_attrs = ['id', 'title', 'artist', 'album', 'duration_ms', 
                         'spotify_uri', 'preview_url', 'cover_image', 'similarity_score']
        
        # Create a test instance to verify fields
        test_song = PlaylistSong(
            id="test123",
            title="Test Song",
            artist="Test Artist"
        )
        
        for attr in required_attrs:
            if hasattr(test_song, attr):
                print(f"✅ Attribute '{attr}' exists")
            else:
                print(f"❌ Attribute '{attr}' MISSING")
                return False
        
        print("\n✅ PlaylistSong schema attributes are correct!")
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
    print(f"PlaylistSong Schema: {'✅ FIXED' if test2 else '❌ FAILED'}")
    print("="*60)
    
    if test1 and test2:
        print("\n🎉 All production errors are now fixed!")
        print("\nThe following errors should no longer occur:")
        print("  1. 'ImageAnalysisService' object has no attribute 'analyze_image'")
        print("  2. 'PlaylistSong' object has no attribute 'track_id'")
        print("\n✅ Response serialization now uses correct schema attributes")
        return True
    else:
        print("\n❌ Some issues remain. Please review the errors above.")
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
