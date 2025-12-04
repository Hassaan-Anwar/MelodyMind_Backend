#!/usr/bin/env python3
"""
Test script for the image analysis service
"""
import asyncio
import sys
import os

# Add the app directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'app'))

async def test_image_analysis_imports():
    """Test if all image analysis imports work correctly."""
    print("Testing image analysis service imports...")
    
    try:
        # Test basic imports
        from app.services.image_analysis import get_image_analysis_service, ImageAnalysisService
        print("✅ Image analysis service imports work")
        
        # Test initialization
        service = get_image_analysis_service()
        print("✅ Image analysis service initialization works")
        
        # Test prompt loading
        from app.prompts.base import get_prompt_manager
        prompt_manager = get_prompt_manager()
        system_prompt = prompt_manager.get_system_prompt("text")
        print("✅ Prompt loading works")
        
        # Test embedding service
        from app.services.embedding import get_embedding_service
        embedding_service = get_embedding_service()
        print("✅ Embedding service works")
        
        print("\n🎉 All image analysis components loaded successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading image analysis components: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_music_agent():
    """Test music agent integration."""
    print("\nTesting music agent imports...")
    
    try:
        from app.agents.music_agent import get_music_agent
        agent = get_music_agent()
        print("✅ Music agent loads successfully")
        
        # Check if process_image_message method exists
        if hasattr(agent, 'process_image_message'):
            print("✅ process_image_message method exists")
        else:
            print("❌ process_image_message method missing")
            return False
            
        return True
        
    except Exception as e:
        print(f"❌ Error loading music agent: {e}")
        import traceback
        traceback.print_exc()
        return False

async def main():
    """Run all tests."""
    print("🔍 Testing MelodyMind Image Analysis Pipeline\n")
    
    # Test 1: Image analysis service
    test1_passed = await test_image_analysis_imports()
    
    # Test 2: Music agent integration
    test2_passed = await test_music_agent()
    
    # Summary
    print("\n" + "="*50)
    print("TEST SUMMARY:")
    print(f"Image Analysis Service: {'✅ PASS' if test1_passed else '❌ FAIL'}")
    print(f"Music Agent Integration: {'✅ PASS' if test2_passed else '❌ FAIL'}")
    
    if test1_passed and test2_passed:
        print("\n🎉 All tests passed! Image analysis pipeline is ready.")
        return True
    else:
        print("\n❌ Some tests failed. Check the errors above.")
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)