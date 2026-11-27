"""Standalone Gemini API Connectivity & Model Verification Script.

Usage:
    python backend/test_gemini.py

Prerequisites:
    Ensure your GEMINI_API_KEY is configured locally in .env.
    NEVER commit or share your API key.
"""

import sys
from pathlib import Path

# Add project root to sys.path so backend modules can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings
from backend.app.services.gemini_service import (
    GeminiService,
    GeminiNotConfiguredError,
    GeminiServiceError,
)


def run_gemini_connectivity_test() -> int:
    """Run full connectivity and model availability verification."""
    print("=" * 60)
    print("🚀 AI Document Intelligence - Gemini API Connectivity Test")
    print("=" * 60)

    settings = get_settings()

    # Step 1: Check if API key is present in .env
    print(f"\n[1/3] Checking environment configuration...")
    print(f"  • Model configured: {settings.gemini_model}")
    print(f"  • Key status:       {settings.masked_gemini_api_key}")

    if not settings.is_gemini_configured:
        print("\n" + "!" * 60)
        print("⚠️  ACTION REQUIRED: GEMINI_API_KEY is not configured!")
        print("!" * 60)
        print("To configure your API key:")
        print("  1. Open the '.env' file in the root of your project.")
        print("  2. Set GEMINI_API_KEY=<your_actual_api_key>")
        print("     (Obtain from https://aistudio.google.com/)")
        print("  3. Save the .env file.")
        print("  4. Re-run this script: python backend/test_gemini.py")
        print("\n🔒 NOTE: Never paste your API key in chat or commit it to Git.")
        print("=" * 60)
        return 1

    service = GeminiService(settings=settings)

    # Step 2: Verify model availability
    print(f"\n[2/3] Verifying model availability: '{settings.gemini_model}'...")
    check_result = service.check_model_availability()

    if not check_result.get("available"):
        print("\n❌ Model availability check failed!")
        print(f"  • Error:      {check_result.get('error')}")
        print(f"  • Error Code: {check_result.get('error_code')}")
        if check_result.get("details"):
            print(f"  • Details:    {check_result.get('details')}")
        print("=" * 60)
        return 2

    print(f"  ✅ Model '{check_result.get('model')}' exists and is accessible!")
    if check_result.get("display_name"):
        print(f"  • Display Name: {check_result.get('display_name')}")

    # Step 3: Test text generation
    print("\n[3/3] Sending test prompt to Gemini...")
    test_prompt = "Respond with: 'Gemini connectivity test successful.'"

    try:
        gen_result = service.generate_text(prompt=test_prompt)
        print("  ✅ Gemini response received:")
        print(f"  • Generated text:\n    \"{gen_result.get('text', '').strip()}\"")
    except GeminiNotConfiguredError as exc:
        print(f"\n❌ Configuration Error: {exc.message}")
        return 1
    except GeminiServiceError as exc:
        print(f"\n❌ Gemini Service Error: [{exc.error_code}] {exc.message}")
        return 3
    except Exception as exc:
        print(f"\n❌ Unexpected Error: {type(exc).__name__}: {str(exc)}")
        return 4

    print("\n" + "=" * 60)
    print("🎉 All Gemini API connectivity tests passed successfully!")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    exit_code = run_gemini_connectivity_test()
    sys.exit(exit_code)

