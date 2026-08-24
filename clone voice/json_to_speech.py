"""
Convert introduction text from rm.json to speech and save as WAV file.

Usage:
    python json_to_speech.py [--json-file <path>] [--output <path>] [--rate <rate>] [--volume <volume>]

Example:
    python json_to_speech.py --json-file sample/rm/rm.json --output output_intro.wav
"""

import json
import argparse
import pyttsx3
from pathlib import Path


def text_to_speech(
    text: str,
    output_file: str,
    voice_id: int = 0,
    rate: int = 130,
    volume: float = 1.0,
) -> None:
    """
    Convert text to speech and save as WAV file.

    Args:
        text: The text to convert to speech.
        output_file: Path to save the WAV file.
        voice_id: Voice index (0 for first voice, 1 for second, etc.).
        rate: Speech rate (words per minute, default 130).
        volume: Volume level (0.0 to 1.0, default 1.0).
    """
    engine = pyttsx3.init()

    # Get available voices
    voices = engine.getProperty('voices')
    if voice_id < len(voices):
        engine.setProperty('voice', voices[voice_id].id)
        print(f"  Using voice: {voices[voice_id].name}")
    else:
        print(f"  Voice {voice_id} not found. Using default voice.")

    # Set speech rate and volume
    engine.setProperty('rate', rate)
    engine.setProperty('volume', volume)

    # Save to file
    engine.save_to_file(text, output_file)
    engine.runAndWait()
    engine.stop()

    if Path(output_file).exists():
        size = Path(output_file).stat().st_size
        print(f"✓ Speech saved to {output_file} ({size} bytes)")
    else:
        print(f"✗ Failed to save to {output_file}")


def json_to_speech(
    json_file: str,
    output_file: str,
    field: str = "introduction",
    voice_id: int = 0,
    rate: int = 130,
    volume: float = 1.0,
) -> None:
    """
    Read text from JSON file and convert to speech.

    Args:
        json_file: Path to JSON file.
        output_file: Path to save the WAV file.
        field: JSON field to extract (default "introduction").
        voice_id: Voice index (0 for first voice).
        rate: Speech rate (words per minute).
        volume: Volume level (0.0 to 1.0).
    """
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"✗ JSON file not found: {json_file}")
        return
    except json.JSONDecodeError as e:
        print(f"✗ Invalid JSON: {e}")
        return

    # Extract text from specified field
    if field not in data:
        print(f"✗ Field '{field}' not found in JSON. Available fields: {', '.join(data.keys())}")
        return

    text = data[field]
    if not isinstance(text, str):
        print(f"✗ Field '{field}' is not a string")
        return

    print(f"📖 Converting text to speech:")
    print(f"   Length: {len(text)} characters")
    print(f"   Rate: {rate} wpm")
    print(f"   Volume: {volume}")
    print()

    text_to_speech(text, output_file, voice_id=voice_id, rate=rate, volume=volume)


def list_voices() -> None:
    """List all available voices."""
    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    print(f"Available voices ({len(voices)}):")
    for i, voice in enumerate(voices):
        print(f"  [{i}] {voice.name} ({voice.languages})")
    engine.stop()


def main():
    parser = argparse.ArgumentParser(
        description='Convert JSON introduction text to speech'
    )
    parser.add_argument(
        '--json-file',
        default='./sample/rm/rm.json',
        help='Path to JSON file (default: ./sample/rm/rm.json)',
    )
    parser.add_argument(
        '--output',
        default='./output_intro.wav',
        help='Path to output WAV file (default: ./output_intro.wav)',
    )
    parser.add_argument(
        '--field',
        default='introduction',
        help='JSON field to extract (default: introduction)',
    )
    parser.add_argument(
        '--voice',
        type=int,
        default=0,
        help='Voice index (0 for first, 1 for second, etc.)',
    )
    parser.add_argument(
        '--rate',
        type=int,
        default=130,
        help='Speech rate in words per minute (default: 130)',
    )
    parser.add_argument(
        '--volume',
        type=float,
        default=1.0,
        help='Volume level 0.0-1.0 (default: 1.0)',
    )
    parser.add_argument(
        '--list-voices',
        action='store_true',
        help='List available voices and exit',
    )

    args = parser.parse_args()

    if args.list_voices:
        list_voices()
        return

    json_to_speech(
        json_file=args.json_file,
        output_file=args.output,
        field=args.field,
        voice_id=args.voice,
        rate=args.rate,
        volume=args.volume,
    )


if __name__ == '__main__':
    main()
