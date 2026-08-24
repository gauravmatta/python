"""
Batch convert multiple JSON files or fields to speech.

Usage:
    python batch_json_to_speech.py --songs sample/text/songs_info.json
    python batch_json_to_speech.py --rm sample/rm/rm.json
"""

import json
import argparse
from pathlib import Path
import pyttsx3


def convert_songs_to_speech(json_file: str, output_dir: str = "./audio_output") -> None:
    """
    Convert all song descriptions from songs_info.json to individual speech files.

    Args:
        json_file: Path to songs_info.json
        output_dir: Directory to save audio files
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    with open(json_file, 'r', encoding='utf-8') as f:
        songs = json.load(f)

    print(f"📀 Converting {len(songs)} song descriptions to speech...\n")

    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    engine.setProperty('voice', voices[32].id)  # English voice
    engine.setProperty('rate', 120)
    engine.setProperty('volume', 1.0)

    for i, song in enumerate(songs, 1):
        title = song.get('title', f'Song {i}')
        notes = song.get('notes', '')

        if not notes:
            print(f"[{i}/{len(songs)}] Skipping {title} (no notes)")
            continue

        output_file = f"{output_dir}/{title.replace(' ', '_').replace('/', '-')}.wav"
        text = f"{title}. {notes}"

        print(f"[{i}/{len(songs)}] Converting: {title}")
        engine.save_to_file(text, output_file)
        engine.runAndWait()

        size = Path(output_file).stat().st_size if Path(output_file).exists() else 0
        print(f"         ✓ Saved: {output_file} ({size // 1024} KB)\n")

    engine.stop()
    print(f"✓ Done! Audio files saved to {output_dir}")


def convert_rm_episodes_to_speech(
    json_file: str,
    output_dir: str = "./audio_output",
    voice_id: int = 32,
) -> None:
    """
    Convert RagMala podcast episodes to individual speech files.

    Args:
        json_file: Path to rm.json
        output_dir: Directory to save audio files
        voice_id: Voice index (32=English, 54=Hindi)
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    podcast = data.get('podcast', 'Podcast')
    episode_title = data.get('episode_title', 'Episode')
    introduction = data.get('introduction', '')
    songs = data.get('songs', [])

    engine = pyttsx3.init()
    voices = engine.getProperty('voices')
    engine.setProperty('voice', voices[voice_id].id)
    engine.setProperty('rate', 120)
    engine.setProperty('volume', 0.95)

    print(f"🎙️  Converting RagMala Podcast to speech...\n")

    # Convert introduction
    if introduction:
        intro_file = f"{output_dir}/00_introduction.wav"
        print(f"[1] Converting introduction...")
        engine.save_to_file(introduction, intro_file)
        engine.runAndWait()
        size = Path(intro_file).stat().st_size if Path(intro_file).exists() else 0
        print(f"    ✓ Saved: {intro_file} ({size // 1024} KB)\n")

    # Convert each song description
    for i, song in enumerate(songs, 2):
        rank = song.get('rank', i)
        title = song.get('title', f'Song {rank}')
        description = song.get('description', '')

        if not description:
            print(f"[{i}] Skipping {title} (no description)")
            continue

        output_file = f"{output_dir}/{rank:02d}_{title.replace(' ', '_').replace('/', '-')}.wav"
        text = f"Number {rank}. {title}. {description}"

        print(f"[{i}] Converting: #{rank} - {title}")
        engine.save_to_file(text, output_file)
        engine.runAndWait()

        size = Path(output_file).stat().st_size if Path(output_file).exists() else 0
        print(f"     ✓ Saved: {output_file} ({size // 1024} KB)\n")

    engine.stop()
    print(f"✓ Done! Podcast audio files saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Batch convert JSON content to speech'
    )
    parser.add_argument(
        '--songs',
        metavar='PATH',
        help='Convert songs from songs_info.json',
    )
    parser.add_argument(
        '--rm',
        metavar='PATH',
        help='Convert RagMala podcast from rm.json',
    )
    parser.add_argument(
        '--output-dir',
        default='./audio_output',
        help='Directory to save audio files (default: ./audio_output)',
    )
    parser.add_argument(
        '--voice',
        type=int,
        default=32,
        help='Voice index for podcast (32=English, 54=Hindi, default: 32)',
    )

    args = parser.parse_args()

    if args.songs:
        convert_songs_to_speech(args.songs, args.output_dir)
    elif args.rm:
        convert_rm_episodes_to_speech(args.rm, args.output_dir, args.voice)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
