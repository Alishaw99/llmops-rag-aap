from pathlib import Path
import re

TIMESTAMP_PATTERN = re.compile(
    r"^(?:\d{2}:\d{2}:\d{2}\.\d{3}\s+-->\s+\d{2}:\d{2}:\d{2}\.\d{3}"
    r"|\[\d{2}:\d{2}:\d{2}\s*[-\u2013\u2014]\s*\d{2}:\d{2}:\d{2}\])$"
)


def clean_transcript_text(transcript: str) -> str:
    """Remove timestamp lines from a transcript and return only the spoken text."""
    lines = transcript.splitlines()
    cleaned_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == "WEBVTT":
            continue
        if TIMESTAMP_PATTERN.match(stripped):
            continue
        cleaned_lines.append(stripped)

    return "\n".join(cleaned_lines)


def load_and_clean_transcripts(original_dir: Path | str,
                               new_dir: Path | str):
    ORIGINAL_PATH = Path(original_dir)
    NEW_PATH = Path(new_dir)

    if not ORIGINAL_PATH.is_dir():
        raise FileNotFoundError(f"Transcript directory not found: {ORIGINAL_PATH}")

    transcripts = sorted(
        path for path in ORIGINAL_PATH.iterdir()
        if path.is_file() and path.suffix.lower() in {".txt", ".vtt"}
    )
    if not transcripts:
        raise FileNotFoundError(f"No .txt or .vtt transcripts found in: {ORIGINAL_PATH}")

    output_names = [path.with_suffix(".txt").name.lower() for path in transcripts]
    if len(output_names) != len(set(output_names)):
        raise ValueError("Some transcripts have the same output filename; rename them before processing.")
    
    # create the new directory
    NEW_PATH.mkdir(parents=True, exist_ok=True)
    
    for transcript_path in transcripts:
        # read the text file
        file_content = transcript_path.read_text(encoding="utf-8")
        # clean the text
        cleaned_content = clean_transcript_text(file_content)
        # filename
        filename = transcript_path.with_suffix(".txt").name
        # create the output path
        output_path = NEW_PATH / filename
        # write the file content
        output_path.write_text(data=cleaned_content,
                               encoding="utf-8")
        print(f"Cleaned {transcript_path.name} -> {output_path}")

    print(f"Processed {len(transcripts)} transcripts into {NEW_PATH}")


if __name__ == "__main__":
    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.paths import RAW_DIR, PROCESSED_DIR

    load_and_clean_transcripts(RAW_DIR, PROCESSED_DIR)
