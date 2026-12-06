#!/usr/bin/env python3
"""
Video Subtitle Generator with Translation
Uses Whisper API for transcription and various translation services
"""

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional, Tuple

import gradio as gr
import requests


class Logger:
    """Simple logger for verbose output"""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def log(self, message: str):
        """Log a message if verbose is enabled"""
        if self.verbose:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] {message}")


class SubtitleGenerator:
    def __init__(
        self,
        whisper_host: str,
        whisper_model: str,
        whisper_key: str,
        verbose: bool = False,
    ):
        self.whisper_host = whisper_host.rstrip("/")
        self.whisper_model = whisper_model
        self.whisper_key = whisper_key
        self.logger = Logger(verbose)

    def extract_audio(self, video_path: str) -> str:
        """Extract audio from video file using ffmpeg"""
        self.logger.log(f"Starting audio extraction from: {video_path}")

        # Use mp3 format for better compatibility with Whisper API
        audio_path = tempfile.mktemp(suffix=".mp3")
        self.logger.log(f"Temporary audio file will be saved to: {audio_path}")

        # Use ffmpeg to extract audio - support all video formats
        cmd = [
            "ffmpeg",
            "-i",
            video_path,
            "-vn",  # No video
            "-acodec",
            "libmp3lame",  # MP3 codec
            "-ar",
            "16000",  # 16kHz sample rate (optimal for Whisper)
            "-ac",
            "1",  # Mono
            "-b:a",
            "64k",  # Bitrate
            "-y",  # Overwrite output file
            audio_path,
        ]

        self.logger.log(f"FFmpeg command: {' '.join(cmd)}")

        try:
            result = subprocess.run(cmd, check=True, capture_output=True)
            self.logger.log(
                f"Audio extraction successful. File size: {os.path.getsize(audio_path)} bytes"
            )
            return audio_path
        except subprocess.CalledProcessError as e:
            error_msg = f"Error extracting audio: {e.stderr.decode()}"
            self.logger.log(f"ERROR: {error_msg}")
            raise Exception(error_msg)

    def transcribe_audio(self, audio_path: str, input_language: str) -> list:
        """Transcribe audio using Whisper API with timestamps"""
        self.logger.log(f"Starting transcription with Whisper API")
        self.logger.log(f"Whisper endpoint: {self.whisper_host}/audio/transcriptions")
        self.logger.log(f"Model: {self.whisper_model}")
        self.logger.log(f"Language: {input_language}")

        # Prepare the multipart form data for Whisper API
        with open(audio_path, "rb") as audio_file:
            files = {"file": (os.path.basename(audio_path), audio_file, "audio/mpeg")}

            data = {
                "model": self.whisper_model,
                "language": input_language,
                "response_format": "verbose_json",  # Get detailed output with timestamps
                "timestamp_granularities[]": "segment",  # Get segment-level timestamps
            }

            self.logger.log(f"Sending request to Whisper API...")

            # Call the Whisper transcription endpoint (user controls version in host)
            response = requests.post(
                f"{self.whisper_host}/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.whisper_key}"},
                files=files,
                data=data,
            )
            print(response.text)

        self.logger.log(f"Whisper API response status: {response.status_code}")

        if response.status_code != 200:
            error_msg = f"Whisper API Error: {response.status_code} - {response.text}"
            self.logger.log(f"ERROR: {error_msg}")
            raise Exception(error_msg)

        result = response.json()
        self.logger.log(f"Whisper API call successful")

        # Parse the segments from Whisper's response
        segments = []
        if "segments" in result:
            self.logger.log(f"Found {len(result['segments'])} segments in response")
            for i, segment in enumerate(result["segments"]):
                segments.append(
                    {
                        "start": self.format_timestamp(segment["start"]),
                        "end": self.format_timestamp(segment["end"]),
                        "text": segment["text"].strip(),
                    }
                )
                self.logger.log(
                    f"Segment {i + 1}/{len(result['segments'])}: {segment['start']:.2f}s - {segment['end']:.2f}s"
                )
        else:
            # Fallback if segments not available - create one segment
            self.logger.log(
                "WARNING: No segments found in response, using full text as single segment"
            )
            segments.append(
                {
                    "start": "00:00:00,000",
                    "end": "00:00:10,000",
                    "text": result.get("text", ""),
                }
            )

        return segments

    # def format_timestamp(self, seconds: float) -> str:
    #     """Convert seconds to SRT timestamp format (HH:MM:SS,mmm)"""
    #     hours = int(seconds // 3600)
    #     minutes = int((seconds % 3600) // 60)
    #     secs = int(seconds % 60)
    #     millis = int((seconds % 1) * 1000)

    #     return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    def format_timestamp(self, seconds: float) -> str:
        """
        Format time in SRT-file expected format
        Based on OpenVINO Whisper notebook implementation
        """
        assert seconds >= 0, "non-negative timestamp expected"
        milliseconds = round(seconds * 1000.0)

        hours = milliseconds // 3_600_000
        milliseconds -= hours * 3_600_000

        minutes = milliseconds // 60_000
        milliseconds -= minutes * 60_000

        secs = milliseconds // 1_000
        milliseconds -= secs * 1_000

        return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"

    def prepare_srt(transcription, filter_duration=None):
        """
        Format transcription into srt file format
        """
        segment_lines = []
        for idx, segment in enumerate(transcription):
            timestamp = (segment.start_ts, segment.end_ts)
            # for the case where the model could not predict an ending timestamp, which can happen if audio is cut off in the middle of a word.
            if segment.end_ts == -1:
                timestamp[1] = filter_duration

            if filter_duration is not None and (
                timestamp[0] >= math.floor(filter_duration)
                or timestamp[1] > math.ceil(filter_duration) + 1
            ):
                break
            segment_lines.append(str(idx + 1) + "\n")
            time_start = format_timestamp(timestamp[0])
            time_end = format_timestamp(timestamp[1])
            time_str = f"{time_start} --> {time_end}\n"
            segment_lines.append(time_str)
            segment_lines.append(segment.text + "\n\n")
        return segment_lines

    def generate_srt(self, segments: list) -> str:
        """
        Generate SRT format from segments
        Based on OpenVINO Whisper notebook implementation
        """
        self.logger.log(f"Generating SRT file with {len(segments)} segments")
        segment_lines = []

        for idx, segment in enumerate(segments, 1):
            # Segment number
            segment_lines.append(f"{idx}\n")

            # Timestamp range
            time_str = f"{segment['start']} --> {segment['end']}\n"
            segment_lines.append(time_str)

            # Text content
            segment_lines.append(f"{segment['text']}\n")

            # Empty line between segments
            segment_lines.append("\n")

        self.logger.log("SRT generation complete")

        srt_lines = prepare_srt(transcription, filter_duration=duration)
        # save transcription
        with output_file.with_suffix(".srt").open("w") as f:
            f.writelines(srt_lines)

        return "".join(segment_lines)


class TranslationService:
    """Base class for translation services"""

    def __init__(self, verbose: bool = False):
        self.logger = Logger(verbose)

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        raise NotImplementedError


class AITranslator(TranslationService):
    """AI-based translation using OpenAI-compatible APIs"""

    def __init__(self, host: str, model: str, api_key: str, verbose: bool = False):
        super().__init__(verbose)
        self.host = host.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.logger.log(f"AI Translator initialized - Host: {host}, Model: {model}")

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """
        Translate a single text chunk using AI model
        This is called per subtitle segment to avoid overloading the context
        """
        if source_lang == target_lang:
            self.logger.log(
                "Source and target languages are the same, skipping translation"
            )
            return text

        self.logger.log(
            f"Translating chunk (length: {len(text)} chars) from {source_lang} to {target_lang}"
        )
        self.logger.log(f"AI endpoint: {self.host}/chat/completions")

        data = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": f"You are a professional translator. Translate from {source_lang} to {target_lang}. Preserve the meaning and tone. Return only the translation without any explanations.",
                },
                {"role": "user", "content": text},
            ],
            "temperature": 0.3,
        }

        try:
            response = requests.post(
                f"{self.host}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=data,
                timeout=None,
            )

            self.logger.log(
                f"AI translation API response status: {response.status_code}"
            )

            if response.status_code != 200:
                error_msg = f"AI Translation API Error: {response.status_code} - {response.text}"
                self.logger.log(f"ERROR: {error_msg}")
                raise Exception(error_msg)

            result = response.json()
            translated = result["choices"][0]["message"]["content"].strip()
            self.logger.log(
                f"Translation successful (output length: {len(translated)} chars)"
            )
            return translated

        except Exception as e:
            self.logger.log(f"ERROR during AI translation: {str(e)}")
            raise


class LibreTranslateService(TranslationService):
    """LibreTranslate API service"""

    def __init__(self, host: str, api_key: Optional[str] = None, verbose: bool = False):
        super().__init__(verbose)
        self.host = host.rstrip("/")
        self.api_key = api_key
        self.logger.log(f"LibreTranslate initialized - Host: {host}")

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """
        Translate a single text chunk using LibreTranslate
        This is called per subtitle segment to avoid overloading the service
        """
        if source_lang == target_lang:
            self.logger.log(
                "Source and target languages are the same, skipping translation"
            )
            return text

        self.logger.log(
            f"Translating chunk (length: {len(text)} chars) from {source_lang} to {target_lang}"
        )
        self.logger.log(f"LibreTranslate endpoint: {self.host}/translate")

        data = {
            "q": text,
            "source": source_lang,
            "target": target_lang,
            "format": "text",
        }

        if self.api_key:
            data["api_key"] = self.api_key
            self.logger.log("Using API key for authentication")

        try:
            response = requests.post(f"{self.host}/translate", json=data, timeout=None)

            self.logger.log(
                f"LibreTranslate API response status: {response.status_code}"
            )

            if response.status_code != 200:
                error_msg = f"LibreTranslate API Error: {response.status_code} - {response.text}"
                self.logger.log(f"ERROR: {error_msg}")
                raise Exception(error_msg)

            result = response.json()
            translated = result["translatedText"]
            self.logger.log(
                f"Translation successful (output length: {len(translated)} chars)"
            )
            return translated

        except Exception as e:
            self.logger.log(f"ERROR during LibreTranslate translation: {str(e)}")
            raise


class VideoSubtitlePipeline:
    """Main pipeline for video subtitle generation"""

    def __init__(
        self,
        whisper_host: str,
        whisper_model: str,
        whisper_key: str,
        translator: Optional[TranslationService] = None,
        verbose: bool = False,
    ):
        self.generator = SubtitleGenerator(
            whisper_host, whisper_model, whisper_key, verbose
        )
        self.translator = translator
        self.logger = Logger(verbose)

    def process_video(
        self, video_path: str, input_lang: str, output_lang: str, progress=gr.Progress()
    ) -> Tuple[str, str]:
        """Main processing pipeline"""
        try:
            self.logger.log("=" * 60)
            self.logger.log("Starting video subtitle generation pipeline")
            self.logger.log(f"Video: {video_path}")
            self.logger.log(f"Input language: {input_lang}")
            self.logger.log(f"Output language: {output_lang}")
            self.logger.log("=" * 60)

            # Step 1: Extract audio
            progress(0.2, desc="Extracting audio from video...")
            self.logger.log("[STEP 1/4] Extracting audio...")
            audio_path = self.generator.extract_audio(video_path)

            # Step 2: Transcribe audio
            progress(0.4, desc="Transcribing audio with Whisper...")
            self.logger.log("[STEP 2/4] Transcribing audio...")
            segments = self.generator.transcribe_audio(audio_path, input_lang)

            # Step 3: Translate if needed (CHUNK BY CHUNK)
            if input_lang != output_lang and self.translator:
                progress(0.6, desc="Translating subtitles...")
                self.logger.log(
                    f"[STEP 3/4] Translating {len(segments)} segments CHUNK-BY-CHUNK..."
                )
                self.logger.log(
                    "NOTE: Each subtitle segment is translated individually to avoid context overload"
                )

                for i, segment in enumerate(segments):
                    self.logger.log(
                        f"  → Translating chunk {i + 1}/{len(segments)}: '{segment['text'][:50]}...'"
                    )

                    # Translate this single chunk
                    segment["text"] = self.translator.translate(
                        segment["text"], input_lang, output_lang
                    )

                    self.logger.log(
                        f"  ✓ Chunk {i + 1}/{len(segments)} translated: '{segment['text'][:50]}...'"
                    )

                    # Update progress
                    progress(
                        0.6 + (0.3 * (i + 1) / len(segments)),
                        desc=f"Translating chunk {i + 1}/{len(segments)}",
                    )
            elif input_lang != output_lang and not self.translator:
                self.logger.log("[STEP 3/4] SKIPPED - No translator configured")
            else:
                self.logger.log("[STEP 3/4] SKIPPED - Same input/output language")

            # Step 4: Generate SRT file and save to subtitles folder
            progress(0.9, desc="Generating SRT file...")
            self.logger.log("[STEP 4/4] Generating SRT file...")
            srt_content = self.generator.generate_srt(segments)

            # Create subtitles folder in current directory
            subtitles_dir = Path.cwd() / "subtitles"
            subtitles_dir.mkdir(exist_ok=True)
            self.logger.log(f"Subtitles directory: {subtitles_dir}")

            # Generate filename based on video name
            video_name = Path(video_path).stem
            srt_filename = f"{video_name}.srt"
            srt_path = subtitles_dir / srt_filename

            # Save SRT file
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write(srt_content)

            self.logger.log(f"SRT file saved to: {srt_path}")
            self.logger.log(f"File size: {srt_path.stat().st_size} bytes")

            # Cleanup temporary audio
            if os.path.exists(audio_path):
                os.remove(audio_path)
                self.logger.log(f"Temporary audio file deleted: {audio_path}")

            progress(1.0, desc="Complete!")
            self.logger.log("=" * 60)
            self.logger.log("✅ Subtitle generation completed successfully!")
            self.logger.log(f"✅ SRT file saved to: {srt_path}")
            self.logger.log("=" * 60)

            return str(
                srt_path
            ), f"✅ Subtitles generated successfully!\n📁 Saved to: {srt_path}"

        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            self.logger.log("=" * 60)
            self.logger.log(f"❌ Pipeline failed: {str(e)}")
            self.logger.log("=" * 60)
            return None, error_msg


def create_interface():
    """Create the Gradio interface"""

    with gr.Blocks(title="Video Subtitle Generator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎬 Video Subtitle Generator with Translation")
        gr.Markdown("Generate and translate subtitles for your videos using Whisper AI")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 🎤 Whisper Configuration")
                whisper_host = gr.Textbox(
                    label="Whisper API Host",
                    placeholder="https://api.openai.com/v1",
                    value="https://api.openai.com/v1",
                    info="Include version in URL (e.g., /v1)",
                )
                whisper_model = gr.Textbox(
                    label="Whisper Model", placeholder="whisper-1", value="whisper-1"
                )
                whisper_key = gr.Textbox(
                    label="Whisper API Key", placeholder="sk-...", type="password"
                )

                gr.Markdown("### 🌍 Translation Configuration")
                translation_method = gr.Radio(
                    choices=["None", "AI Model", "LibreTranslate"],
                    value="None",
                    label="Translation Method",
                    info="Choose how to translate subtitles",
                )

                # AI Translation settings
                with gr.Group(visible=False) as ai_translation_group:
                    gr.Markdown("**AI Translation Settings**")
                    ai_host = gr.Textbox(
                        label="AI API Host",
                        placeholder="https://api.openai.com/v1",
                        value="https://api.openai.com/v1",
                        info="Include version in URL (e.g., /v1)",
                    )
                    ai_model = gr.Textbox(
                        label="AI Model", placeholder="gpt-4", value="gpt-4"
                    )
                    ai_key = gr.Textbox(
                        label="AI API Key", placeholder="sk-...", type="password"
                    )

                # LibreTranslate settings
                with gr.Group(visible=False) as libre_translation_group:
                    gr.Markdown("**LibreTranslate Settings**")
                    libre_host = gr.Textbox(
                        label="LibreTranslate URL",
                        placeholder="https://libretranslate.com",
                        value="https://libretranslate.com",
                        info="Public instance or your own server",
                    )
                    libre_key = gr.Textbox(
                        label="API Key (optional)",
                        placeholder="Leave empty for public instance",
                        type="password",
                    )

                verbose_logging = gr.Checkbox(
                    label="Enable Verbose Logging",
                    value=False,
                    info="Show detailed logs in console",
                )

            with gr.Column(scale=2):
                gr.Markdown("### 🎥 Video and Language Settings")
                video_input = gr.Video(
                    label="Upload Video (supports .mp4, .mov, .mkv, .avi, .webm, and more)",
                    sources=["upload"],
                )

                with gr.Row():
                    input_lang = gr.Textbox(
                        label="Input Language (2-letter code)",
                        placeholder="en",
                        value="en",
                        max_lines=1,
                        info="Language spoken in the video",
                    )
                    output_lang = gr.Textbox(
                        label="Output Language (2-letter code)",
                        placeholder="es",
                        value="es",
                        max_lines=1,
                        info="Desired subtitle language",
                    )

                gr.Markdown("""
                **Common language codes:** 
                en (English), es (Spanish), fr (French), de (German), it (Italian), 
                pt (Portuguese), ru (Russian), ja (Japanese), ko (Korean), zh (Chinese)
                """)

        # Show/hide translation groups based on selection
        def update_translation_visibility(method):
            return {
                ai_translation_group: gr.update(visible=(method == "AI Model")),
                libre_translation_group: gr.update(
                    visible=(method == "LibreTranslate")
                ),
            }

        translation_method.change(
            fn=update_translation_visibility,
            inputs=[translation_method],
            outputs=[ai_translation_group, libre_translation_group],
        )

        generate_btn = gr.Button("🎯 Generate Subtitles", variant="primary", size="lg")

        with gr.Row():
            status_output = gr.Textbox(label="Status", interactive=False)
            srt_output = gr.File(label="Download SRT File")

        def process_wrapper(
            video,
            w_host,
            w_model,
            w_key,
            trans_method,
            a_host,
            a_model,
            a_key,
            l_host,
            l_key,
            input_lang_val,
            output_lang_val,
            verbose,
            progress=gr.Progress(),
        ):
            # Validation
            if not video:
                return None, "❌ Please upload a video file"
            if not w_host or not w_model or not w_key:
                return None, "❌ Please fill in all Whisper configuration fields"
            if not input_lang_val or not output_lang_val:
                return None, "❌ Please specify input and output languages"

            # Setup translator based on method
            translator = None
            if input_lang_val != output_lang_val:
                if trans_method == "AI Model":
                    if not a_host or not a_model or not a_key:
                        return None, "❌ Please fill in all AI translation fields"
                    translator = AITranslator(a_host, a_model, a_key, verbose)
                elif trans_method == "LibreTranslate":
                    if not l_host:
                        return None, "❌ Please provide LibreTranslate URL"
                    translator = LibreTranslateService(
                        l_host, l_key if l_key else None, verbose
                    )
                elif trans_method == "None":
                    return (
                        None,
                        "❌ Translation method required when input and output languages differ",
                    )

            # Create pipeline and process
            pipeline = VideoSubtitlePipeline(
                w_host, w_model, w_key, translator, verbose
            )
            return pipeline.process_video(
                video, input_lang_val, output_lang_val, progress
            )

        generate_btn.click(
            fn=process_wrapper,
            inputs=[
                video_input,
                whisper_host,
                whisper_model,
                whisper_key,
                translation_method,
                ai_host,
                ai_model,
                ai_key,
                libre_host,
                libre_key,
                input_lang,
                output_lang,
                verbose_logging,
            ],
            outputs=[srt_output, status_output],
        )

        gr.Markdown("""
        ### 📝 Instructions
        
        **1. Configure Whisper (Required)**
        - Set your Whisper API endpoint (include version, e.g., `/v1`)
        - Specify the Whisper model name
        - Provide your API key
        
        **2. Configure Translation (If Needed)**
        - **None**: No translation (transcribe only)
        - **AI Model**: Use GPT/Claude/etc for translation (requires separate API)
        - **LibreTranslate**: Use LibreTranslate service (free option available)
        
        **3. Upload Video**
        - Supported formats: .mp4, .mov, .mkv, .avi, .webm, .flv, .wmv, and more
        - Drag and drop or click to browse
        
        **4. Set Languages**
        - Input: Language spoken in the video
        - Output: Desired subtitle language
        - Use 2-letter ISO codes (en, es, fr, etc.)
        
        **5. Generate!**
        - Click "Generate Subtitles"
        - Enable verbose logging to see detailed progress
        - Download your SRT file when complete
        
        ### ⚠️ Requirements
        - FFmpeg must be installed on your system
        - Valid API credentials for Whisper (and translation if used)
        - Clear audio in video for best results
        
        ### 🎯 Translation Notes
        - **Whisper** can only translate TO English (source → en)
        - For other language pairs, you MUST use AI or LibreTranslate
        - AI translation is more accurate but costs money
        - LibreTranslate is free but may be less accurate
        """)

    return demo


if __name__ == "__main__":
    # Check if ffmpeg is available
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print(
            "Warning: FFmpeg not found. Please install FFmpeg to use this application."
        )
        print("Ubuntu/Debian: sudo apt-get install ffmpeg")
        print("macOS: brew install ffmpeg")
        print("Windows: Download from https://ffmpeg.org/download.html")

    demo = create_interface()
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
