import ast
from pathlib import Path
import unittest

import numpy as np

import voice_enhancer

ROOT = Path(__file__).resolve().parents[1]


class VoiceEnhancerTests(unittest.TestCase):
    def test_preprocess_audio_boosts_quiet_speech(self):
        t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
        quiet = (250.0 * np.sin(2 * np.pi * 440.0 * t)).astype(np.int16)
        raw_rms = float(np.sqrt(np.mean(quiet.astype(np.float32) ** 2)))

        processed = voice_enhancer.preprocess_audio(quiet)
        self.assertEqual(processed.dtype, np.int16)
        self.assertEqual(processed.shape, quiet.shape)
        proc_rms = float(np.sqrt(np.mean(processed.astype(np.float32) ** 2)))
        self.assertGreater(proc_rms, raw_rms * 5.0)

    def test_preprocess_audio_handles_float_input_and_preserves_2d_shape(self):
        t = np.linspace(0, 0.25, 4000, endpoint=False, dtype=np.float32)
        quiet_float = (0.01 * np.sin(2 * np.pi * 300.0 * t)).reshape(-1, 1)

        processed = voice_enhancer.preprocess_audio(quiet_float)
        self.assertEqual(processed.dtype, np.int16)
        self.assertEqual(processed.shape, quiet_float.shape)
        proc_rms = float(np.sqrt(np.mean(processed.astype(np.float32) ** 2)))
        self.assertGreater(proc_rms, 1000.0)

    def test_preprocess_audio_removes_dc_offset(self):
        t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
        biased = (4000.0 + 300.0 * np.sin(2 * np.pi * 440.0 * t)).astype(np.int16)

        processed = voice_enhancer.preprocess_audio(biased)
        self.assertEqual(processed.dtype, np.int16)
        self.assertLess(abs(float(np.mean(processed))), 5.0)

    def test_preprocess_audio_silence_and_empty_safety(self):
        empty = voice_enhancer.preprocess_audio(np.array([], dtype=np.int16))
        self.assertEqual(empty.dtype, np.int16)
        self.assertEqual(empty.size, 0)

        none_result = voice_enhancer.preprocess_audio(None)
        self.assertEqual(none_result.dtype, np.int16)
        self.assertEqual(none_result.size, 0)

        zeros = np.zeros((1600, 1), dtype=np.int16)
        out = voice_enhancer.preprocess_audio(zeros)
        self.assertEqual(out.shape, zeros.shape)
        self.assertEqual(int(np.max(np.abs(out))), 0)

        tiny_noise = np.array([1, -1, 2, -2, 0, 1, -1], dtype=np.int16)
        out_noise = voice_enhancer.preprocess_audio(tiny_noise)
        self.assertLessEqual(int(np.max(np.abs(out_noise))), 5)

    def test_preprocess_audio_soft_clips_loud_peaks(self):
        loud = np.array([32767, -32767, 25000, -25000], dtype=np.int16)
        processed = voice_enhancer.preprocess_audio(loud)
        self.assertEqual(processed.dtype, np.int16)
        self.assertLessEqual(int(np.max(np.abs(processed))), 32767)

    def test_adaptive_threshold_clamping(self):
        self.assertAlmostEqual(voice_enhancer.adaptive_threshold(0.0), 180.0)
        self.assertAlmostEqual(voice_enhancer.adaptive_threshold(50.0), 180.0)
        self.assertAlmostEqual(voice_enhancer.adaptive_threshold(-25.0), 180.0)
        self.assertAlmostEqual(voice_enhancer.adaptive_threshold(float("nan")), 180.0)
        self.assertAlmostEqual(voice_enhancer.adaptive_threshold(200.0), 520.0)
        self.assertAlmostEqual(voice_enhancer.adaptive_threshold(900.0), 1200.0)

    def test_is_wake_word_positive_and_negative(self):
        for text in (
            "nova",
            "hey nova",
            "Nova, open Spotify",
            "novah",
            "noba",
            "no va",
            "no   va open browser",
            "nova's",
            "nova\u2019s",
        ):
            with self.subTest(positive=text):
                self.assertTrue(voice_enhancer.is_wake_word(text))

        for text in (
            "",
            None,
            "over",
            "cover",
            "november",
            "innovation",
            "supernova",
            "know value",
            "no vacation",
        ):
            with self.subTest(negative=text):
                self.assertFalse(voice_enhancer.is_wake_word(text))

    def test_clean_transcript_removes_artifacts_and_hallucinations(self):
        self.assertEqual(voice_enhancer.clean_transcript("[BLANK_AUDIO]"), "")
        self.assertEqual(voice_enhancer.clean_transcript("  [Music]  "), "")
        self.assertEqual(voice_enhancer.clean_transcript("[Silence]"), "")
        self.assertEqual(voice_enhancer.clean_transcript("Thank you for watching."), "")
        self.assertEqual(voice_enhancer.clean_transcript("  thanks for watching!  "), "")
        self.assertEqual(voice_enhancer.clean_transcript("Subscribe."), "")
        self.assertEqual(
            voice_enhancer.clean_transcript("[BLANK_AUDIO] Thank you for watching."),
            "",
        )
        self.assertEqual(
            voice_enhancer.clean_transcript("  [Music]  open   spotify  [Silence]  "),
            "open spotify",
        )
        self.assertEqual(
            voice_enhancer.clean_transcript("subscribe to my channel calendar"),
            "subscribe to my channel calendar",
        )
        self.assertEqual(voice_enhancer.clean_transcript(None), "")

    def test_build_whisper_options(self):
        opts = voice_enhancer.build_whisper_options()
        self.assertEqual(opts["language"], "en")
        self.assertEqual(opts["beam_size"], 1)
        self.assertEqual(opts["best_of"], 1)
        self.assertTrue(opts["vad_filter"])
        self.assertEqual(opts["vad_parameters"], {"min_silence_duration_ms": 350})
        self.assertFalse(opts["condition_on_previous_text"])
        self.assertEqual(opts["temperature"], 0.0)
        prompt = opts["initial_prompt"]
        for term in ("NOVA", "Spotify", "VS Code", "Task Manager", "battery status", "screenshot", "reminders"):
            self.assertIn(term, prompt)
        # Returned dict should not share mutable state across calls.
        opts["beam_size"] = 5
        self.assertEqual(voice_enhancer.build_whisper_options()["beam_size"], 1)

    def test_no_shell_execution_in_voice_enhancer(self):
        tree = ast.parse((ROOT / "voice_enhancer.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                self.assertFalse(
                    any(
                        k.arg == "shell"
                        and isinstance(k.value, ast.Constant)
                        and k.value.value
                        for k in node.keywords
                    )
                )
                self.assertNotIn(ast.unparse(node.func), ("eval", "exec", "os.system"))


if __name__ == "__main__":
    unittest.main()
