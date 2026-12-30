import ast
from pathlib import Path
import tempfile
import unittest

import torch

from intent_classifier import IntentClassifier, IntentNetwork, features, vectorize
from semantic_matcher import (
    SENSITIVE_INTENTS,
    char_ngram_vector,
    cosine_similarity,
    explain_match,
    match_semantic,
    phonetic_key,
)


class SemanticMatcherTests(unittest.TestCase):
    def test_open_app_typos_and_splits(self):
        cases = {
            'open broser': 'browser',
            'opn brozer': 'browser',
            'opn spotfy': 'spotify',
            'open spotifi': 'spotify',
            'open youtub': 'youtube',
            'open you tube': 'youtube',
            'open calclator': 'calculator',
            'open calcu': 'calculator',
            'open setings': 'settings',
            'open settins': 'settings',
            'open taks manager': 'task manager',
            'open git hub': 'github',
            'open githb': 'github',
            'open vscod': 'vscode',
            'open vs code': 'vscode',
            'open downlods': 'downloads',
            'open documnts': 'documents',
        }
        for text, expected_target in cases.items():
            with self.subTest(text=text):
                result = match_semantic(text)
                self.assertIsNotNone(result, f'Expected match for {text!r}')
                intent, payload, confidence = result
                self.assertEqual(intent, 'open_app')
                self.assertEqual(payload, expected_target)
                self.assertGreaterEqual(confidence, 0.68)
                self.assertLessEqual(confidence, 1.0)

    def test_basic_system_and_memory_typos(self):
        cases = {
            'batery status': ('battery_status', ''),
            'battry level': ('battery_status', ''),
            'check batery': ('battery_status', ''),
            'check memry': ('memory_report', ''),
            'memori usage': ('memory_report', ''),
            'check memry usage': ('memory_report', ''),
            'volum up': ('adjust_volume', {'direction': 'up', 'amount': 10}),
            'incrase volume': ('adjust_volume', {'direction': 'up', 'amount': 10}),
            'volum down': ('adjust_volume', {'direction': 'down', 'amount': 10}),
            'decrase volume': ('adjust_volume', {'direction': 'down', 'amount': 10}),
            'systm status': ('system_status', ''),
            'disk spac': ('disk_usage', ''),
            'internt status': ('internet_status', ''),
            'take screnshot': ('take_screenshot', ''),
            'screnshot': ('take_screenshot', ''),
        }
        for text, (expected_intent, expected_payload) in cases.items():
            with self.subTest(text=text):
                result = match_semantic(text)
                self.assertIsNotNone(result, f'Expected match for {text!r}')
                intent, payload, confidence = result
                self.assertEqual(intent, expected_intent)
                self.assertEqual(payload, expected_payload)
                self.assertGreaterEqual(confidence, 0.72)
                self.assertLessEqual(confidence, 1.0)

    def test_window_control_typos(self):
        cases = {
            'show deskop': 'show_desktop',
            'minmize window': 'minimize_window',
            'maxmize window': 'maximize_window',
            'new tab': 'new_tab',
            'refreh page': 'refresh_page',
        }
        for text, expected_key in cases.items():
            with self.subTest(text=text):
                result = match_semantic(text)
                self.assertIsNotNone(result, f'Expected match for {text!r}')
                intent, payload, confidence = result
                self.assertEqual(intent, 'window_control')
                self.assertEqual(payload, expected_key)
                self.assertGreaterEqual(confidence, 0.72)

    def test_negative_and_unrelated_rejected(self):
        negatives = [
            '',
            '   ',
            'A completely unknown sentence',
            'hello',
            'who won the match',
            'what is quantum gravity',
            'tell me a joke about cats',
            'how does photosynthesis work',
            'what time is it',
            'open door',
            'check weather',
        ]
        for text in negatives:
            with self.subTest(text=text):
                self.assertIsNone(match_semantic(text))
                self.assertIsNone(explain_match(text))

    def test_sensitive_and_destructive_intents_never_trigger(self):
        sensitive_phrases = [
            'close whatsapp',
            'close chrome',
            'quit spotify',
            'lock screen',
            'lok scren',
            'forget python',
            'forget memory',
            'delete topic neural networks',
            'retrain model',
            'retrain command model',
            'uninstall discord',
            'shutdown computer',
        ]
        for text in sensitive_phrases:
            with self.subTest(text=text):
                result = match_semantic(text)
                self.assertIsNone(result, f'Sensitive phrase should not match: {text!r} -> {result!r}')
        self.assertEqual(
            SENSITIVE_INTENTS,
            frozenset({'close_app', 'lock_screen', 'forget_topic', 'forget_memory', 'retrain_model'}),
        )

    def test_unsafe_shell_commands_rejected(self):
        unsafe = [
            'powershell Remove-Item x',
            'open browser; whoami',
            'open spotify && dir',
            'cmd.exe /c calc',
            'eval("1+1")',
            'exec("import os")',
            'open $(whoami)',
        ]
        for text in unsafe:
            with self.subTest(text=text):
                self.assertIsNone(match_semantic(text))

    def test_explain_match_structure(self):
        info = explain_match('opn spotfy')
        self.assertIsNotNone(info)
        self.assertEqual(
            set(info.keys()),
            {'tokens', 'matched_verb', 'matched_target', 'intent', 'payload', 'confidence'},
        )
        self.assertEqual(info['tokens'], ['opn', 'spotfy'])
        self.assertEqual(info['matched_verb'], 'open')
        self.assertEqual(info['matched_target'], 'spotify')
        self.assertEqual(info['intent'], 'open_app')
        self.assertEqual(info['payload'], 'spotify')
        self.assertGreaterEqual(info['confidence'], 0.72)

    def test_similarity_and_phonetic_helpers(self):
        self.assertEqual(phonetic_key('phone'), phonetic_key('fone'))
        self.assertEqual(phonetic_key('spotify'), phonetic_key('spotifi'))
        self.assertEqual(phonetic_key('browser'), phonetic_key('brozer'))
        vec_a = char_ngram_vector('calculator')
        vec_b = char_ngram_vector('calclator')
        vec_c = char_ngram_vector('quantum')
        self.assertGreater(cosine_similarity(vec_a, vec_b), cosine_similarity(vec_a, vec_c))

    def test_ast_no_unsafe_calls(self):
        source = Path(__file__).resolve().parent.parent / 'semantic_matcher.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, {'eval', 'exec', '__import__', 'compile'})
                elif isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(node.func.attr, 'system')
                for kw in node.keywords:
                    if kw.arg == 'shell':
                        self.assertFalse(isinstance(kw.value, ast.Constant) and kw.value.value is True)

    def test_intent_classifier_backward_compatibility_and_subword_mode(self):
        # Default features() stays word + bigram only (no c3:/c4: keys).
        base_feats = features('Open Spotify')
        self.assertEqual(base_feats, ['open', 'spotify', 'open spotify'])
        self.assertFalse(any(f.startswith('c3:') for f in base_feats))

        # Opt-in subword features emit c3: and c4: keys.
        sub_feats = features('Open Spotify', include_subwords=True)
        self.assertTrue(any(f.startswith('c3:') for f in sub_feats))
        self.assertTrue(any(f.startswith('c4:') for f in sub_feats))

        # Existing checkpoint loads in legacy mode and predicts normally.
        clf = IntentClassifier()
        self.assertIsNotNone(clf.model)
        self.assertFalse(clf.include_subwords)
        pred = clf.predict('Open Spotify')
        self.assertEqual(pred['intent'], 'open_app')

        # Synthetic checkpoint with feature_mode='word_bigram_char' auto-enables subwords.
        sample_feats = sorted(set(features('open spotify', include_subwords=True)))
        vocab = {k: i for i, k in enumerate(sample_feats)}
        labels = ['open_app', 'unknown']
        net = IntentNetwork(len(vocab), len(labels))
        with torch.no_grad():
            for layer in net.layers:
                if hasattr(layer, 'bias') and layer.bias is not None:
                    layer.bias.zero_()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / 'intent_classifier.pth'
            torch.save({
                'state_dict': net.state_dict(),
                'vocabulary': vocab,
                'labels': labels,
                'feature_mode': 'word_bigram_char',
            }, ckpt_path)
            sub_clf = IntentClassifier(model_dir=tmp, threshold=0.0)
            self.assertIsNotNone(sub_clf.model)
            self.assertTrue(sub_clf.include_subwords)
            # Misspelled word still activates shared c3:/c4: subword features.
            vec = vectorize('opn spotfy', vocab)
            self.assertTrue(torch.any(vec))
            self.assertEqual(sub_clf.predict('opn spotfy')['intent'] in labels, True)


if __name__ == '__main__':
    unittest.main()
