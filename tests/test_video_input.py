"""CPU tests: bounded video sampling and isolated decoder invocation."""
import base64
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
import video_input as video

class VideoInputTest(unittest.TestCase):
    def test_rejects_local_file_and_bad_frame_count(self):
        for url in ('file:///etc/passwd', '/tmp/video.mp4', 'ftp://host/video'):
            with self.assertRaises(ValueError):
                video._read_video(url)
        for count in (0, 17, True, 2.5):
            with patch.object(video.shutil, 'which', return_value='/usr/bin/ffmpeg'):
                with self.assertRaises(ValueError):
                    video.video_parts({'video_url': 'data:video/mp4;base64,QQ==', 'max_frames': count})

    def test_samples_timestamps_and_never_gives_url_to_decoder(self):
        calls = []
        def run(args, **kw):
            calls.append(args)
            if args[0] == 'ffprobe':
                return SimpleNamespace(stdout=json.dumps({'format': {'duration': '4'}, 'streams': [{}]}).encode())
            for i in range(2):
                Path(args[-1].replace('%03d', f'{i+1:03d}')).write_bytes(b'PNG')
            return SimpleNamespace(stdout=b'')
        with patch.object(video.shutil, 'which', return_value='/usr/bin/ffmpeg'), patch.object(video.subprocess, 'run', side_effect=run):
            parts = video.video_parts({'video_url': {'url': 'data:video/mp4;base64,QQ=='}, 'max_frames': 2})
        self.assertEqual(len([p for p in parts if p['type'] == 'image']), 2)
        self.assertIn('0.000s', parts[1]['text'])
        self.assertIn('2.000s', parts[3]['text'])
        self.assertIn('no audio', parts[0]['text'])
        for args in calls:
            self.assertIn('file,pipe', args)
            self.assertFalse(any('data:' in a or 'https:' in a for a in args))

    def test_unknown_or_excessive_duration_rejected(self):
        for duration in ('nan', '121', '0'):
            with patch.object(video.shutil, 'which', return_value='ffmpeg'), patch.object(video.subprocess, 'run', return_value=SimpleNamespace(stdout=json.dumps({'format': {'duration': duration}, 'streams': [{}]}).encode())):
                with self.assertRaises(ValueError):
                    video.video_parts({'video_url': 'data:video/mp4;base64,QQ=='})

if __name__ == '__main__':
    unittest.main()
