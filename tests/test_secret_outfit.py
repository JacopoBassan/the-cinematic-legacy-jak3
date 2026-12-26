"""Exercise the alternate outfit's static and moving Merc paths without disc data."""
import os
import unittest
from unittest.mock import patch

import numpy as np

with patch.dict(os.environ, CINEMATIC_BUILD_WORK=os.getenv('CINEMATIC_TEST_TEMP', '.')):
    from secret_outfit import DRAW, Reader, dark_outfit, draw_list, restore_eye_highlight, vec


class SecretOutfitTests(unittest.TestCase):
    def setUp(self):
        def texture(name, rgb, alpha):
            pixels = np.full((128, 64, 4), (*rgb, alpha), dtype=np.uint8)
            return dict(name=name, pixels=pixels.tobytes(), height=128, width=64)

        self.textures = [
            texture('jakb-hairtrans', (174, 154, 7), 27),
            texture('jakchires-hair-norm', (150, 128, 6), 54),
            texture('jakchires-hair-dark', (133, 154, 175), 54),
            dict(name='jakb-facert'), dict(name='jakb-eyebrow'), dict(name='eye'),
        ]
        self.vertices = np.zeros((12, 64), dtype=np.uint8)
        self.indices = np.arange(12, dtype=np.uint32)

        def draw(texture, start, eye=255):
            return DRAW.pack(0, texture, eye, start, 3, 1, 1)

        hair, face, brow, eye = draw(0, 0), draw(3, 3), draw(4, 6), draw(5, 9, 0)
        mod = (draw_list([hair, face]) + draw_list([brow, eye])
               + vec(self.vertices[:6].tobytes(), 64) + b'morph records')
        self.regular = dict(name='test', effects=[
            dict(draws=[hair, face, brow, eye], mod=mod, tail=b'flags')])

    def build(self):
        return dark_outfit(self.regular, self.textures, self.indices, self.vertices,
                           DRAW.pack(0, 3, 255, 0, 82, 50, 0))

    def test_native_horns_only_in_dark_static_and_animated_draw_lists(self):
        self.textures[4]['name'] = 'jakb-horn'
        original = self.regular['effects'][0]
        old = original['draws'][2]
        new = DRAW.pack(0, 4, 255, 6, 336, 112, 1)
        original['draws'][2] = new
        original['mod'] = original['mod'].replace(old, new)
        effect = self.build()['effects'][0]
        native = DRAW.pack(0, 3, 255, 0, 82, 50, 0)
        self.assertEqual(effect['draws'][2], native)
        reader = Reader(effect['mod'])
        self.assertNotIn(native, reader.draws())
        self.assertIn(native, reader.draws())
        self.assertIn(new, original['draws'])

    def test_static_and_moving_skin_share_palette_and_keep_eye(self):
        effect = self.build()['effects'][0]
        self.assertEqual([DRAW.unpack(d)[1] for d in effect['draws']], [6, -12, -9, 5])
        self.assertEqual(effect['draws'][3], self.regular['effects'][0]['draws'][3])
        self.assertEqual(DRAW.unpack(self.regular['effects'][0]['draws'][1])[1], 3)
        reader = Reader(effect['mod'])
        self.assertEqual(reader.draws() + reader.draws(), effect['draws'])
        local = np.frombuffer(reader.vector(64), 'u1').reshape(-1, 64)
        np.testing.assert_array_equal(local, self.vertices[:6])
        self.assertEqual(self.vertices[:, 63].tolist(), [255]*3 + [0]*3 + [254]*3 + [0]*3)
        self.assertTrue(np.all(self.vertices[:, :63] == 0))
        self.assertEqual(effect['mod'][reader.pos:], b'morph records')

    def test_palette_preserves_original_opacity_and_endpoints(self):
        self.build()
        data = np.frombuffer(self.textures[-1]['pixels'], 'u1').reshape(16, 256, 64, 4)
        self.assertTrue(np.all(data[..., 3] == 27))
        self.assertTrue(np.all(data[0, ..., :3] == [174, 154, 7]))
        self.assertTrue(np.all(data[-1, ..., :3] == [133, 154, 175]))

    def test_rejects_mismatched_clut(self):
        self.textures[2]['pixels'] = bytes(128*64*4)
        with self.assertRaisesRegex(ValueError, 'opacity'):
            self.build()

    def test_eye_highlight_follows_native_material_without_changing_live_slots(self):
        pair = [DRAW.pack(0, 0, side, side*3, 3, 1, 1) for side in (0, 1)]
        native = dict(effects=[dict(draws=pair[::-1], tail=b'orig\1\0\0\0\1\1')])
        eyes = dict(draws=pair.copy(), tail=b'eyes\0\0\0\0\1\0')
        armor = dict(draws=[DRAW.pack(0, 0, 255, 0, 3, 1, 1)], tail=b'gear\0\0\0\0\1\0')
        fitted = dict(effects=[armor, eyes])
        materials = [dict(name='pal-environment-front'), dict(name='bam-eyelight')]
        restore_eye_highlight(fitted, native, materials)
        self.assertEqual(eyes['tail'], b'eyes\1\0\0\0\1\0')
        self.assertEqual(eyes['draws'], pair)
        self.assertEqual(armor['tail'], b'gear\0\0\0\0\1\0')
        with self.assertRaisesRegex(ValueError, 'reflection map'):
            restore_eye_highlight(fitted, native, materials[::-1])
