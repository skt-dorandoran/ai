"""데이터와 모델 없이 도는 시험. 문장은 모두 시험용으로 지어낸 것이다.  python -m unittest discover tests"""
import collections, io, json, os, subprocess, sys, tempfile, unittest

import numpy as np

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = tempfile.TemporaryDirectory()
os.environ["STT_WORK"] = WORK.name
sys.path[:0] = [f"{TOP}/core", f"{TOP}/prepare", f"{TOP}/mobile"]
import align, bytetokens, common, make_lists, pack, packs, score, split


def piece(i, text, speaker="가", grade="1", sec=2.0, **more):
    return dict(id=f"p{i}", text=text, text_verbatim=text, speaker=speaker, grade=grade, kind="시험", sec=sec) | more


class Score(unittest.TestCase):
    def test_distance(self):
        self.assertEqual(score.distance("가나다", "가다"), 1)
        self.assertEqual(score.distance("", "가나"), 2)

    def test_numbers_and_marks_do_not_count(self):
        self.assertEqual(score.errors("3시에 만나요.", "세시에 만나요")[0], 0)

    def test_report_sums_letters(self):
        rows = [piece(0, "가나다라") | dict(heard="가나다"), piece(1, "가나") | dict(heard="가나")]
        self.assertEqual(score.report(rows)["전체"]["cer"], round(100 / 6, 2))

    def test_stammer_takes_better_reference(self):
        row = piece(0, "사과 주세요") | dict(text_verbatim="사 사과 주세요", heard="사 사과 주세요")
        self.assertEqual(score.report([row])["전체"]["cer"], 0)


class Plan(unittest.TestCase):
    def setUp(self):
        names = "가나다라마바사아자차"
        self.own = [piece(i, f"{names[i % 10]}{names[i // 10]} 문장.", speaker=f"s{i % 4}") for i in range(80)]
        self.gen = [piece(100 + i, f"일반 {names[i % 10]}{names[i // 10]}{names[i % 7]}.", speaker=f"g{i}", set="zeroth") for i in range(100)]

    def mixer(self):
        return packs.Mixer(self.own, self.gen, [5] * 180, 7, 2, 0.4, speaker_cap=15, max_sec=10.0)

    def test_same_seed_same_plan(self):
        self.assertEqual(self.mixer().epoch(1), self.mixer().epoch(1))

    def test_caps_share_and_length(self):
        m = self.mixer()
        items = m.epoch(0)
        who = collections.Counter(m.rows[i]["speaker"] for ids, _ in items for i in ids if i < 80)
        self.assertLessEqual(max(who.values()), 15)
        self.assertAlmostEqual(sum(ids[0] >= 80 for ids, _ in items) / len(items), 0.4, delta=0.05)
        self.assertTrue(all(2.0 * len(ids) + sum(gaps) <= 10.001 for ids, gaps in items))

    def test_sentence_cap(self):
        picked = packs.pick_capped([["가"]] * 5 + [["나"]], 2, [0] * 6)
        self.assertEqual(sorted(picked), [0, 1, 5])


class Pack(unittest.TestCase):
    def test_write_and_read_back(self):
        import soundfile
        rows, waves = [], []
        for i in range(3):
            wave, out = np.sin(np.arange(16000 + 500 * i) / 20).astype(np.float32) / 2, io.BytesIO()
            soundfile.write(out, wave, 16000, format="FLAC", subtype="PCM_16")
            rows.append((piece(i, "시험", sec=len(wave) / 16000), out.getvalue()))
            waves.append(wave)
        pack.pack("trial", rows)
        sounds = packs.Sounds("trial")
        for r, wave in zip(packs.load_rows("trial"), waves):
            self.assertLess(np.abs(sounds(r) - wave).max(), 1e-3)

    def test_own_order_uses_every_piece_once(self):
        rows = [piece(i, f"문장 {'가나다라마'[i % 5]}.", grade="123"[i % 3]) for i in range(30)]
        self.assertEqual(sorted(pack.own_order(rows)), list(range(30)))


class Lists(unittest.TestCase):
    def test_speaker_groups_stay_together(self):
        rows = [dict(speaker=s) for s in ("01-AA-M-60-XX", "02-AA-M-63-XX", "03-AA-F-60-XX")]
        g = common.speaker_groups(rows)
        self.assertEqual(g["01-AA-M-60-XX"], g["02-AA-M-63-XX"])
        self.assertNotEqual(g["01-AA-M-60-XX"], g["03-AA-F-60-XX"])

    def test_spread_balances_grades(self):
        rows = [piece(i, f"글 {'가나다라마바'[i % 6]}.", grade="123"[i % 3], speaker=f"s{i % 5}") for i in range(60)]
        got = make_lists.spread(rows, {"1": 4, "2": 4, "3": 4})
        self.assertEqual(collections.Counter(r["grade"] for r in got), {"1": 4, "2": 4, "3": 4})

    def test_held_out_script(self):
        self.assertTrue(split.held_out("04-2000") and not split.held_out("02-04"))


class Align(unittest.TestCase):
    def test_finds_letters_in_order(self):
        emit = np.full((40, 3), -12.0, np.float32)
        blank = np.full(40, -0.1, np.float32)
        for k, t in enumerate((5, 15, 30)):
            emit[t:t + 2, k], blank[t:t + 2] = -0.05, -9.0
        spans, _ = align.align(emit, blank, np.full(40, -12.0, np.float32), [0, 1, 2], [3])
        self.assertEqual([s[0] for s in spans], [5, 15, 30])


class Tokens(unittest.TestCase):
    def test_split_hangul_survives(self):
        raw = "척쓰벌".encode()
        self.assertEqual(bytetokens.decode("".join(chr(0x100 + b) for b in raw)), "척쓰벌")


class Choose(unittest.TestCase):
    def choose(self, frozen, slow):
        os.makedirs(f"{WORK.name}/results", exist_ok=True)
        with open(f"{WORK.name}/results/train_log.jsonl", "w") as f:
            for run, best in (("frozen", frozen), ("slow", slow)):
                f.write(json.dumps(dict(run=run, arm=run, kind="valid", best=dict(best=best))) + "\n")
                f.write(json.dumps(dict(run=run, arm=run, kind="stop", why="정한 스텝까지 함")) + "\n")
        subprocess.run([sys.executable, f"{TOP}/train/train.py", "--choose", "frozen", "slow"], check=True, capture_output=True)
        with open(f"{WORK.name}/chosen.json") as f:
            return json.load(f)["run"]

    def test_small_gap_picks_frozen(self):
        self.assertEqual(self.choose(19.02, 18.91), "frozen")

    def test_large_gap_picks_lower(self):
        self.assertEqual(self.choose(19.5, 18.9), "slow")


if __name__ == "__main__":
    unittest.main()
