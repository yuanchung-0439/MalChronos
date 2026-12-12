import unittest

from tools.check_commit import validate


class CommitFormat(unittest.TestCase):
    def test_valid_headers(self):
        for title in [
            "fix(data): sort timestamps in UTC",
            "feat(report)!: change CSV columns\n\nBREAKING CHANGE: remove legacy keys",
            "test(time-split): 驗證跨月邊界",
            "ci(git): " + "a" * 63,
        ]:
            with self.subTest(title=title):
                self.assertIsNone(validate(title))

    def test_invalid_headers(self):
        for title in [
            "",
            "update",
            "wip(repo): test",
            "fix: no scope",
            "docs(): empty",
            "feat(Data): case",
            "ci(git): ",
            "ci(git): " + "a" * 64,
            "test(git): missing separator\nbody",
            "docs(repo): trailing period.",
        ]:
            with self.subTest(title=title):
                self.assertIsNotNone(validate(title))
