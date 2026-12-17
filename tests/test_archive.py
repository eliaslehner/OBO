"""Fast archive tests. No JAX import, GPU, downloads or running notebook server."""
from hashlib import sha256
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

SUBMISSION = Path(__file__).resolve().parents[1] / "submission"


class ArchiveTests(unittest.TestCase):
    def test_archive(self):
        manifest = json.loads((SUBMISSION / "members.json").read_bytes())
        with ZipFile(SUBMISSION / "fabrication.zip") as archive:
            self.assertEqual(len(manifest), 9)
            self.assertEqual(archive.namelist(), list(manifest))
            for name, digest in manifest.items():
                with self.subTest(member=name):
                    self.assertNotRegex(name, r"[\\/]|^\.")
                    payload = archive.read(name)
                    self.assertEqual(sha256(payload).hexdigest(), digest)
                    if name not in ("report.json", "report.html"):
                        self.assertEqual(payload, (SUBMISSION / "source" / name).read_bytes())
            training = json.loads(archive.read("training.json"))
            self.assertEqual(training["checkpoint_sha256"], manifest[training["checkpoint"]])
            self.assertEqual(training["training_seeds"], [7103])
            plan = json.loads(archive.read("evaluation-plan.json"))
            self.assertEqual(plan["backend"], "hybrid")
            self.assertEqual(plan["sha256"], training["evaluation_digest"])
            self.assertEqual(plan["structure"], json.loads(archive.read("target.json"))["structure"])

    def test_offline_viewer(self):
        with ZipFile(SUBMISSION / "fabrication.zip") as archive:
            data = json.loads(archive.read("report.json"))
            html = archive.read("report.html")
        tag = b'<script id="data" type="application/json">'
        self.assertEqual(html.count(tag), 1)
        self.assertNotIn(b"<script src=", html)
        self.assertNotIn(b"{{DATA}}", html)
        payload = json.loads(html.partition(tag)[2].partition(b"</script>")[0])
        self.assertEqual(len(payload["geometry"]["xy"]), 24)
        self.assertEqual(len(data["runs"]), 4)
        # JS loses precision for these integers unless the viewer uses decimal strings.
        data["evaluation_seed"] = str(data["evaluation_seed"])
        data["training"]["evaluation_seed"] = str(data["training"]["evaluation_seed"])
        for rows in data["runs"].values():
            self.assertEqual(len(rows), 4000)
            for row in rows:
                row["episode_seed"] = str(row["episode_seed"])
        self.assertTrue(data == payload["report"], "Embedded report differs from archived records")


if __name__ == "__main__":
    unittest.main()
