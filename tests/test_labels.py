"""Loader and evaluation checks on synthetic TSVs in the official MTG-Jamendo format."""
import importlib.util
from pathlib import Path

import numpy as np

from utils.dataset import MTGJamendoDataset
from utils.hierarchy import GENRES, MOODS, SUBGENRES, get_hierarchy_config
from utils.metrics import evaluate

H = get_hierarchy_config()
HEADER = "TRACK_ID\tARTIST_ID\tALBUM_ID\tPATH\tDURATION\tTAGS\n"
TRACKS = [
    # extra tags are extra tab-separated columns, as in the official files
    ["genre---hiphop", "genre---techno", "instrument---piano", "mood/theme---dark"],
    ["genre---rnb", "genre---drumnbass", "mood/theme---energetic"],
    ["genre---jazz"],
    ["instrument---piano"],
]


def _dataset(root: Path) -> MTGJamendoDataset:
    split = root / "splits" / "split-0"
    split.mkdir(parents=True)
    (root / "audio").mkdir()
    lines = []
    for i, tags in enumerate(TRACKS):
        (root / "audio" / f"{i}.mp3").touch()
        lines.append("\t".join([f"track_{i}", "artist_0", "album_0", f"{i}.mp3", "31.0", *tags]))
    (split / "autotagging-test.tsv").write_text(HEADER + "\n".join(lines) + "\n")
    return MTGJamendoDataset(str(root), split="test")


def _on(vec, names, value=1.0):
    return {names[i] for i in np.flatnonzero(vec == value)}


def test_every_tag_is_read(tmp_path):
    ds = _dataset(tmp_path)
    assert len(ds) == 3  # instrument-only track dropped
    mood, genre, sub = ds._parse_labels(ds.items[0])
    assert _on(mood, MOODS) == {"dark"}
    assert _on(genre, GENRES) == {"hip-hop", "electronic"}
    assert _on(sub, SUBGENRES) == {"techno"}
    assert "house" in _on(sub, SUBGENRES, 0.5)
    _, genre, sub = ds._parse_labels(ds.items[1])
    assert _on(genre, GENRES) == {"r&b", "electronic"}
    assert _on(sub, SUBGENRES) == {"drum and bass"}


def test_evaluate_scores_all_levels_and_rare_common(tmp_path):
    ds = _dataset(tmp_path)
    targets = np.stack([np.concatenate(ds._parse_labels(r)) for r in ds.items])
    counts = ds.subgenre_counts()
    assert counts["techno"] == 1 and counts["house"] == 0
    counts["techno"] = 500  # common; "drum and bass" stays rare

    def run(train_counts):
        return evaluate((targets == 1).astype(float), targets,
                        H["n_mood"], H["n_genre"], H["n_subgenre"],
                        H["genre_to_mood"], H["subgenre_to_genre"],
                        SUBGENRES, train_counts)

    res = run(counts)
    for key in ("mAP_mood", "mAP_genre", "mAP_subgenre",
                "mAP_subgenre_rare", "mAP_subgenre_common"):
        assert res[key] == 1.0, key
    assert np.isnan(run({})["mAP_subgenre_common"])


def test_downloader_fetches_the_files_the_loader_reads():
    path = Path(__file__).parent.parent / "scripts" / "download_mtg_jamendo.py"
    spec = importlib.util.spec_from_file_location("downloader", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert sorted(mod.SPLIT_FILES) == [
        f"split-0/autotagging-{s}.tsv" for s in ("test", "train", "validation")]
    assert all(url.endswith(name) for name, url in mod.SPLIT_FILES.items())
