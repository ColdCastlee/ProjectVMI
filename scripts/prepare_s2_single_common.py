"""Prepare one Sentinel-2 image per metadata row for joint fusion."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--s2-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.processed
    meta = pd.read_csv(root / "meta.csv")
    labels = np.load(root / "labels.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(root / "valid_mask.npy", mmap_mode="r", allow_pickle=False)
    q = np.load(root / "tessera_2019_q.npy", mmap_mode="r", allow_pickle=False)
    dates_by_id = json.loads((root / "dates_s2.json").read_text(encoding="utf-8"))
    n = len(meta)
    if labels.shape != (n, 128, 128) or valid.shape != labels.shape:
        raise ValueError("Labels, masque et métadonnées incompatibles.")
    if q.shape != (n, 128, 128, 128):
        raise ValueError("Forme TESSERA incompatible avec les métadonnées.")
    if not np.array_equal(meta["idx"].to_numpy(), np.arange(n)):
        raise ValueError("Les lignes de meta.csv doivent suivre idx = 0..N-1.")
    if not meta["ID_PATCH"].is_unique:
        raise ValueError("ID_PATCH doit être unique.")

    output = root / "s2_july2019_nearest0706.npy"
    manifest = root / "s2_july2019_nearest0706_selection.csv"
    if output.exists() or manifest.exists():
        raise FileExistsError("Préparation déjà présente. Vérifier les fichiers avant de relancer.")
    temp = root / "s2_july2019_nearest0706.tmp.npy"
    images = np.lib.format.open_memmap(
        temp, mode="w+", dtype=np.float32, shape=(n, 10, 128, 128)
    )
    invalid = np.zeros((n, 128, 128), dtype=bool)
    records = []
    try:
        for i, row in meta.iterrows():
            pid = int(row["ID_PATCH"])
            series = np.load(args.s2_dir / f"S2_{pid}.npy", mmap_mode="r", allow_pickle=False)
            dates = pd.to_datetime(
                [str(value) for value in dates_by_id[str(pid)]], format="%Y%m%d"
            )
            if series.shape != (len(dates), 10, 128, 128):
                raise ValueError(f"Dimensions Sentinel-2 incohérentes pour le patch {pid}.")
            reference = pd.Timestamp("2019-07-06")
            j = int(np.argmin(np.abs((dates - reference).days)))
            frame = np.asarray(series[j], dtype=np.float32)
            invalid[i] = ~np.isfinite(frame).all(axis=0)
            images[i] = frame
            records.append({
                "idx": i, "patch_id": pid, "date_index": j,
                "date": dates[j].strftime("%Y-%m-%d"),
                "invalid_pixels": int(invalid[i].sum()),
            })
            if (i + 1) % 100 == 0 or i + 1 == n:
                print(f"Préparation S2 : {i + 1}/{n} patches", flush=True)
        images.flush()
    except BaseException:
        del images
        temp.unlink(missing_ok=True)
        raise
    del images
    report = pd.DataFrame(records)
    # Preserve the common mask. Export coordinates before any shared-mask revision.
    if invalid.any():
        np.save(root / "s2_july2019_nearest0706_invalid.npy", invalid)
        coords = np.argwhere(invalid)
        pd.DataFrame({
            "idx": coords[:, 0],
            "patch_id": meta["ID_PATCH"].to_numpy()[coords[:, 0]],
            "row": coords[:, 1], "col": coords[:, 2],
        }).to_csv(root / "s2_july2019_nearest0706_invalid.csv", index=False)
        report.to_csv(root / "s2_july2019_nearest0706_selection_check.csv", index=False)
        temp.unlink()
        raise ValueError(
            "Pixels S2 non finis détectés. Rapports s2_july2019_nearest0706_invalid.* créés. "
            "Partager le masque avec le binôme et convenir du masque commun avant l'entraînement."
        )
    report.to_csv(manifest, index=False)
    os.replace(temp, output)
    print(f"Images : {output}", flush=True)
    print(f"Dates : {manifest}", flush=True)
    print("Aucun pixel NaN ou infini aux dates sélectionnées.", flush=True)
    print("Les nuages et les ombres ne sont pas détectés par ce contrôle.", flush=True)


if __name__ == "__main__":
    main()
