"""Add spring and late-summer images, retaining the existing single-date July selection."""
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
    july_dates = pd.read_csv(root / "s2_july2019_selection.csv")
    july_images = np.load(root / "s2_july2019.npy", mmap_mode="r", allow_pickle=False)
    valid = np.load(root / "valid_mask.npy", mmap_mode="r", allow_pickle=False)
    dates_by_id = json.loads((root / "dates_s2.json").read_text(encoding="utf-8"))
    n = len(meta)
    if not np.array_equal(meta["idx"], np.arange(n)):
        raise ValueError("Ordre idx incohérent.")
    if not meta["ID_PATCH"].is_unique:
        raise ValueError("ID_PATCH doit être unique.")
    if not np.array_equal(meta["ID_PATCH"], july_dates["patch_id"]):
        raise ValueError("Ordre des patches différent de la sélection de juillet.")
    if not np.array_equal(july_dates["idx"], np.arange(n)):
        raise ValueError("Indices de juillet incohérents.")
    if july_images.shape != (n, 10, 128, 128) or valid.shape != (n, 128, 128):
        raise ValueError("Dimensions des tableaux incompatibles.")
    targets = {"s2_spring2019": "2019-05-01", "s2_late2019": "2019-08-25"}
    outputs = {name: root / f"{name}.npy" for name in targets}
    manifest = root / "s2_three2019_selection.csv"
    if any(p.exists() for p in [*outputs.values(), manifest]):
        raise FileExistsError("Préparation trois dates déjà présente ou partielle.")
    temps = {name: root / f"{name}.tmp.npy" for name in targets}
    arrays = {
        name: np.lib.format.open_memmap(
            temps[name], mode="w+", dtype=np.float32, shape=(n, 10, 128, 128)
        ) for name in targets
    }
    invalid = np.zeros((n, 128, 128), dtype=bool)
    records = []
    try:
        for i, row in meta.iterrows():
            pid = int(row["ID_PATCH"])
            series = np.load(args.s2_dir / f"S2_{pid}.npy", mmap_mode="r", allow_pickle=False)
            dates = pd.to_datetime([str(d) for d in dates_by_id[str(pid)]], format="%Y%m%d")
            if series.shape != (len(dates), 10, 128, 128):
                raise ValueError(f"Dimensions S2 incohérentes pour {pid}.")
            july = int(july_dates.iloc[i]["date_index"])
            if not 0 <= july < len(dates):
                raise ValueError(f"Indice juillet invalide pour {pid}.")
            if dates[july].strftime("%Y-%m-%d") != str(july_dates.iloc[i]["date"]):
                raise ValueError(f"Date juillet incohérente pour {pid}.")
            if not np.array_equal(july_images[i], series[july], equal_nan=True):
                raise ValueError(f"Image juillet différente de la série pour {pid}.")
            invalid[i] |= ~np.isfinite(july_images[i]).all(axis=0)
            selected = [july]
            records.append({"idx": i, "patch_id": pid, "source": "s2_july2019",
                            "date_index": july, "date": dates[july].strftime("%Y-%m-%d")})
            for name, reference in targets.items():
                j = int(np.argmin(np.abs((dates - pd.Timestamp(reference)).days)))
                selected.append(j)
                frame = np.asarray(series[j], dtype=np.float32)
                arrays[name][i] = frame
                invalid[i] |= ~np.isfinite(frame).all(axis=0)
                records.append({"idx": i, "patch_id": pid, "source": name,
                                "date_index": j, "date": dates[j].strftime("%Y-%m-%d")})
            if len(set(selected)) != 3:
                raise ValueError(f"Trois dates distinctes requises pour {pid}.")
            if (i + 1) % 100 == 0 or i + 1 == n:
                print(f"Préparation S2 trois dates : {i + 1}/{n} patches", flush=True)
        for array in arrays.values():
            array.flush()
        del array
    except BaseException:
        arrays.clear()
        for path in temps.values():
            path.unlink(missing_ok=True)
        raise
    arrays.clear()
    if invalid.any():
        np.save(root / "s2_three2019_invalid.npy", invalid)
        coords = np.argwhere(invalid)
        pd.DataFrame({
            "idx": coords[:, 0], "patch_id": meta["ID_PATCH"].to_numpy()[coords[:, 0]],
            "row": coords[:, 1], "col": coords[:, 2]
        }).to_csv(root / "s2_three2019_invalid.csv", index=False)
        for path in temps.values():
            path.unlink()
        raise ValueError("Pixels S2 non finis détectés. Convenir du masque commun avec le binôme.")
    for name, path in outputs.items():
        os.replace(temps[name], path)
    pd.DataFrame(records).to_csv(manifest, index=False)
    print("Préparation trois dates terminée. Aucun pixel NaN ou infini.", flush=True)
    print(f"Dates sélectionnées : {manifest}", flush=True)
    print("Le masque commun reste inchangé. Les nuages ne sont pas détectés.", flush=True)


if __name__ == "__main__":
    main()
