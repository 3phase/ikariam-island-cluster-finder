import pandas as pd

FILE_PATH = "Book1.csv"

# (F,M), (D,M), (F,W), (D,S), (C,C)
CENTER = "(F,M)"

TARGETS = [
    "(F,W)",  # priority 1 after center
    "(D,S)",  # priority 2
    "(C,C)",  # priority 3
    "(D,M)",  # priority 4 - can be further away
]

WEIGHTS = {
    "(F,W)": 1.0,
    "(D,S)": 1.0,
    "(C,C)": 1.0,
    "(D,M)": 0.5,
}

TOP_N = 30
USE_MANHATTAN = True

MAX_DIST_PER_TARGET = {
    "(F,W)": None,   
    "(D,S)": None,   
    "(C,C)": None,
    "(D,M)": None,   0
}


def load_data(path):
    df = pd.read_csv(path)
    df = df.dropna(axis=1, how="all")

    needed_cols = ["X", "Y", "Combination"]
    missing = [c for c in needed_cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing cols: {missing}")

    df = df[needed_cols].copy()
    df["X"] = pd.to_numeric(df["X"], errors="coerce")
    df["Y"] = pd.to_numeric(df["Y"], errors="coerce")
    df["Combination"] = df["Combination"].astype(str).str.strip()
    df = df.dropna(subset=["X", "Y", "Combination"]).copy()

    df["X"] = df["X"].astype(int)
    df["Y"] = df["Y"].astype(int)

    return df


def distance(a, b, use_manhattan=True):
    if use_manhattan:
        return abs(a["X"] - b["X"]) + abs(a["Y"] - b["Y"])
    return ((a["X"] - b["X"]) ** 2 + (a["Y"] - b["Y"]) ** 2) ** 0.5


def nearest(center_row, candidates, use_manhattan=True):
    best_row = None
    best_dist = float("inf")

    for _, row in candidates.iterrows():
        d = distance(center_row, row, use_manhattan=use_manhattan)
        if d < best_dist:
            best_dist = d
            best_row = row

    return best_row, best_dist


def build_clusters(df, center_combination, targets, weights, top_n=20, use_manhattan=True):
    centers = df[df["Combination"] == center_combination].copy()
    if centers.empty:
        raise ValueError(f"No center from type {center_combination}")

    clusters = []

    for _, center in centers.iterrows():
        cluster = {
            "center_combination": center_combination,
            "center_x": int(center["X"]),
            "center_y": int(center["Y"]),
        }

        score = 0.0
        valid = True

        for comb in targets:
            candidates = df[df["Combination"] == comb]
            if candidates.empty:
                valid = False
                break

            best_row, best_dist = nearest(center, candidates, use_manhattan=use_manhattan)
            if best_row is None:
                valid = False
                break

            max_allowed = MAX_DIST_PER_TARGET.get(comb)
            if max_allowed is not None and best_dist > max_allowed:
                valid = False
                break

            cluster[f"{comb}_x"] = int(best_row["X"])
            cluster[f"{comb}_y"] = int(best_row["Y"])
            cluster[f"{comb}_dist"] = best_dist

            score += WEIGHTS.get(comb, 1.0) * best_dist

        if valid:
            cluster["score"] = round(score, 4)
            cluster["max_dist"] = max(
                cluster.get(f"{comb}_dist", 0) for comb in targets
            )
            clusters.append(cluster)

    clusters_df = pd.DataFrame(clusters)
    if clusters_df.empty:
        return clusters_df

    clusters_df = clusters_df.sort_values(
        by=["score", "max_dist", "center_x", "center_y"],
        ascending=[True, True, True, True]
    ).reset_index(drop=True)

    return clusters_df.head(top_n)


def print_clusters(clusters_df, targets):
    if clusters_df.empty:
        print("No valid clusters found.")
        return

    for i, row in clusters_df.iterrows():
        print("=" * 70)
        print(
            f"Cluster #{i + 1} | score={row['score']} | "
            f"center {row['center_combination']} @ ({row['center_x']},{row['center_y']}) | "
            f"max_dist={row['max_dist']}"
        )

        for comb in targets:
            print(
                f"  {comb:>5} -> "
                f"({row[f'{comb}_x']},{row[f'{comb}_y']}) | "
                f"dist={row[f'{comb}_dist']}"
            )

    print("=" * 70)


def main():
    df = load_data(FILE_PATH)

    print("Combos available:")
    print(sorted(df["Combination"].unique().tolist()))
    print()

    clusters_df = build_clusters(
        df=df,
        center_combination=CENTER,
        targets=TARGETS,
        weights=WEIGHTS,
        top_n=TOP_N,
        use_manhattan=USE_MANHATTAN,
    )

    print_clusters(clusters_df, TARGETS)

    if not clusters_df.empty:
        output_path = "possible_clusters.csv"
        clusters_df.to_csv(output_path, index=False)
        print()
        print(f"Result stored in: {output_path}")


if __name__ == "__main__":
    main()
