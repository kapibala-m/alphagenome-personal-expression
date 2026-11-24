"""Recover the five NB01 population labels for the 421-donor benchmark."""

import argparse
from pathlib import Path

import pandas as pd

from ._tables import write_tsv


POPULATION_COUNTS = {"CEU": 78, "FIN": 89, "GBR": 85, "TSI": 92, "YRI": 77}
ANCESTRY_CODES = {"Utah": "CEU", "Finnish": "FIN", "British": "GBR", "Tuscan": "TSI", "Yoruba": "YRI"}
POPULATION_COLUMNS = ["donor_id", "population"]


def validate_population(table):
    population = table[POPULATION_COLUMNS].drop_duplicates()
    if (
        population.isna().any().any() or population["donor_id"].eq("").any()
        or not population["donor_id"].is_unique
        or population["population"].value_counts().to_dict() != POPULATION_COUNTS
    ):
        raise ValueError("Expected one NB01 population for each of the 421 benchmark donors.")
    return population.sort_values("donor_id").reset_index(drop=True)


def read_population(path):
    table = pd.read_csv(path, sep="\t", dtype=str, usecols=POPULATION_COLUMNS)
    return validate_population(table).set_index("donor_id")["population"]


def prepare_population(cohort_path, metadata_path):
    cohort = pd.read_csv(
        cohort_path, dtype=str, usecols=["sample", "population"], keep_default_na=False,
    ).rename(columns={"sample": "donor_id", "population": "author_population"}).apply(lambda col: col.str.strip())
    if (
        not cohort["donor_id"].is_unique or cohort["donor_id"].eq("").any()
        or cohort["author_population"].value_counts().to_dict() != {"Non-YRI": 344, "YRI": 77}
    ):
        raise ValueError("Expected the original 421-donor samples.csv cohort.")

    columns = {
        "Characteristics[individual]": "donor_id",
        "Source Name": "source_donor",
        "Factor Value[individual]": "factor_donor",
        "Characteristics[ancestry category]": "ancestry",
        "Factor Value[ancestry category]": "factor_ancestry",
    }
    metadata = pd.read_csv(
        metadata_path, sep="\t", dtype=str, usecols=columns, keep_default_na=False,
    ).rename(columns=columns).apply(lambda col: col.str.strip())
    donor = metadata["donor_id"]
    if donor.eq("").any() or not (donor.eq(metadata["source_donor"]) & donor.eq(metadata["factor_donor"])).all():
        raise ValueError("Conflicting SDRF donor identifiers in Characteristics, Source Name, or Factor Value.")
    ancestry = metadata["ancestry"]
    factor = metadata["factor_ancestry"].replace({"Finland": "Finnish"})
    if ancestry.eq("").any() or not ancestry.eq(factor).all():
        raise ValueError("Conflicting SDRF ancestry labels in Characteristics and Factor Value.")
    metadata = metadata.loc[donor.isin(cohort["donor_id"]), ["donor_id", "ancestry"]].drop_duplicates()
    metadata["population"] = metadata["ancestry"].map(ANCESTRY_CODES)
    joined = cohort.merge(metadata[POPULATION_COLUMNS], on="donor_id", how="left", validate="one_to_one")
    population = validate_population(joined)
    if not joined["author_population"].eq("YRI").eq(joined["population"].eq("YRI")).all():
        raise ValueError("The NB01 population labels disagree with samples.csv.")
    return population


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True, help="The benchmark samples.csv.")
    parser.add_argument("--metadata", type=Path, required=True, help="The GEUVADIS E-GEUV-1.sdrf.txt.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    population = prepare_population(args.cohort, args.metadata)
    write_tsv(population, args.output)
    print(population["population"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
