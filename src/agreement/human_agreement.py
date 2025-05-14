import os
import csv
import argparse
import numpy as np
from statsmodels.stats.inter_rater import fleiss_kappa
from statsmodels.stats.inter_rater import aggregate_raters
from sklearn.metrics import cohen_kappa_score as cohens_kappa

LABEL_MAPPING = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "-1": 10,
}

def compute_fleiss_agreement(annotations, n_cat=11):
    first_annotations, second_annotations, third_annotations = annotations

    first_annotations = np.array(first_annotations)
    second_annotations = np.array(second_annotations)
    third_annotations = np.array(third_annotations)

    array_table = np.array([
        first_annotations, 
        second_annotations,
        third_annotations,
    ])

    array_table = aggregate_raters(array_table.T, n_cat=n_cat)
    kappa_score = fleiss_kappa(array_table[0])
    return kappa_score

def compute_cohen_agreement(annotations, n_cat=11):
    first_annotations, second_annotations, third_annotations = annotations

    first_annotations = np.array(first_annotations)
    second_annotations = np.array(second_annotations)
    third_annotations = np.array(third_annotations)

    annotator_pairs = [
        (first_annotations, second_annotations),
        (first_annotations, third_annotations),
        (second_annotations, third_annotations),
    ]

    average_kappa = 0
    for pair in annotator_pairs:
        kappa_score = cohens_kappa(y1=pair[0], y2=pair[1])
        average_kappa += kappa_score
    return average_kappa / len(annotator_pairs)

def main(args):
    input_dir = args.input_dir
    all_data = []
    for annotated_file in os.listdir(input_dir):
        with open(os.path.join(input_dir, annotated_file), 'r') as f:
            reader = csv.DictReader(f, delimiter='\t')
            for row in reader:
                all_data.append(row)

    first_annotations = []
    second_annotations = []
    third_annotations = []
    for line in all_data:
        annotation_1 = line["annotation_1"]
        annotation_2 = line["annotation_2"]
        annotation_3 = line["annotation_3"]
        first_annotations.append(LABEL_MAPPING[annotation_1])
        second_annotations.append(LABEL_MAPPING[annotation_2])
        third_annotations.append(LABEL_MAPPING[annotation_3])

    fleiss_kappa = compute_fleiss_agreement((first_annotations, second_annotations, third_annotations))
    cohen_kappa = compute_cohen_agreement((first_annotations, second_annotations, third_annotations))
    print(f"Fleiss Kappa: {fleiss_kappa}")
    print(f"Cohen Kappa: {cohen_kappa}")
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='')
    parser.add_argument('--input_dir', type=str, required=True, help='Path to the directory containing the annotation files')
    args = parser.parse_args()
    main(args)